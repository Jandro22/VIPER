/* viper_router.c - routes each decision to one of five C99 specialist nets. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_router.h"
#include "viper_math.h"

#define BVR_TO_WVR_M 11000.0f     /* hysteresis band around the 12 km split */
#define WVR_TO_BVR_M 13000.0f
#define VGATE_H 128
#define VGATE_N 5

typedef struct { int hidden; float* blob; } ViperGate;

struct ViperRouter {
    ViperNN* net[VR_N];
    ViperGate gate;
    int learned;
    int n_slots;
    float* h;                     /* [n_slots][VNN_MAX_H] */
    int8_t* cur;                  /* current specialist per slot (-1 = none) */
    uint32_t* last_tick;          /* detects episode resets */
};

static const char* NAMES[VR_N] = { "traffic", "bvr", "wvr", "sead", "cas" };
const char* viper_router_name(int s) { return (s >= 0 && s < VR_N) ? NAMES[s] : "?"; }

ViperRouter* viper_router_load(const char* dir, int n_slots) {
    ViperRouter* r = (ViperRouter*)calloc(1, sizeof(ViperRouter));
    if (!r) return NULL;
    for (int k = 0; k < VR_N; k++) {
        char path[1024]; snprintf(path, sizeof path, "%s/%s.bin", dir, NAMES[k]);
        r->net[k] = viper_nn_load(path);
        if (!r->net[k]) { fprintf(stderr, "viper_router: cannot load %s\n", path); viper_router_free(r); return NULL; }
    }
    r->n_slots = n_slots > 0 ? n_slots : 1;
    r->h = (float*)calloc((size_t)r->n_slots * VR_N * VNN_MAX_H, sizeof(float));
    r->cur = (int8_t*)malloc((size_t)r->n_slots); memset(r->cur, -1, (size_t)r->n_slots);
    r->last_tick = (uint32_t*)calloc((size_t)r->n_slots, sizeof(uint32_t));
    char gate_path[1024]; snprintf(gate_path, sizeof gate_path, "%s/gate.vgt", dir);
    FILE* gf = fopen(gate_path, "rb");
    if (gf) {
        char magic[4]; int dims[2];
        if (fread(magic, 1, 4, gf) == 4 && !memcmp(magic, "VGT1", 4) && fread(dims, 4, 2, gf) == 2 &&
            dims[0] > 0 && dims[0] <= VGATE_H && dims[1] == VGATE_N) {
            long start = ftell(gf); fseek(gf, 0, SEEK_END); long sz = ftell(gf) - start; fseek(gf, start, SEEK_SET);
            long expected = (long)dims[0] * 289 + dims[0] + (long)dims[1] * dims[0] + dims[1];
            if (sz == expected * (long)sizeof(float)) {
                r->gate.blob = (float*)malloc((size_t)sz);
                if (r->gate.blob && fread(r->gate.blob, 1, (size_t)sz, gf) == (size_t)sz) {
                    r->gate.hidden = dims[0]; r->learned = 1;
                    printf("viper_router: learned soft gate loaded (%d hidden)\n", dims[0]);
                } else { free(r->gate.blob); r->gate.blob = NULL; }
            }
        }
        fclose(gf);
    }
    return r;
}
void viper_router_free(ViperRouter* r) {
    if (!r) return;
    for (int k = 0; k < VR_N; k++) viper_nn_free(r->net[k]);
    free(r->gate.blob); free(r->h); free(r->cur); free(r->last_tick); free(r);
}
void viper_router_reset(ViperRouter* r, int slot) {
    if (!r || slot < 0 || slot >= r->n_slots) return;
    memset(r->h + (size_t)slot * VR_N * VNN_MAX_H, 0, sizeof(float) * VR_N * VNN_MAX_H);
    r->cur[slot] = -1;
}

static float nearest_enemy_m(const ViperEnv* e, int agent) {
    float best = 1e30f; const JetState* me = &e->jets[agent];
    for (int k = 0; k < e->n_jets; k++) {
        const JetState* o = &e->jets[k];
        if (k == agent || !o->alive || o->team == me->team) continue;
        float d = v3len(v3sub(o->rb.pos, me->rb.pos)); if (d < best) best = d;
    }
    return best;
}

int viper_router_select(const ViperEnv* e, int agent, int prev) {
    const JetState* j = &e->jets[agent];
    if (j->wow || j->gear_pos > 0.5f) return VR_TRAFFIC;               /* anything on or near the ground / gear-down: traffic brain */
    switch (e->agent[agent].intent.mode) {
    case MODE_TAKEOFF_TRANSIT: case MODE_LAND: case MODE_RTB: return VR_TRAFFIC;
    case MODE_SEAD: return VR_SEAD;
    case MODE_CAS: return VR_CAS;
    default: {                                                          /* ESCORT / ENGAGE_AIR: split by range to the nearest enemy */
        float d = nearest_enemy_m(e, agent);
        if (prev == VR_WVR) return d > WVR_TO_BVR_M ? VR_BVR : VR_WVR;
        if (prev == VR_BVR) return d < BVR_TO_WVR_M ? VR_WVR : VR_BVR;
        return d > 12000.0f ? VR_BVR : VR_WVR;
    }
    }
}

int viper_router_step(ViperRouter* r, int slot, const ViperEnv* e, int agent, const float* obs, int32_t* act) {
    if (e->tick < r->last_tick[slot]) viper_router_reset(r, slot);       /* new episode */
    r->last_tick[slot] = e->tick;
    int s = viper_router_select(e, agent, r->cur[slot]);
    r->cur[slot] = (int8_t)s;
    if (r->learned) {
        float logits[VR_N][VNN_N_LOGITS], weights[VGATE_N], hidden[VGATE_H], merged[VNN_N_LOGITS];
        float* p = r->gate.blob; int G = r->gate.hidden;
        const float* w1 = p; p += (size_t)G * VNN_OBS; const float* b1 = p; p += G;
        const float* w2 = p; p += (size_t)VGATE_N * G; const float* b2 = p;
        for (int o = 0; o < G; o++) {
            float z = b1[o]; for (int i = 0; i < VNN_OBS; i++) z += w1[(size_t)o * VNN_OBS + i] * obs[i];
            hidden[o] = z / (1.0f + expf(-z));
        }
        for (int o = 0; o < VGATE_N; o++) {
            float z = b2[o]; for (int i = 0; i < G; i++) z += w2[(size_t)o * G + i] * hidden[i];
            weights[o] = z;
        }
        float mx = weights[0], sum = 0.0f;
        for (int i = 1; i < VGATE_N; i++) if (weights[i] > mx) mx = weights[i];
        for (int i = 0; i < VGATE_N; i++) { weights[i] = expf(weights[i] - mx); sum += weights[i]; }
        for (int i = 0; i < VGATE_N; i++) weights[i] /= sum;
        for (int k = 0; k < VR_N; k++)
            viper_nn_step(r->net[k], obs, r->h + ((size_t)slot * VR_N + k) * VNN_MAX_H, logits[k], NULL);
        for (int b = 0; b < VNN_N_LOGITS; b++) {
            merged[b] = 0.0f;
            for (int k = 0; k < VR_N; k++) merged[b] += weights[k] * logits[k][b];
        }
        int o = 0;
        for (int b = 0; b < VIPER_ACT_BRANCHES; b++) {
            int best = 0; for (int k = 1; k < VIPER_BRANCH_BINS[b]; k++) if (merged[o + k] > merged[o + best]) best = k;
            act[b] = best; o += VIPER_BRANCH_BINS[b];
        }
        s = 0; for (int k = 1; k < VGATE_N; k++) if (weights[k] > weights[s]) s = k;
    } else {
        viper_nn_step(r->net[s], obs, r->h + ((size_t)slot * VR_N + s) * VNN_MAX_H, NULL, act);
    }
    return s;
}

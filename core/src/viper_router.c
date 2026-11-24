/* viper_router.c - routes each decision to one of five C99 specialist nets. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_router.h"
#include "viper_math.h"

#define BVR_TO_WVR_M 11000.0f     /* hysteresis band around the 12 km split */
#define WVR_TO_BVR_M 13000.0f

struct ViperRouter {
    ViperNN* net[VR_N];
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
    r->h = (float*)calloc((size_t)r->n_slots * VNN_MAX_H, sizeof(float));
    r->cur = (int8_t*)malloc((size_t)r->n_slots); memset(r->cur, -1, (size_t)r->n_slots);
    r->last_tick = (uint32_t*)calloc((size_t)r->n_slots, sizeof(uint32_t));
    return r;
}
void viper_router_free(ViperRouter* r) {
    if (!r) return;
    for (int k = 0; k < VR_N; k++) viper_nn_free(r->net[k]);
    free(r->h); free(r->cur); free(r->last_tick); free(r);
}
void viper_router_reset(ViperRouter* r, int slot) { memset(r->h + (size_t)slot * VNN_MAX_H, 0, sizeof(float) * VNN_MAX_H); r->cur[slot] = -1; }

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
    if (s != r->cur[slot]) { memset(r->h + (size_t)slot * VNN_MAX_H, 0, sizeof(float) * VNN_MAX_H); r->cur[slot] = (int8_t)s; }
    viper_nn_step(r->net[s], obs, r->h + (size_t)slot * VNN_MAX_H, NULL, act);
    return s;
}

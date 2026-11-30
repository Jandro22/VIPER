/* test_missions.c - mission gates (Sprint 1 gate f) and per-episode metrics through the discrete interface.
 * First-episode protocol with a fixed seed set shared by every arm (common random numbers); Wilson 95 % intervals.
 * usage: test_missions [-n episodes] [-s scenario|all] [-d dr...] [-p tactician|random|zero] [-hz 5|10] [-frame 0|1] [-seed N]
 *        [-wind scale] [-mass scale] [-terrain scale] [-trace K] [-gate]
 * exit code 1 if -gate is given and a Sprint 1 mission gate fails. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "viper_env.h"
#include "viper_alloc.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fpec.h"
#include "viper_dlz_lut.h"

static const char* NAMES[] = { "traffic", "bvr", "wvr", "sead", "cas", "mixed" };
static const int LEVELS[] = { 3, 2, 2, 2, 2, 3 };

typedef struct {
    int policy, hz, frame, trace, level;
    float wind, mass, terrain;
} Opt;

static uint32_t xr(uint32_t* s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x ? x : 1u; return x; }

/* uniform over the LEGAL actions, autoregressive order */
static void random_masked(const unsigned char* m, uint32_t* rs, int32_t* a) {
    static const int bins[VIPER_ACT_BRANCHES] = { 17, 6, 11, 13, 11, 5, 6, 4, 4, 3, 3 };
    for (int b = 0; b < VIPER_ACT_BRANCHES; b++) {
        int legal[24], n = 0;
        for (int k = 0; k < bins[b]; k++) {
            int ok = 1;
            if (b == A_TGT) ok = m[VM_TGT + k];
            else if (b == A_WPN) ok = m[VM_WPN + a[A_TGT] * VIPER_N_WPN + k];
            else if (b == A_REF) ok = m[VM_REF + a[A_TGT] * VIPER_N_REF + k];
            else if (b == A_SPEED) ok = m[VM_SPEED + k];
            else if (b == A_CM) ok = m[VM_CM + k];
            if (ok) legal[n++] = k;
        }
        a[b] = n ? legal[xr(rs) % (uint32_t)n] : 0;
    }
}

typedef struct { int success, crash_reason, timeout, tick; float m[VIPER_METRICS]; float ret; } Result;

static void run_episode(ViperEnv* e, int scen, float dr, uint32_t seed, const Opt* o, Result* r) {
    float obs[VIPER_OBS_DIM], rew[1]; unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1]; int32_t act[VIPER_ACT_BRANCHES];
    memset(e, 0, sizeof(*e));
    e->observations = obs; e->masks = mask; e->actions = act; e->rewards = rew; e->terminals = term; e->truncations = trunc;
    viper_env_init(e, seed, 1, scen, o->level >= 0 ? o->level : LEVELS[scen]);
    e->dr_scale = dr; e->substeps = (uint8_t)(o->hz == 10 ? 10 : 20); e->frame_cfg = (uint8_t)o->frame;
    e->next_episode_seed = seed; e->next_episode_level = (uint8_t)(o->level >= 0 ? o->level : LEVELS[scen]);
    if (o->terrain >= 0.0f) e->terrain_mult = o->terrain > 0.0f ? o->terrain : 1e-6f;   /* applied before anything is placed */
    viper_env_reset(e);
    /* robustness sweeps: rescale the drawn wind and mass of the episode (terrain is scaled during the reset) */
    if (o->wind >= 0.0f) { e->world.wind_ned = v3scale(e->world.wind_ned, o->wind); e->world.wind_shear_ned = v3scale(e->world.wind_shear_ned, o->wind); }
    if (o->mass >= 0.0f) for (int i = 0; i < e->n_jets; i++) { e->jets[i].fuel_kg *= o->mass; e->jets[i].mass = F16_M_EMPTY + e->jets[i].fuel_kg + e->jets[i].stores_kg; }
    viper_env_write_obs(e);
    uint32_t rs = seed * 2654435761u + 7u;
    float ret = 0.0f;
    memset(r, 0, sizeof(*r));
    for (int step = 0; step < 20000; step++) {
        if (o->policy == 0) viper_tactician(obs, mask, 0, act);
        else if (o->policy == 1) random_masked(mask, &rs, act);
        else { memset(act, 0, sizeof(act)); act[A_TGT] = VIPER_NONE_SLOT; act[A_DAZ] = VIPER_DAZ_ZERO; act[A_DEL] = VIPER_DEL_ZERO; act[A_SPEED] = SPD_440; act[A_GFRAC] = 2; act[A_FLOOR] = 1; }
        if (o->trace && step % o->trace == 0) {
            const JetState* j = &e->jets[0];
            int tg = act[A_TGT];
            printf("  t %6.1f pos %7.0f %7.0f alt %5.0f agl %5.0f V %4.0f gam %5.1f roll %5.0f | tgt %2d type %d ref %2d daz %2d del %2d wpn %d spd %d | fire %d bombs %d harm %d aam %d gear %.1f wow %d atc %d fl %d ep %d gcas %d",
                   e->time_s, j->rb.pos.x, j->rb.pos.y, -j->rb.pos.z, j->agl, j->V, asinf(vclampf(-j->rb.vel.z / (j->V + 1.0f), -1, 1)) * 57.3f, j->roll * 57.3f,
                   tg, tg < 16 ? e->fcc[0].trk[tg].type : -1, act[A_REF], act[A_DAZ], act[A_DEL], act[A_WPN], act[A_SPEED], e->fcc[0].fire_state, j->n_bomb, j->n_harm, j->n_amraam,
                   j->gear_pos, j->wow, e->agent[0].atc, e->fpec[0].floor_active, e->fpec[0].energy_protect, e->fpec[0].gcas_active);
            if (tg < 16) { const FccTrack* t = &e->fcc[0].trk[tg]; Vec3 d = v3sub(t->pos, j->rb.pos); printf(" | r %6.0f pk %.2f %.2f %.2f ccip %6.0f %5.0f tti %.0f", v3len(d), t->pk_aam, t->pk_ir, t->pk_harm, t->ccip_along, t->ccip_cross, t->tti); }
            puts("");
        }
        int armor_before = 0; for (int g = 0; g < 4; g++) armor_before += e->ground[g].alive;
        float axis = atan2f(e->jets[0].rb.vel.y, e->jets[0].rb.vel.x);
        int bombs_before = e->jets[0].n_bomb;
        viper_env_step(e);
        if (o->trace && scen == 4 && e->jets[0].n_bomb != bombs_before) {
            printf("   release: bombs %d -> %d, armor alive before %d, run-in heading %.0f deg", bombs_before, e->jets[0].n_bomb, armor_before, axis * 57.3f); puts("");
        }
        ret += rew[0];
        if (term[0] || trunc[0]) {
            r->timeout = trunc[0]; r->success = e->last_episode_success; r->crash_reason = e->log.last_crash; r->ret = ret;
            viper_env_metrics(e, r->m);
            r->tick = (int)e->log.ep_len;
            if (o->trace) printf("  END term=%d trunc=%d success=%d reason=%d last_x=%.0f agl=%.0f\n", term[0], trunc[0], r->success, r->crash_reason, e->log.last_x, e->log.last_agl);
            return;
        }
    }
    r->timeout = 1;
}

static void wilson(int k, int n, float* lo, float* hi) {
    float z = 1.96f, p = (float)k / (float)n, d = 1.0f + z * z / n, c = p + z * z / (2.0f * n);
    float h = z * sqrtf(p * (1.0f - p) / n + z * z / (4.0f * n * n));
    *lo = (c - h) / d; *hi = (c + h) / d;
}

int main(int argc, char** argv) {
    int n = 0, scen_sel = -1, gate = 0, ndr = 0; float drs[8]; uint32_t seed0 = 100003u;
    Opt o; o.policy = 0; o.hz = 5; o.frame = FRAME_HORIZON_BLEND; o.trace = 0; o.wind = o.mass = o.terrain = -1.0f; o.level = -1;
    int trace_ep = -1, fails_n = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n")) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s")) { const char* s = argv[++i]; for (int k = 0; k < 6; k++) if (!strcmp(s, NAMES[k])) scen_sel = k; }
        else if (!strcmp(argv[i], "-d")) { while (i + 1 < argc && argv[i + 1][0] != '-' && ndr < 8) drs[ndr++] = (float)atof(argv[++i]); }
        else if (!strcmp(argv[i], "-p")) { const char* s = argv[++i]; o.policy = !strcmp(s, "random") ? 1 : (!strcmp(s, "zero") ? 2 : 0); }
        else if (!strcmp(argv[i], "-hz")) o.hz = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-frame")) o.frame = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-seed")) seed0 = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "-level")) o.level = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-wind")) o.wind = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-mass")) o.mass = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-terrain")) o.terrain = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-trace")) { trace_ep = atoi(argv[++i]); o.trace = 5; if (i + 1 < argc && argv[i + 1][0] != '-') o.trace = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-gate")) gate = 1;
        else if (!strcmp(argv[i], "-fails")) fails_n = atoi(argv[++i]);
    }
    if (!ndr) { drs[0] = 0.0f; drs[1] = 1.0f; ndr = 2; }
    if (n <= 0) n = gate ? 2000 : 500;             /* the gate needs the resolution (train/prereg.yaml s2_mission_gate_episodes) */
    if (!viper_dlz_load("core/data/dlz_lut.bin") && !viper_dlz_load("../core/data/dlz_lut.bin")) { fprintf(stderr, "DLZ table core/data/dlz_lut.bin not found: run tools/build_dlz.ps1\n"); return 2; }
    viper_terrain_pool_init();
    int fail = 0;
    printf("policy=%s brain=%d Hz frame=%s episodes=%d per cell, seed set %u\n", o.policy == 0 ? "tactician" : (o.policy == 1 ? "random-masked" : "zero"),
           o.hz, o.frame ? "HORIZON_BLEND" : "LIFT", n, seed0);
    printf("%-8s %-4s %8s %17s %6s %6s %6s %6s %6s | %5s %5s %5s %5s %6s %6s %6s %6s\n", "scen", "dr", "success", "wilson95", "terr", "shot", "other", "alive", "tmout",
           "gcas", "shots", "waste", "dupH", "msl_in", "defeat", "samT", "ccip");
    for (int sc = 0; sc < 6; sc++) {
        if (scen_sel >= 0 ? sc != scen_sel : (sc == 5 && !gate && 0)) continue;
        for (int d = 0; d < ndr; d++) {
            if (trace_ep >= 0) {
                static ViperEnv te; Result r; run_episode(&te, sc, drs[d], seed0 + (uint32_t)trace_ep * 7919u, &o, &r);
                continue;
            }
            Result* res = (Result*)malloc(sizeof(Result) * (size_t)n);
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                ViperEnv* e = (ViperEnv*)viper_calloc64(1, sizeof(ViperEnv));
                int k;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (k = 0; k < n; k++) run_episode(e, sc, drs[d], seed0 + (uint32_t)k * 7919u, &o, &res[k]);
                viper_free64(e);
            }
            int ok = 0, terr = 0, shot = 0, other = 0, alive = 0, to = 0, ccn = 0;
            double g = 0, sh = 0, wa = 0, du = 0, mi = 0, md = 0, st = 0, cc = 0;
            for (int k = 0; k < n; k++) {
                const Result* r = &res[k];
                if (r->success) ok++;
                else if (r->timeout) to++;
                else if (r->crash_reason == CRASH_SHOT) shot++;
                else if (r->crash_reason == CRASH_HULL || r->crash_reason == CRASH_SINK || r->crash_reason == CRASH_LATERAL) terr++;
                else other++;
                alive += r->m[VM_SURVIVED] > 0.5f;
                g += r->m[VM_GCAS]; sh += r->m[VM_SHOTS]; wa += r->m[VM_WASTE]; du += r->m[VM_DUP_HARM]; mi += r->m[VM_MSL_IN]; md += r->m[VM_MSL_DEFEATED]; st += r->m[VM_SAM_TIME];
                if (r->m[VM_CCIP_ERR] >= 0) { cc += r->m[VM_CCIP_ERR]; ccn++; }
            }
            float lo, hi; wilson(ok, n, &lo, &hi);
            if (fails_n) { int shown = 0; printf("  failing episodes:"); for (int k = 0; k < n && shown < fails_n; k++) if (!res[k].success) { printf(" %d(r%d%s t%d)", k, res[k].crash_reason, res[k].timeout ? " TO" : "", res[k].tick); shown++; } puts(""); }
            printf("%-8s %-4.2g %7.1f%% [%5.1f%%, %5.1f%%] %5.1f%% %5.1f%% %5.1f%% %5.1f%% %5.1f%% | %5.2f %5.2f %5.2f %5.2f %6.2f %6.2f %6.1f %6.1f\n", NAMES[sc], drs[d],
                   100.0f * ok / n, 100.0f * lo, 100.0f * hi, 100.0f * terr / n, 100.0f * shot / n, 100.0f * other / n, 100.0f * alive / n, 100.0f * to / n,
                   g / n, sh / n, wa / n, du / n, mi / n, md / n, st / n, ccn ? cc / ccn : -1.0);
            fflush(stdout);
            if (gate) {
                float rate = (float)ok / n;
                if (o.policy == 0 && ((sc == 0 && rate < 0.95f) || (sc == 4 && rate < 0.90f) || (sc == 3 && rate < 0.95f))) fail++;
                if (o.policy == 1 && rate > 0.10f) fail++;
            }
            free(res);
        }
    }
    if (gate) printf("mission gate: %s (%d failing cell(s))\n", fail ? "FAIL" : "PASS", fail);
    return fail ? 1 : 0;
}

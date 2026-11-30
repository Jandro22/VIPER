/* test_a2a_smoke.c - Sprint 1 BVR / WVR smoke check: the scripted tactician against the scripted Red (the same tactician on
 * the same stack) must use the manoeuvres the control law matters for - crank during support, notch against an inbound
 * missile, a yo-yo in the merge - without flying into the ground, and the RATES of departures and overloads must be bounded.
 *
 * Both rates are judged at physics rate over every jet (VM_DEPART, VM_NZ_HOLD of viper_env.h); the unit is the episode.
 *   departure : any airborne jet beyond alpha 30 / -16 deg, |beta| 25 deg or |p| 5.5 rad/s
 *   overload  : any jet above 9.0 g for more than 0.5 s without a break
 * Criterion, per scenario: the one-sided 95 % Clopper-Pearson upper bound of each rate is at most RATE_LIMIT, on at least
 * MIN_EPISODES episodes.  Mid-air collisions are reported, not gated.  The gate run uses GATE_EPISODES: at a true rate near
 * 0.7 % a 1000-episode sample cannot resolve the 1 % bound.
 * usage: test_a2a_smoke [episodes per scenario = 8000] [seed base = 880000]   (build with /openmp) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_env.h"
#include "viper_alloc.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fcc.h"
#include "viper_dlz_lut.h"

#define RATE_LIMIT    0.01     /* 1 % of episodes */
#define MIN_EPISODES  1000
#define GATE_EPISODES 8000
#define OVERLOAD_S    0.5f

typedef struct { int win, to, terr, mid, dep, ovl, crank, notch, yoyo, shots; float nz_peak; float dinfo[12], oinfo[12]; uint32_t seed; } Res;

/* A2ATRACE=1: one line per departed / overloaded episode with the state at the first excursion (taken before the reset) */
static void trace_line(const char* what, int k, const float* x) {
    printf("  %s ep %d t %.2f jet %.0f cause %.0f alpha %.1f beta %.1f p %.2f eas %.0f nz %.2f cmd %.2f q %.2f hp %.2f push %.0f\n",
           what, k, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11]);
}

static void run(ViperEnv* e, int sc, int k, uint32_t seed0, Res* r) {
    float obs[VIPER_OBS_DIM], rew[1]; unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1]; int32_t act[VIPER_ACT_BRANCHES];
    memset(e, 0, sizeof(*e)); memset(r, 0, sizeof(*r));
    e->observations = obs; e->masks = mask; e->actions = act; e->rewards = rew; e->terminals = term; e->truncations = trunc;
    viper_env_init(e, 31u + k, 1, sc, 2);
    e->dr_scale = (k & 1) ? 1.0f : 0.0f; e->next_episode_seed = seed0 + 7919u * k; e->next_episode_level = 2; viper_env_reset(e); viper_env_write_obs(e);
    float agl = 0.0f;
    for (int s = 0; s < 4000; s++) {
        viper_tactician(obs, mask, 0, act);
        const JetState* j = &e->jets[0];
        if (j->alive) agl = j->agl;
        int tg = act[A_TGT];
        if (tg < 16 && e->fcc[0].own_msl_n > 0 && act[A_REF] == REF_TARGET_LOS && abs(act[A_DAZ] - VIPER_DAZ_ZERO) == 3) r->crank = 1;
        if (act[A_REF] == REF_NOTCH_L || act[A_REF] == REF_NOTCH_R) r->notch = 1;
        if (act[A_REF] == REF_LEAD && act[A_DEL] != VIPER_DEL_ZERO) r->yoyo = 1;
        viper_env_step(e);
        if (term[0] || trunc[0]) break;
    }
    memcpy(r->dinfo, e->last_dep_info, sizeof(r->dinfo)); memcpy(r->oinfo, e->last_ovl_info, sizeof(r->oinfo));
    const float* m = e->last_metrics;
    r->win = e->last_episode_success; r->to = trunc[0]; r->shots = (int)m[VM_SHOTS];
    r->dep = m[VM_DEPART] > 0.5f; r->ovl = m[VM_NZ_HOLD] > OVERLOAD_S; r->nz_peak = m[VM_NZ_PEAK];
    int cause = (int)m[VM_CRASH_REASON];
    if (cause == CRASH_HULL && agl > 300.0f) r->mid = 1;                 /* hull contact well above the ground: a collision */
    else if (cause == CRASH_HULL || cause == CRASH_SINK) r->terr = 1;
}

/* one-sided 95 % Clopper-Pearson upper bound: the p at which seeing k or fewer events in n trials has probability 0.05 */
static double upper95(int k, int n) {
    if (k >= n) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 60; it++) {
        double p = 0.5 * (lo + hi), term = n * log1p(-p), sum = exp(term);
        for (int i = 1; i <= k; i++) { term += log((double)(n - i + 1) / i) + log(p) - log1p(-p); sum += exp(term); }
        if (sum > 0.05) lo = p; else hi = p;
    }
    return hi;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : GATE_EPISODES, fail = 0;
    uint32_t seed0 = argc > 2 ? (uint32_t)atoi(argv[2]) : 880000u;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    viper_terrain_pool_init();
    Res* res = (Res*)malloc(sizeof(Res) * (size_t)n);
    printf("air-to-air smoke: %d episodes per scenario, seed base %u, rate limit %.1f%% (95%% upper bound)\n", n, seed0, 100.0 * RATE_LIMIT);
    for (int sc = SCEN_BVR; sc <= SCEN_WVR; sc++) {
        #pragma omp parallel
        {
            ViperEnv* e = (ViperEnv*)viper_calloc64(1, sizeof(ViperEnv));
            int k;
            #pragma omp for schedule(dynamic, 1)
            for (k = 0; k < n; k++) run(e, sc, k, seed0, &res[k]);
            viper_free64(e);
        }
        Res t; memset(&t, 0, sizeof(t));
        for (int k = 0; k < n; k++) {
            const Res* r = &res[k];
            t.win += r->win; t.to += r->to; t.terr += r->terr; t.mid += r->mid; t.dep += r->dep; t.ovl += r->ovl;
            t.crank += r->crank; t.notch += r->notch; t.yoyo += r->yoyo; t.shots += r->shots; if (r->nz_peak > t.nz_peak) t.nz_peak = r->nz_peak;
        }
        if (getenv("A2ATRACE"))
            for (int k = 0; k < n; k++) {
                if (res[k].dep) trace_line("DEP", k, res[k].dinfo);
                if (res[k].ovl) trace_line("OVL", k, res[k].oinfo);
            }
        double ud = upper95(t.dep, n), uo = upper95(t.ovl, n);
        int use = t.notch > n / 4 && t.terr <= n / 50 && t.shots > n / 4 && (sc == SCEN_BVR ? t.crank > n / 8 : t.yoyo > n / 8);
        const char* nm = sc == SCEN_BVR ? "BVR" : "WVR";
        printf("%s  wins %d  timeouts %d  terrain %d  mid-air %d | episodes using crank %d, notch %d, yo-yo %d | launches %d  %s\n",
               nm, t.win, t.to, t.terr, t.mid, t.crank, t.notch, t.yoyo, t.shots, use ? "ok" : "FAIL");
        printf("%s  departure rate %d/%d = %.2f%% (upper %.2f%%) %s | overload rate %d/%d = %.2f%% (upper %.2f%%) %s | peak load %.1f g\n",
               nm, t.dep, n, 100.0 * t.dep / n, 100.0 * ud, ud <= RATE_LIMIT ? "ok" : "FAIL",
               t.ovl, n, 100.0 * t.ovl / n, 100.0 * uo, uo <= RATE_LIMIT ? "ok" : "FAIL", t.nz_peak);
        fail += !use || ud > RATE_LIMIT || uo > RATE_LIMIT || n < MIN_EPISODES;
    }
    free(res);
    if (n < MIN_EPISODES) printf("fewer than %d episodes per scenario: not a gate run\n", MIN_EPISODES);
    printf("A2A SMOKE: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}

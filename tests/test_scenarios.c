/* test_scenarios.c - every scenario driven by the scripted tactician through the discrete interface:
 *   1. determinism gate (Sprint 1 gate h): the same seed gives a bit-identical state trace, run twice and across threads;
 *   2. smoke outcomes per scenario (not a mission gate: see test_missions.c).
 * usage: test_scenarios [episodes=24] */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_dlz_lut.h"

static const char* NAMES[] = { "TRAFFIC_OPS", "BVR", "WVR", "SEAD", "CAS", "MIXED" };

static uint64_t fnv(uint64_t h, const void* p, size_t n) { const unsigned char* b = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }

static uint64_t episode(ViperEnv* e, int sc, float dr, uint32_t seed, int* success) {
    float obs[VIPER_OBS_DIM], rew[1]; unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1]; int32_t act[VIPER_ACT_BRANCHES];
    memset(e, 0, sizeof(*e));
    e->observations = obs; e->masks = mask; e->actions = act; e->rewards = rew; e->terminals = term; e->truncations = trunc;
    viper_env_init(e, seed, 1, sc, 2);
    e->dr_scale = dr; e->next_episode_seed = seed; e->next_episode_level = 2; viper_env_reset(e); viper_env_write_obs(e);
    uint64_t h = 14695981039346656037ull;
    for (int s = 0; s < 20000; s++) {
        viper_tactician(obs, mask, 0, act);
        viper_env_step(e);
        h = fnv(h, obs, sizeof(obs)); h = fnv(h, rew, sizeof(rew)); h = fnv(h, mask, sizeof(mask));
        if (term[0] || trunc[0]) { *success = e->last_episode_success; return h; }
        for (int i = 0; i < e->n_jets; i++) h = fnv(h, &e->jets[i].rb, sizeof(ViperRB));
    }
    return h;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 24, fail = 0;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    viper_terrain_pool_init();
    for (int sc = 0; sc < 6; sc++) {
        uint64_t* a = (uint64_t*)malloc(sizeof(uint64_t) * (size_t)n * 2);
        int wins = 0, bad = 0;
        static ViperEnv e0;
        for (int k = 0; k < n; k++) { int s = 0; a[k] = episode(&e0, sc, (k & 1) ? 1.0f : 0.0f, 4242u + 977u * k, &s); wins += s; }
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            ViperEnv* e = (ViperEnv*)malloc(sizeof(ViperEnv));
            int k;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (k = n - 1; k >= 0; k--) { int s = 0; a[n + k] = episode(e, sc, (k & 1) ? 1.0f : 0.0f, 4242u + 977u * k, &s); }
            free(e);
        }
        for (int k = 0; k < n; k++) bad += a[k] != a[n + k];
        printf("%-12s episodes=%d success=%d  traces identical (serial vs threaded replay): %d/%d  %s\n", NAMES[sc], n, wins, n - bad, n, bad ? "FAIL" : "ok");
        fail += bad;
        free(a);
    }
    printf("DETERMINISM: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}

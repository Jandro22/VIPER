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
#include "viper_alloc.h"
#include "viper_sim.h"
#include "viper_dlz_lut.h"
#include "viper_vmap.h"

static const char* NAMES[] = { "TRAFFIC_OPS", "BVR", "WVR", "SEAD", "CAS", "MIXED" };

static uint64_t fnv(uint64_t h, const void* p, size_t n) { const unsigned char* b = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }

static int g_island;   /* episodes over the Isle of Man (core/data/isle_of_man.vmap) */

static uint64_t episode(ViperEnv* e, int sc, float dr, uint32_t seed, int* success) {
    float obs[VIPER_OBS_DIM], rew[1]; unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1]; int32_t act[VIPER_ACT_BRANCHES];
    memset(e, 0, sizeof(*e));
    e->observations = obs; e->masks = mask; e->actions = act; e->rewards = rew; e->terminals = term; e->truncations = trunc;
    viper_env_init(e, seed, 1, sc, 2);
    e->use_vmap = (uint8_t)g_island;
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
    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { printf("core/data/isle_of_man.vmap missing\n"); return 1; }
    /* island placement: every SAM site and ground unit of a SEAD or CAS episode stands on land */
    {
        static float obs[VIPER_OBS_DIM], rew[1]; static unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1]; static int32_t act[VIPER_ACT_BRANCHES];
        static ViperEnv e;
        int placed = 0, wet = 0, island_worlds = 0, episodes = 0;
        for (int sc = 3; sc <= 4; sc++) for (int k = 0; k < 64; k++) {
            memset(&e, 0, sizeof e);
            e.observations = obs; e.masks = mask; e.actions = act; e.rewards = rew; e.terminals = term; e.truncations = trunc;
            viper_env_init(&e, 77u + 131u * k, 1, sc, 2);
            e.use_vmap = 1; e.dr_scale = (k & 1) ? 1.0f : 0.0f; e.next_episode_seed = 77u + 131u * k; e.next_episode_level = 2;
            viper_env_reset(&e); episodes++;
            island_worlds += e.world.terrain_id == VIPER_TERRAIN_REAL;
            for (int i = 0; i < VIPER_MAX_SAMS; i++) if (e.sams[i].alive) { placed++; wet += !viper_vmap_is_land(&e.world, e.sams[i].pos.x, e.sams[i].pos.y); }
            for (int i = 0; i < VIPER_MAX_GROUND; i++) if (e.ground[i].alive) { placed++; wet += !viper_vmap_is_land(&e.world, e.ground[i].pos.x, e.ground[i].pos.y); }
        }
        int ok = island_worlds == episodes && placed > 0 && wet == 0;
        printf("ISLAND       episodes=%d over the island=%d  units placed=%d  in the sea=%d  %s\n", episodes, island_worlds, placed, wet, ok ? "ok" : "FAIL");
        fail += !ok;
    }
    for (int pass = 0; pass < 2; pass++)
    for (int sc = 0; sc < 6; sc++) {
        g_island = pass;
        if (pass && (sc == 0 || sc == 5)) continue;   /* the island pass: BVR, WVR, SEAD, CAS */
        uint64_t* a = (uint64_t*)malloc(sizeof(uint64_t) * (size_t)n * 2);
        int wins = 0, bad = 0;
        static ViperEnv e0;
        for (int k = 0; k < n; k++) { int s = 0; a[k] = episode(&e0, sc, (k & 1) ? 1.0f : 0.0f, 4242u + 977u * k, &s); wins += s; }
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            ViperEnv* e = (ViperEnv*)viper_calloc64(1, sizeof(ViperEnv));
            int k;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (k = n - 1; k >= 0; k--) { int s = 0; a[n + k] = episode(e, sc, (k & 1) ? 1.0f : 0.0f, 4242u + 977u * k, &s); }
            viper_free64(e);
        }
        for (int k = 0; k < n; k++) bad += a[k] != a[n + k];
        printf("%-12s%s episodes=%d success=%d  traces identical (serial vs threaded replay): %d/%d  %s\n", NAMES[sc], pass ? " (island)" : "", n, wins, n - bad, n, bad ? "FAIL" : "ok");
        fail += bad;
        free(a);
    }
    printf("DETERMINISM: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}

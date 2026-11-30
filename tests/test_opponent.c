/* Game CPU verification at DR-1, using the eval-matrix seed schedule.
 * Run from the repository root: test_opponent brain.bin [episodes, default 500]. */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_env.h"
#include "viper_alloc.h"
#include "viper_live.h"
#include "viper_dlz_lut.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    ViperEnv env;
    float obs[VIPER_OBS_DIM], rew[1];
    int32_t act[VIPER_ACT_BRANCHES];
    unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1];
    ViperBrainPilot red, blue;
} Host;

static void episode(Host* h, const ViperNN* red, const ViperNN* blue, int scen, int level, uint32_t seed) {
    memset(h, 0, sizeof(*h));
    ViperEnv* e = &h->env;
    e->observations = h->obs;
    e->actions = h->act;
    e->rewards = h->rew;
    e->terminals = h->term;
    e->truncations = h->trunc;
    e->masks = h->mask;
    viper_env_init(e, seed, 1, scen, level);
    e->tick = 0; /* Start the initial seeded episode without the vector-env stagger. */
    viper_env_write_obs(e);
    viper_brain_pilot_init(&h->red, red);
    viper_brain_pilot_init(&h->blue, blue);
    if (red) viper_set_red_hook(e, viper_brain_hook, &h->red);
    do {
        viper_brain_hook(e, 0, h->act, &h->blue);
        viper_env_step(e);
    } while (!h->term[0] && !h->trunc[0]);
}

static int run(Host* hosts, int n, const char* name, const char* label, const ViperNN* red, const ViperNN* blue,
               int scen, int level) {
    int won = 0, lost = 0, timeouts = 0, red_shot = 0, blue_lost = 0, red_inferred = 0, blue_inferred = 0;
    int k;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:won,lost,timeouts,red_shot,blue_lost,red_inferred,blue_inferred)
    for (k = 0; k < n; k++) {
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
#endif
        Host* h = &hosts[worker];
        uint32_t seed = (uint32_t)((8200019ull + 7919ull * k) % 0x00FFFFFFu + 1);
        episode(h, red, blue, scen, level, seed);
        const float* metrics = h->env.last_metrics;
        won += metrics[VM_SUCCESS] != 0;
        lost += h->term[0] && metrics[VM_SUCCESS] == 0;
        timeouts += h->trunc[0] != 0;
        red_shot += (int)metrics[VM_RED_SHOT];
        blue_lost += (int)metrics[VM_BLUE_LOST];
        blue_inferred += h->blue.seen[0] != 0;
        int saw_red = 0;
        for (int j = 1; j < VIPER_MAX_JETS; j++) saw_red |= h->red.seen[j] != 0;
        red_inferred += saw_red;
    }
    printf("%-7s %-22s W/L/T %3d/%3d/%3d  success %5.1f%%  blue exchange %.3f (%d/%d)  inference blue/red %d/%d\n",
           name, label, won, lost, timeouts, 100.0 * won / n, (double)red_shot / (blue_lost ? blue_lost : 1),
           red_shot, blue_lost, blue_inferred, red_inferred);
    fflush(stdout);
    return won + lost + timeouts == n && (!red || red_inferred == n) &&
        (!blue || (scen == SCEN_CAS ? blue_inferred == 0 : blue_inferred > 0));
}

int main(int argc, char** argv) {
    char* end = NULL;
    long count = argc > 2 ? strtol(argv[2], &end, 10) : 500;
    if (argc < 2 || argc > 3 || (end && *end) || count < 1 || count > INT_MAX) {
        fprintf(stderr, "usage: test_opponent brain.bin [episodes]\n");
        return 2;
    }
    if (!viper_dlz_load("core/data/dlz_lut.bin")) {
        fprintf(stderr, "core/data/dlz_lut.bin not found\n");
        return 2;
    }
    ViperNN* nn = viper_nn_load(argv[1]);
    if (!nn) return 2;

    int workers = 1;
#ifdef _OPENMP
    workers = omp_get_max_threads();
#endif
    Host* hosts = viper_calloc64((size_t)workers, sizeof(*hosts));
    if (!hosts) {
        viper_nn_free(nn);
        return 2;
    }
    memset(hosts, 0, sizeof(*hosts));
    viper_env_init(&hosts[0].env, 1, 1, SCEN_BVR, 2); /* Initialize shared terrain before entering OpenMP. */

    const int scen[] = {SCEN_BVR, SCEN_WVR, SCEN_MIXED, SCEN_TRAFFIC_OPS, SCEN_SEAD, SCEN_CAS};
    const int level[] = {2, 2, 3, 3, 2, 2};
    const char* name[] = {"bvr", "wvr", "mixed", "traffic", "sead", "cas"};
    int ok = 1;
    printf("DR-1, %ld episodes per matchup. W/L/T and exchange use Blue's perspective.\n", count);
    for (int s = 0; s < 6; s++) {
        ok &= run(hosts, (int)count, name[s], "script vs script", NULL, NULL, scen[s], level[s]);
        ok &= run(hosts, (int)count, name[s], "hybrid vs script", NULL, nn, scen[s], level[s]);
        if (s < 2) {
            ok &= run(hosts, (int)count, name[s], "script vs brain", nn, NULL, scen[s], level[s]);
            ok &= run(hosts, (int)count, name[s], "brain vs brain", nn, nn, scen[s], level[s]);
        }
    }
    viper_free64(hosts);
    viper_nn_free(nn);
    return ok ? 0 : 1;
}

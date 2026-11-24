/* test_scenarios.c - drives every scenario with the scripted autopilot and reports outcomes.
 * Not a hard gate (the autopilot is a warm-start teacher, not an expert) except for traffic ops. */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "viper_env.h"
#include "viper_sim.h"

static const char* NAMES[] = { "TRAFFIC_OPS", "BVR", "WVR", "SEAD", "CAS" };

int main(int argc, char** argv) {
    int episodes = argc > 1 ? atoi(argv[1]) : 40, level = argc > 2 ? atoi(argv[2]) : 0;
    static float obs[VIPER_OBS_DIM * 4], rew[4]; static int32_t act[7 * 4]; static unsigned char te[4], tr[4];
    int fail = 0, dr_world = argc > 3 && !strcmp(argv[3], "dr");      /* default: flat deterministic world (regression gate); 'dr': procedural terrain + domain randomisation */
    for (int sc = 0; sc < 5; sc++) {
        static ViperEnv e; memset(&e, 0, sizeof(e));
        e.observations = obs; e.actions = act; e.rewards = rew; e.terminals = te; e.truncations = tr;
        viper_env_init(&e, 777u + sc, 1, sc, level);
        if (!dr_world) { e.legacy_world = 1; viper_env_reset(&e); viper_env_write_obs(&e); }
        int ok = 0, crash = 0, trunc = 0, n = 0;
        int traffic_n[2] = {0, 0}, traffic_ok[2] = {0, 0};
        float ret = 0;
        long guard = 0;
        while (n < episodes && guard++ < 4000000) {
            for (int a = 0; a < e.n_agents; a++) viper_autopilot_action(&e, a, act + a * 7);
            viper_env_step(&e);
            ret += rew[0];
            if (te[0] || tr[0]) {
                n++;
                if (sc == 0 && e.log.last_mode < 2) {
                    int mode = e.log.last_mode;
                    traffic_n[mode]++;
                    if (te[0] && rew[0] > 0.5f) traffic_ok[mode]++;
                }
                if (tr[0]) trunc++; else if (rew[0] > 0.5f) ok++; else crash++;
                if (getenv("VERBOSE")) printf("   ep mode=%d term=%d trunc=%d r=%.2f reason=%d x=%.0f agl=%.0f\n", e.log.last_mode, te[0], tr[0], rew[0], e.log.last_crash, e.log.last_x, e.log.last_agl);
            }
        }
        printf("%-12s episodes=%d success=%d crash/dead=%d timeout=%d  mean_ret_per_step=%.4f\n", NAMES[sc], n, ok, crash, trunc, ret / (float)(guard + 1));
        if (sc == 0)
            printf("  teacher takeoff=%d/%d (%.1f%%), landing=%d/%d (%.1f%%)\n",
                   traffic_ok[0], traffic_n[0], 100.0f * traffic_ok[0] / (float)(traffic_n[0] ? traffic_n[0] : 1),
                   traffic_ok[1], traffic_n[1], 100.0f * traffic_ok[1] / (float)(traffic_n[1] ? traffic_n[1] : 1));
        if (sc == 0 && ok < n * 0.6) fail = 1;
    }
    printf(fail ? "SCENARIOS: traffic-ops autopilot success below 60%%\n" : "SCENARIOS: done\n");
    return fail;
}

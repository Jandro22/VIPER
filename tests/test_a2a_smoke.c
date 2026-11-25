/* test_a2a_smoke.c - Sprint 1 BVR / WVR smoke check: the scripted tactician against the scripted Red (the same tactician on
 * the same stack) must use the manoeuvres the control law matters for - crank during support, notch against an inbound
 * missile, a yo-yo in the merge - without departing or flying into the ground.  Mid-air collisions are reported, not gated.
 * usage: test_a2a_smoke [episodes=60] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fcc.h"
#include "viper_dlz_lut.h"

static ViperEnv E;
static float OBS[VIPER_OBS_DIM], REW[1]; static unsigned char MASK[VIPER_MASK_DIM], TERM[1], TRUNC[1]; static int32_t ACT[VIPER_ACT_BRANCHES];

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 60, fail = 0;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    viper_terrain_pool_init();
    for (int sc = SCEN_BVR; sc <= SCEN_WVR; sc++) {
        int wins = 0, to = 0, terr = 0, mid = 0, dep = 0, crank = 0, notch = 0, yoyo = 0, shots = 0;
        for (int k = 0; k < n; k++) {
            memset(&E, 0, sizeof(E));
            E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
            viper_env_init(&E, 31u + k, 1, sc, 2);
            E.dr_scale = (k & 1) ? 1.0f : 0.0f; E.next_episode_seed = 880000u + 7919u * k; E.next_episode_level = 2; viper_env_reset(&E); viper_env_write_obs(&E);
            int cr = 0, nt = 0, yy = 0, dp = 0; float agl = 0.0f;
            for (int s = 0; s < 4000; s++) {
                viper_tactician(OBS, MASK, 0, ACT);
                const JetState* j = &E.jets[0];
                if (j->alive && !j->wow && (j->alpha > 30.0f * 0.01745f || fabsf(j->beta) > 25.0f * 0.01745f)) dp = 1;
                if (j->alive) agl = j->agl;
                int tg = ACT[A_TGT];
                if (tg < 16 && E.fcc[0].own_msl_n > 0 && ACT[A_REF] == REF_TARGET_LOS && abs(ACT[A_DAZ] - VIPER_DAZ_ZERO) == 3) cr = 1;
                if (ACT[A_REF] == REF_NOTCH_L || ACT[A_REF] == REF_NOTCH_R) nt = 1;
                if (ACT[A_REF] == REF_LEAD && ACT[A_DEL] != VIPER_DEL_ZERO) yy = 1;
                viper_env_step(&E);
                if (TERM[0] || TRUNC[0]) break;
            }
            wins += E.last_episode_success; to += TRUNC[0]; crank += cr; notch += nt; yoyo += yy; dep += dp; shots += (int)E.last_metrics[VM_SHOTS];
            int cause = (int)E.last_metrics[VM_CRASH_REASON];
            if (cause == CRASH_HULL && agl > 300.0f) mid++;                 /* hull contact well above the ground: a collision */
            else if (cause == CRASH_HULL || cause == CRASH_SINK) terr++;
        }
        int ok = notch > n / 4 && dep == 0 && terr <= n / 50 && shots > n / 4 && (sc == SCEN_BVR ? crank > n / 8 : yoyo > n / 8);
        printf("%s  episodes %d  wins %d  timeouts %d  terrain %d  mid-air %d | episodes using crank %d, notch %d, yo-yo %d | launches %d | departures %d  %s\n",
               sc == SCEN_BVR ? "BVR" : "WVR", n, wins, to, terr, mid, crank, notch, yoyo, shots, dep, ok ? "ok" : "FAIL");
        fail += !ok;
    }
    printf("A2A SMOKE: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}

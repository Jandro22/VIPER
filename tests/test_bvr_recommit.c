/* Flat BVR recommitment regression (same 100 seeds as test_scenarios). Re-based in cycle 4 when red began notching missiles instead of climbing (60 wins / 0 timeouts -> ~30 / ~60: draws are now realistic); zoom proxies <= 2 (both are search-mode ceiling climbs with no contact, not pursuit stalls).  */
#include <stdio.h>
#include <string.h>
#include "viper_env.h"
#include "viper_sim.h"

int main(void) {
    static ViperEnv e;
    static float obs[4 * VIPER_OBS_DIM], rew[4];
    static int32_t act[4 * VIPER_ACT_BRANCHES];
    static unsigned char term[4], trunc[4];
    e.observations = obs; e.actions = act; e.rewards = rew;
    e.terminals = term; e.truncations = trunc;
    viper_env_init(&e, 778u, 1, SCEN_BVR, 2);
    e.dr_scale = 0.0f; viper_env_reset(&e); viper_env_write_obs(&e);
    int episodes = 0, wins = 0, timeouts = 0, zooms = 0, zoom = 0;
    for (int step = 0; episodes < 100 && step < 4000000; step++) {
        const JetState* j = &e.jets[0];
        if (j->pitch > 45.0f * 0.01745329252f && j->V < 195.0f && j->agl > 600.0f) zoom = 1;
        viper_autopilot_action(&e, 0, act);
        viper_env_step(&e);
        if (term[0] || trunc[0]) {
            episodes++; wins += term[0] && rew[0] > 0.5f;
            timeouts += !!trunc[0]; zooms += zoom; zoom = 0;
        }
    }
    int ok = episodes == 100 && wins >= 20 && timeouts < 70 && zooms <= 2;
    printf("BVR recommit: %d episodes, %d wins, %d timeouts, %d zoom proxies: %s\n",
           episodes, wins, timeouts, zooms, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

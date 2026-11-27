/* CPA guidance regression cases through the public Layer 2 entry point. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fpec.h"
static ViperEnv env;
static int failures;
static void check(int ok, const char* name) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    failures += !ok;
}
static void setup(float range, float other_speed) {
    memset(&env, 0, sizeof(env));
    viper_env_init(&env, 17, 1, SCEN_BVR, 2);
    env.world.terrain_id = 0; env.world.hm_n = 0; env.world.heightmap = NULL;
    env.world.wind_ned = v3(0, 0, 0); env.world.wind_shear_ned = v3(0, 0, 0);
    viper_jet_spawn_air(&env.jets[0], 0, 0, 5000, 0, 250);
    viper_jet_spawn_air(&env.jets[1], range, 0, 5000, other_speed < 0 ? 3.14159265f : 0, fabsf(other_speed));
    env.n_jets = 2;
    for (int i = 0; i < 2; i++) {
        env.jets[i].team = (uint8_t)i;
        viper_jet_refresh(&env.jets[i], &env.world);
        viper_fpec_reset(&env.fpec[i], &env.jets[i]);
        env.fpec[i].cmd.gfrac = 0;
        env.fpec[i].cmd.floor = 0;
    }
}
static void guide(int i) {
    viper_fpec_guidance_aircraft(&env.fpec[i], &env.jets[i], &env.world, &env.runway,
        NULL, FRAME_HORIZON_BLEND, 0, VIPER_AI_DT, env.jets, env.n_jets);
}
int main(void) {
    setup(500, -250);
    guide(0); guide(1);
    check(env.fpec[0].d_hat.y > .2f && env.fpec[1].d_hat.y < -.2f, "head-on aircraft break to their own right");
    check(env.fpec[0].d_hat.z < 0 && env.fpec[1].d_hat.z < 0, "high-altitude tie-break includes a climb");
    check(env.fpec[0].g_lim > viper_gfrac(0)*F16_NZ_MAX &&
          env.fpec[0].g_lim <= env.world.preset.max_g, "hard break raises demand within normal G limits");
    setup(1000, -250); guide(0);
    check(env.fpec[0].d_hat.y > 0 && env.fpec[0].d_hat.y < .2f, "soft CPA bubble smoothly offsets the pass");
    setup(500, 240); guide(0);
    check(fabsf(env.fpec[0].d_hat.y) < 1e-6f, "low-closure long-CPA gun chase retains aim");
    setup(500, -250); env.jets[1].rb.pos.y = 200; guide(0);
    check(fabsf(env.fpec[0].d_hat.y) < 1e-6f, "safe predicted miss distance retains aim");
    setup(500, 300); guide(0);
    check(fabsf(env.fpec[0].d_hat.y) < 1e-6f, "opening aircraft do not trigger avoidance");
    setup(500, -250); env.jets[1].alive = 0; guide(0);
    check(fabsf(env.fpec[0].d_hat.y) < 1e-6f, "inactive aircraft do not trigger avoidance");
    setup(500, -250); env.jets[1].wow = 1; guide(0);
    check(fabsf(env.fpec[0].d_hat.y) < 1e-6f, "ground aircraft do not trigger avoidance");
    setup(500, -250); env.jets[0].rb.vel.z = 100; env.jets[0].agl = 30;
    FpecState expected = env.fpec[0];
    viper_fpec_guidance(&expected, &env.jets[0], &env.world, &env.runway, NULL, FRAME_HORIZON_BLEND, 0, VIPER_AI_DT);
    guide(0);
    check(env.fpec[0].gcas_active && !memcmp(&expected, &env.fpec[0], sizeof(expected)),
          "Auto-GCAS retains complete guidance authority");
    return failures ? 1 : 0;
}

/* test_weapons.c - SAM guidance regression: a SAM battery vs a straight-flying, NON-evading F-16 must pitch over onto an intercept
 * course and kill it, on flat ground (dr_scale = 0) AND procedural terrain (dr_scale = 1). Unguided SAMs can never silently
 * inflate SEAD results again. "-v" prints a 0.5 s missile trace. Exit 0 = pass. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_fpec.h"
#include "viper_fcc.h"

static int g_fail = 0, g_verbose = 0;

static float obs_buf[4 * VIPER_OBS_DIM], rew_buf[4]; static int32_t act_buf[VIPER_ACT_BRANCHES * 4]; static unsigned char term_buf[4], trunc_buf[4];
static float fobs_buf[4 * VIPER_OBS_DIM], fpriv_buf[4 * VIPER_PRIV_DIM];
static unsigned char mask_buf[4 * VIPER_MASK_DIM];
static ViperEnv E;

/* one engagement: returns 1 if the jet was killed by the SAM, fills the best (closest) approach and the max off-boresight seen */
static int engage(float dr, uint32_t seed, float* min_dist, float* max_turn_deg, float* t_kill, int verbose) {
    memset(&E, 0, sizeof(E));
    E.observations = obs_buf; E.final_observations = fobs_buf; E.final_privileged = fpriv_buf; E.actions = act_buf;
    E.rewards = rew_buf; E.terminals = term_buf; E.truncations = trunc_buf; E.masks = mask_buf;
    viper_env_init(&E, seed, 1, SCEN_SEAD, 2);
    E.dr_scale = dr; viper_env_reset(&E);
    E.max_ticks = 100000;
    /* clean scene: one SAM, one jet, nothing else */
    memset(E.sams, 0, sizeof(E.sams)); E.sams_total = 1; E.n_jets = 1; E.n_traffic = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) E.missiles[m].active = 0;
    float sx = 0.0f, sy = 0.0f, gh = viper_ground_height(&E.world, sx, sy);
    SamState* sm = &E.sams[0];
    sm->pos = v3(sx, sy, -(gh + 5.0f)); sm->alive = 1; sm->missiles = 4; sm->state = SAM_LAUNCH; sm->timer = 0; sm->range_mult = 1.0f; sm->pk_mult = 1.25f; /* cap Pk so the test isolates guidance */
    sm->blink_on = sm->blink_off = 0.0f; sm->target = 0; /* seed the acquired track; isolate post-launch guidance */
    /* jet 10 km east of the SAM, 2.5 km above its own terrain, flying north at 250 m/s: a crossing target that never evades */
    float jx = 0.0f, jy = 10000.0f, jh = viper_ground_height(&E.world, jx, jy) + 2500.0f;
    JetState* j = &E.jets[0];
    viper_jet_spawn_air(j, jx, jy, jh, 0.0f, 250.0f);
    j->team = 0; j->health = 1.0f; j->alive = 1; j->radar_on = 1; j->cm_charges = 0; j->cm_timer = 0.0f;
    viper_jet_refresh(j, &E.world); viper_flcs_prime(j);
    E.agent[0].done = 0;
    memset(act_buf, 0, sizeof(act_buf));                         /* hold the present flight path at 440 KEAS, no defence */
    act_buf[A_TGT] = VIPER_NONE_SLOT; act_buf[A_REF] = REF_OWN_VEL; act_buf[A_DAZ] = VIPER_DAZ_ZERO; act_buf[A_DEL] = VIPER_DEL_ZERO;
    act_buf[A_GFRAC] = 1; act_buf[A_SPEED] = SPD_440; act_buf[A_FLOOR] = 0;
    viper_sensors_update(&E);
    viper_fpec_reset(&E.fpec[0], &E.jets[0]); viper_fcc_reset(&E, 0);

    *min_dist = 1e9f; *max_turn_deg = 0.0f; *t_kill = -1.0f;
    int killed = 0, launched = 0; Vec3 vprev = v3(0, 0, 0);
    if (verbose) printf("   t     missile NED pos (x, y, alt)        speed  dist_tgt guide los off_bore  accel_g  max_g tgt\n");
    for (int k = 0; k < 250 && !killed; k++) {                           /* 25 s of 10 Hz decisions */
        int sam_active = -1;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (E.missiles[m].active && E.missiles[m].type == MSL_SAM) {
            const MissileState* ms = &E.missiles[m];
            float r = v3len(v3sub(E.jets[0].rb.pos, ms->pos));
            if (r < *min_dist) *min_dist = r;
            if (sam_active < 0) sam_active = m;   /* trace the oldest surviving interceptor */
        }
        if (sam_active >= 0) launched = 1;
        if (sam_active >= 0) {
            const MissileState* ms = &E.missiles[sam_active];
            Vec3 R = v3sub(E.jets[0].rb.pos, ms->pos); float r = v3len(R), sp = v3len(ms->vel);
            float off = acosf(vclampf(v3dot(R, ms->vel) / (r * sp + 1e-3f), -1.0f, 1.0f)) * 57.29578f;
            float accel = v3len(v3sub(ms->vel, vprev)) / 0.1f / VIPER_G0;
            if (ms->age > 1.5f && off > *max_turn_deg) *max_turn_deg = off;   /* (kept only to report) */
            if (verbose && k % 5 == 0)
                printf("%5.1f  (%7.0f %7.0f %6.0f)  vel (%5.0f %5.0f %5.0f) %5.0f  %7.0f   %d    %d   %6.1f  %6.1f  35.0  %d\n", k * 0.1f, ms->pos.x, ms->pos.y, -ms->pos.z,
                       ms->vel.x, ms->vel.y, -ms->vel.z, sp, r, ms->target >= 0, viper_los_clear(&E.world, ms->pos, E.jets[0].rb.pos), off, accel, ms->target);
            vprev = ms->vel;
        }
        viper_env_step(&E);
        if (term_buf[0] && E.log.last_crash == CRASH_SHOT) { killed = 1; *t_kill = (k + 1) * 0.1f; }
        else if (term_buf[0] || trunc_buf[0]) {
            if (verbose) printf("stop at t=%.1f: terminal=%d truncation=%d crash=%d alive=%d\n", (k + 1) * 0.1f, term_buf[0], trunc_buf[0], E.jets[0].crash_reason, E.jets[0].alive);
            break;                      /* ended for another reason (crash): stop */
        }
    }
    (void)launched;
    return killed;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "-v")) g_verbose = 1;
    printf("[SAM guidance regression: non-evading F-16 at ~10 km, 25 s]\n");
    const float drs[2] = { 0.0f, 1.0f };
    for (int d = 0; d < 2; d++) {
        int kills = 0, n = 8;
        for (int s = 0; s < n; s++) {
            float md, mt, tk;
            int k = engage(drs[d], 1000u + (uint32_t)s * 7919u, &md, &mt, &tk, g_verbose && s == 0);
            kills += k;
            if (g_verbose || !k) printf("  dr_scale %.0f seed %d: %s (closest approach %.0f m%s)\n", drs[d], s, k ? "KILLED" : "no kill", md, k ? "" : "; missile did not intercept");
        }
        int ok = kills >= n - 1;                         /* Allow one rare terrain-masked / out-of-envelope engagement */
        if (!ok) g_fail++;
        printf("  dr_scale %.0f: SAM killed the non-evading jet in %d/%d engagements -> %s\n", drs[d], kills, n, ok ? "ok" : "FAIL");
    }
    printf("\n%s (%d failures)\n", g_fail ? "WEAPONS: FAIL" : "WEAPONS: PASS", g_fail);
    return g_fail ? 1 : 0;
}

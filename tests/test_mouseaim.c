/* test_mouseaim.c - the mouse-aim instructor flying the real physics + FLCS (other jets removed).
 * For a set of aim changes: time until the flight path is within 3 deg, overshoot after that, departures, and the
 * "wobble" (peak roll rate while tracking a small offset).  Also: overrides take over and hand back.  Exit 0 = pass. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_mouseaim.h"
#include "viper_dlz_lut.h"

static ViperEnv E;
static float obs[VIPER_OBS_DIM], rew[1]; static int32_t act[VIPER_ACT_BRANCHES];
static unsigned char mask[VIPER_MASK_DIM], term[1], trunc_[1];
static int fails;

static void setup(uint32_t seed) {
    memset(&E, 0, sizeof(E));
    E.observations = obs; E.actions = act; E.rewards = rew; E.terminals = term; E.truncations = trunc_; E.masks = mask;
    viper_env_init(&E, seed, 1, SCEN_BVR, 0);
    viper_env_reset(&E); E.tick = 0; E.max_ticks = 1000000u;
    for (int i = 1; i < E.n_jets; i++) E.jets[i].alive = 0;
    E.player_jet = 0;
    viper_mouseaim_reset(&E.player_aim, &E.jets[0]);
    E.player_aim.enabled = 1;
}

static inline Vec3 rot_about(Vec3 v, Vec3 axis, float a) {           /* Rodrigues */
    return v3add(v3add(v3scale(v, cosf(a)), v3scale(v3cross(axis, v), sinf(a))), v3scale(axis, v3dot(axis, v) * (1 - cosf(a))));
}
static float path_err_deg(void) {
    const JetState* j = &E.jets[0];
    Vec3 v = v3scale(j->rb.vel, 1.0f / fmaxf(v3len(j->rb.vel), 1.0f));
    float c = v3dot(v, E.player_aim.aim); c = c > 1 ? 1 : (c < -1 ? -1 : c);
    return acosf(c) * 57.29578f;
}

/* fly `seconds` at 100 Hz physics; returns time to < 3 deg (or -1) and fills overshoot / peak roll rate after capture */
static float fly(float seconds, float* overshoot, float* p_peak, int* departed) {
    float t_cap = -1.0f; *overshoot = 0.0f; *p_peak = 0.0f; *departed = 0;
    int ticks = (int)(seconds * 10.0f);
    for (int k = 0; k < ticks; k++) {
        viper_env_tick(&E);
        const JetState* j = &E.jets[0];
        if (!j->alive) { *departed = 2; return -1.0f; }
        if (j->alpha > 30.0f * 0.0174533f || fabsf(j->beta) > 25.0f * 0.0174533f) *departed = 1;
        float err = path_err_deg(), t = (k + 1) * 0.1f;
        if (t_cap < 0 && err < 3.0f) t_cap = t;
        if (getenv("MA_TRACE") && k % 2 == 0) printf("    t %5.1f err %6.2f theta %5.2f blend %.2f bank %7.1f p %6.2f nz %5.2f V %5.0f alt %6.0f\n", t, err,
            E.player_aim.theta * 57.3f, E.player_aim.blend, j->roll * 57.3f, j->rb.omega.x, j->nz, j->V, -j->rb.pos.z);
        if (t_cap >= 0 && t > t_cap + 1.5f) { if (err > *overshoot) *overshoot = err; if (fabsf(j->rb.omega.x) > *p_peak) *p_peak = fabsf(j->rb.omega.x); }
    }
    return t_cap;
}

static void check(int ok, const char* what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; }

int main(void) {
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { fprintf(stderr, "run from the repository root\n"); return 2; }
    struct { const char* name; float yaw_deg, pitch_deg, limit_s, max_over; } cases[] = {
        { "small offset 4 deg right (gun tracking)", 4, 0, 3.0f, 1.5f },
        { "small offset 3 deg up", 0, 3, 3.0f, 1.5f },
        { "90 deg right turn", 90, 0, 13.0f, 3.0f },
        { "60 deg climb", 0, 60, 8.0f, 3.5f },
        { "150 deg reversal left", -150, 0, 17.5f, 3.5f },
        { "45 deg dive right", 45, -45, 9.0f, 3.5f },
    };
    printf("[mouse-aim instructor]\n");
    for (int c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++) {
        setup(11 + c);
        /* settle on the initial path, then turn the aim about world-down (yaw) and the jet's right axis (pitch) */
        float o, p; int dep; fly(3.0f, &o, &p, &dep);
        const JetState* j = &E.jets[0];
        float hdg = atan2f(j->rb.vel.y, j->rb.vel.x) + cases[c].yaw_deg * 0.0174533f;
        float el = atan2f(-j->rb.vel.z, hypotf(j->rb.vel.x, j->rb.vel.y)) + cases[c].pitch_deg * 0.0174533f;
        Vec3 a = v3(cosf(el) * cosf(hdg), cosf(el) * sinf(hdg), -sinf(el));      /* NED: up is -z */
        E.player_aim.aim = a;
        float t = fly(cases[c].limit_s + 6.0f, &o, &p, &dep);
        char line[200];
        snprintf(line, sizeof line, "%-40s capture %5.2f s (limit %.0f)  error 1.5 s after capture, worst %.2f deg  peak roll rate after %.2f rad/s  departure %d",
                 cases[c].name, t, cases[c].limit_s, o, p, dep);
        check(t > 0 && t <= cases[c].limit_s && o <= cases[c].max_over && !dep && (c > 1 || p < 0.35f), line);
    }
    /* overrides: W pulls past the aim, release returns to it */
    setup(40);
    float o, p; int dep; fly(2.0f, &o, &p, &dep);
    E.player_aim.pitch_ovr = 1; fly(1.5f, &o, &p, &dep);
    float away = path_err_deg();
    E.player_aim.pitch_ovr = 0; float t = fly(10.0f, &o, &p, &dep);
    char line[200];
    snprintf(line, sizeof line, "pitch override moved the path %.0f deg off the aim; back within 3 deg %.1f s after release", away, t);
    check(away > 15.0f && t > 0 && t < 10.0f && !dep, line);
    setup(41); fly(2.0f, &o, &p, &dep);
    E.player_aim.roll_ovr = 1; fly(1.0f, &o, &p, &dep);
    float rolled = fabsf(E.jets[0].roll) * 57.29578f; E.player_aim.roll_ovr = 0;
    snprintf(line, sizeof line, "roll override: %.0f deg of bank in 1 s", rolled);
    check(rolled > 60.0f, line);
    printf("MOUSE AIM: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

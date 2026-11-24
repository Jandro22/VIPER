/* test_physics_sanity.c - Milestone 1 gate:
 *   atmosphere, 1G trim, 9G turn energy bleed, full runway takeoff + landing, crash detection,
 *   1,000,000 randomized action steps with NaN guards, and a valid .acmi output.
 * Exit code 0 = all pass. Pass "-v" for telemetry. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_acmi.h"

static int g_fail = 0, g_verbose = 0;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } \
                              else if (g_verbose) { printf("  ok:   "); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define DEG(x) ((x) * 0.017453293f)

static ViperWorld W;
static ViperAcmi ACMI;
static double ACMI_T = 0.0;
static int ACMI_ON = 0;
static int ACMI_DIV = 0;

static void tick(JetState* j, const ViperCmd* c) {
    viper_jet_step(j, c, &W, VIPER_PHYS_DT);
    if (ACMI_ON && (++ACMI_DIV % 10) == 0) {
        viper_acmi_time(&ACMI, ACMI_T);
        viper_acmi_jet(&ACMI, 0x100, "F-16C", j, 1);
    }
    ACMI_T += VIPER_PHYS_DT;
}

/* ---------------- 1. atmosphere ---------------- */
static void test_atmosphere(void) {
    float rho, T, a, p;
    printf("[atmosphere]\n");
    viper_atmosphere(0.0f, &rho, &T, &a, &p);
    CHECK(fabsf(rho - 1.225f) < 0.003f && fabsf(a - 340.3f) < 0.5f, "SL rho=%.4f a=%.2f", rho, a);
    viper_atmosphere(11000.0f, &rho, &T, &a, &p);
    CHECK(fabsf(rho - 0.3639f) < 0.004f && fabsf(T - 216.65f) < 0.1f, "11km rho=%.4f T=%.2f", rho, T);
    viper_atmosphere(20000.0f, &rho, &T, &a, &p);
    CHECK(fabsf(rho - 0.0889f) < 0.003f, "20km rho=%.4f", rho);
}

/* ---------------- 2. level 1G trim ---------------- */
static void test_trim(void) {
    printf("[1G trim flight]\n");
    JetState j; ViperCmd c; viper_cmd_neutral(&c);
    const float h0 = 3000.0f, V0 = 200.0f;
    viper_jet_spawn_air(&j, 0, 0, h0, 0.0f, V0);
    float thr_i = 0.5f, nzmin = 9, nzmax = -9;
    for (int i = 0; i < 6000; i++) {                       /* 60 s */
        float h = -j.rb.pos.z, vh = -j.rb.vel.z;
        c.pitch = 1.0f + 0.003f * (h0 - h) - 0.15f * vh;
        c.roll = 0.0f;
        float ev = V0 - j.V;
        thr_i = vclampf(thr_i + 0.0005f * ev * VIPER_PHYS_DT * 100.0f * 0.01f, 0.0f, 1.0f);
        c.throttle = vclampf(thr_i + 0.02f * ev, 0.0f, 1.0f);
        tick(&j, &c);
        if (i > 2000) { nzmin = fminf(nzmin, j.nz); nzmax = fmaxf(nzmax, j.nz); }
    }
    float h = -j.rb.pos.z;
    printf("  h=%.1f V=%.1f alpha=%.2f deg de=%.2f deg nz[%.2f..%.2f] thr=%.2f\n", h, j.V, j.alpha * 57.3f,
           j.de * 57.3f, nzmin, nzmax, c.throttle);
    CHECK(!j.crashed, "no crash");
    CHECK(fabsf(h - h0) < 60.0f, "altitude held within 60 m (%.1f)", h - h0);
    CHECK(fabsf(j.V - V0) < 8.0f, "speed held within 8 m/s (%.1f)", j.V - V0);
    CHECK(nzmin > 0.9f && nzmax < 1.1f, "Nz settles at 1G [%.3f..%.3f]", nzmin, nzmax);
    CHECK(fabsf(j.roll) < DEG(2.0f) && fabsf(j.beta) < DEG(1.0f), "wings level, zero sideslip");
}

/* ---------------- 3. 9G turn ---------------- */
static void test_9g_turn(void) {
    printf("[9G turn]\n");
    JetState j; ViperCmd c; viper_cmd_neutral(&c);
    viper_jet_spawn_air(&j, 0, 0, 4000.0f, 0.0f, 250.0f);
    float Es0 = 4000.0f + 250.0f * 250.0f / (2 * VIPER_G0);
    float nzmax = 0, yaw_acc = 0, last_yaw = j.yaw, amax = 0;
    const float bank_target = DEG(83.0f);
    for (int i = 0; i < 1800; i++) {                       /* 18 s */
        float t = i * VIPER_PHYS_DT;
        c.throttle = 1.0f; c.ab = 0.0f;
        float bank_err = atan2f(sinf(bank_target - j.roll), cosf(bank_target - j.roll));
        c.roll = vclampf(2.5f * bank_err - 0.25f * j.rb.omega.x, -1.5f, 1.5f);
        c.pitch = (t < 1.5f) ? 1.0f : vclampf(1.0f + 4.0f * (t - 1.5f), 1.0f, 9.0f);
        tick(&j, &c);
        float dy = j.yaw - last_yaw; if (dy > 3.14159f) dy -= 6.28318f; if (dy < -3.14159f) dy += 6.28318f;
        yaw_acc += dy; last_yaw = j.yaw;
        if (t > 3.0f) { nzmax = fmaxf(nzmax, j.nz); }
        amax = fmaxf(amax, j.alpha);
        if (j.crashed || j.alpha >= F16_ALPHA_LIM || j.V < 200.0f) break;
        if (g_verbose && i % 100 == 0)
            printf("    t=%4.1f h=%6.0f V=%5.1f nz=%5.2f a=%5.1f roll=%5.1f M=%.2f\n", t, -j.rb.pos.z, j.V, j.nz,
                   j.alpha * 57.3f, j.roll * 57.3f, j.mach);
    }
    float Es1 = -j.rb.pos.z + j.V * j.V / (2 * VIPER_G0);
    printf("  Nz max=%.2f  Es %.0f -> %.0f m  V=%.1f  alpha max=%.1f  turned %.0f deg\n", nzmax, Es0, Es1, j.V,
           amax * 57.3f, yaw_acc * 57.3f);
    CHECK(!j.crashed, "no crash");
    CHECK(nzmax > 8.5f && nzmax < 9.7f, "peak Nz near 9 G (%.2f)", nzmax);
    CHECK(amax < DEG(26.0f), "9G maneuver stays inside the alpha limiter (%.1f deg)", amax * 57.3f);
    CHECK(Es1 < Es0 - 300.0f, "specific energy bleeds in sustained 9G turn (%.0f m lost)", Es0 - Es1);
    CHECK(fabsf(yaw_acc) > DEG(60.0f), "turns through >60 deg before the alpha envelope limits the maneuver (%.0f deg)", fabsf(yaw_acc) * 57.3f);
}


/* ---------------- 3b. combat maneuver stress suite (departure resistance) ---------------- */
static void maneuver_cmd(int m, float t, ViperCmd* c) {
    viper_cmd_neutral(c); c->throttle = 1.0f; c->ab = 1.0f; c->pitch = 1.0f; c->roll = 0.0f;
    if (t < 0.5f) return;
    switch (m) {
    case 0: c->pitch = 6.0f; break;                                              /* +6G pull */
    case 1: c->pitch = 9.0f; break;                                              /* +9G pull */
    case 2: c->roll = DEG(220.0f); break;                                        /* +220 dps roll */
    case 3: c->roll = -DEG(220.0f); break;                                       /* -220 dps roll */
    case 4: c->pitch = 5.0f; c->roll = DEG(120.0f); break;                       /* combined break turn */
    case 5: c->pitch = (t < 3.5f) ? 6.0f : (t < 5.0f ? -2.0f : 6.0f); break;     /* full reversal +6 -> -2 -> +6 */
    }
}
static void test_combat_stress(void) {
    static const char* names[6] = { "+6G pull", "+9G pull", "+220dps roll", "-220dps roll", "+5G&+120dps break", "6G/-2G/6G reversal" };
    printf("[combat maneuver stress: 10 s open loop, AB100, 240 m/s]\n");
    const float alts[2] = { 1000.0f, 6000.0f };
    for (int ai = 0; ai < 2; ai++) for (int m = 0; m < 6; m++) {
        JetState j; ViperCmd c; viper_jet_spawn_air(&j, 0, 0, alts[ai], 0.0f, 240.0f);
        float amax = -90, amin = 90, bmax = 0, vmin = 1e9f;
        for (int i = 0; i < 1000; i++) {
            maneuver_cmd(m, i * VIPER_PHYS_DT, &c);
            viper_jet_step(&j, &c, &W, VIPER_PHYS_DT);
            float a = j.alpha / DEG(1.0f), b = fabsf(j.beta / DEG(1.0f));
            if (a > amax) amax = a; if (a < amin) amin = a; if (b > bmax) bmax = b; if (j.V < vmin) vmin = j.V;
            if (j.crashed) break;
        }
        int ok = !j.crashed && amax <= 28.0f && amin >= -28.0f && bmax <= 18.0f && vmin > 110.0f;
        CHECK(ok, "%-20s @%4.0f m: alpha [%.1f..%.1f] |beta| %.1f Vmin %.0f%s", names[m], alts[ai], amin, amax, bmax, vmin, j.crashed ? " CRASHED" : "");
    }
}

/* ---------------- 4. takeoff + 5. landing ---------------- */
typedef struct { float liftoff_x, liftoff_V, max_y; int ok; } TakeoffResult;

static float wrap(float a) { while (a > 3.14159f) a -= 6.28318f; while (a < -3.14159f) a += 6.28318f; return a; }

static void test_takeoff_and_landing(void) {
    printf("[takeoff]\n");
    JetState j; ViperCmd c; viper_cmd_neutral(&c);
    viper_jet_spawn_ground(&j, 0.0f, 0.0f, 0.0f, &W);
    ACMI_ON = viper_acmi_open(&ACMI, "sanity.acmi", "VIPER takeoff + landing", 36.0, -115.0);
    ACMI_T = 0; ACMI_DIV = 0;
    /* settle on brakes */
    c.brake_l = c.brake_r = 1.0f; c.pitch = 0.0f; c.throttle = 0.0f; c.gear = 1;
    for (int i = 0; i < 200; i++) tick(&j, &c);
    printf("  settled: h_cg=%.2f wow=%d pitch=%.2f deg\n", -j.rb.pos.z, j.wow, j.pitch * 57.3f);
    CHECK(j.wow && !j.crashed && fabsf(j.rb.vel.z) < 0.05f, "static on gear, no crash");

    float liftoff_x = -1, liftoff_V = 0, max_y = 0;
    int gear_up_started = 0, airborne = 0;
    float theta_t = 0.0f;
    for (int i = 0; i < 6000 && !j.crashed; i++) {
        float t = i * VIPER_PHYS_DT;
        float psi = wrap(j.yaw);
        c.throttle = 1.0f; c.ab = 1.0f; c.brake_l = c.brake_r = 0.0f; c.speedbrake = 0.0f;
        c.nws = vsatf(-0.03f * j.rb.pos.y - 2.0f * psi);
        c.rudder = 0.0f;
        c.roll = 2.0f * (0.0f - j.roll);
        float vr = 72.0f;
        if (j.gear_pos > 0.5f) {
            c.gear = 1;
            theta_t = (j.V > vr) ? DEG(12.0f) : 0.0f;
            if (j.V > 70.0f && j.V <= vr) theta_t = 0.0f;
            c.pitch = j.wow ? vclampf(1.2f * (theta_t - j.pitch), -0.1f, 0.2f) : DEG(14.0f);
            if (j.V > vr) theta_t = DEG(12.0f);
            if (!j.wow && j.agl > 15.0f) { gear_up_started = 1; c.gear = 0; }
        } else {
            /* gear up: Nz-command climb at ~14 deg */
            float thetat = DEG(14.0f);
            c.gear = 0;
            c.pitch = vclampf(cosf(j.pitch) + 4.0f * (thetat - j.pitch), 0.5f, 3.0f);
        }
        if (gear_up_started) c.gear = 0;
        tick(&j, &c);
        if (!j.wow && liftoff_x < 0) { liftoff_x = j.rb.pos.x; liftoff_V = j.V; }
        if (j.wow) max_y = fmaxf(max_y, fabsf(j.rb.pos.y));
        if (j.agl > 5.0f) airborne = 1;
        if (g_verbose && i % 100 == 0)
            printf("    t=%4.1f x=%6.0f y=%5.1f V=%5.1f pitch=%5.1f agl=%5.1f wow=%d gear=%.2f\n", t, j.rb.pos.x,
                   j.rb.pos.y, j.V, j.pitch * 57.3f, j.agl, j.wow, j.gear_pos);
        if (airborne && j.agl > 250.0f && j.gear_pos < 0.01f) break;
    }
    printf("  liftoff at x=%.0f m V=%.1f m/s (%.0f kt)  max |y|=%.1f m  crash=%d(%d) agl=%.0f gear=%.2f V=%.0f\n",
           liftoff_x, liftoff_V, liftoff_V * 1.944f, max_y, j.crashed, j.crash_reason, j.agl, j.gear_pos, j.V);
    CHECK(!j.crashed, "no crash on takeoff");
    CHECK(liftoff_x > 300.0f && liftoff_x < 2000.0f, "liftoff within runway (x=%.0f m of 2700)", liftoff_x);
    CHECK(liftoff_V > 65.0f && liftoff_V < 95.0f, "liftoff speed plausible (%.0f kt)", liftoff_V * 1.944f);
    CHECK(max_y < 10.0f, "stayed on runway during roll (%.1f m)", max_y);
    CHECK(j.agl > 200.0f && j.gear_pos < 0.01f, "climbed out with gear retracted (agl=%.0f)", j.agl);

    /* ---- landing ---- */
    printf("[landing]\n");
    JetState l; viper_jet_spawn_air(&l, -1800.0f, 0.0f, 100.0f, 0.0f, 80.0f);
    l.gear_pos = 1.0f; l.gear_cmd = 1; l.power = 0.4f;
    viper_flcs_prime(&l);
    float x_aim = 300.0f, gs_tan = tanf(DEG(3.0f));
    float thr_i = 0.4f, td_x = -1, td_sink = 0, td_V = 0, max_y2 = 0;
    int was_wow = 0, stopped = 0;
    for (int i = 0; i < 12000 && !l.crashed; i++) {
        float t = i * VIPER_PHYS_DT;
        float psi = wrap(l.yaw);
        float vh = -l.rb.vel.z;
        float h = l.agl;
        c.gear = 1; c.ab = 0.0f; c.speedbrake = 0.0f;
        if (!l.wow) {
            float h_ref = (x_aim - l.rb.pos.x) * gs_tan;
            float ev = 78.0f - l.V;
            thr_i = vclampf(thr_i + 0.0008f * ev, 0.05f, 1.0f);
            c.throttle = vclampf(thr_i + 0.03f * ev, 0.0f, 1.0f);
            float vh_cmd = -gs_tan * l.gs + 0.08f * (h_ref - h);
            if (h < 18.0f) vh_cmd = fmaxf(vh_cmd, -fmaxf(0.35f, 0.17f * h));
            if (h < 6.0f) c.throttle = 0.0f;
            float gamma_cmd = atan2f(vh_cmd, fmaxf(l.gs, 1.0f));
            float alpha_ref = vclampf(DEG(11.5f) * (78.0f / fmaxf(l.V, 1.0f)) *
                                      (78.0f / fmaxf(l.V, 1.0f)), DEG(4.0f), DEG(13.0f));
            c.pitch = vclampf(gamma_cmd + alpha_ref, DEG(-2.0f), DEG(14.0f));
            c.brake_l = c.brake_r = 0.0f;
            c.roll = vclampf(-0.01f * l.rb.pos.y - 2.0f * psi, -0.3f, 0.3f);
            c.nws = 0.0f;
        } else {
            c.throttle = 0.0f;
            c.pitch = (l.pitch > DEG(1.0f)) ? -0.08f : 0.0f;
            c.nws = vsatf(-0.03f * l.rb.pos.y - 2.0f * psi);
            c.roll = 0.0f;
            float b = (l.pitch < DEG(3.0f)) ? 1.0f : 0.0f;   /* brake once nose is down */
            c.brake_l = c.brake_r = b;
            max_y2 = fmaxf(max_y2, fabsf(l.rb.pos.y));
        }
        float pre_vz = l.rb.vel.z;
        tick(&l, &c);
        if (!was_wow && l.wow) { td_x = l.rb.pos.x; td_sink = pre_vz; td_V = l.V; }
        was_wow = l.wow;
        if (g_verbose && i % 100 == 0)
            printf("    t=%5.1f x=%6.0f y=%5.1f h=%5.1f V=%5.1f vh=%5.2f pitch=%5.1f alpha=%5.1f wow=%d thr=%.2f\n", t, l.rb.pos.x,
                   l.rb.pos.y, l.agl, l.V, -l.rb.vel.z, l.pitch * 57.3f, l.alpha * 57.3f, l.wow, c.throttle);
        if (l.wow && l.gs < 2.0f) { stopped = 1; break; }
    }
    printf("  touchdown x=%.0f m sink=%.2f m/s V=%.1f m/s  rollout end x=%.0f m V=%.1f  max|y|=%.1f crash=%d(%d)\n", td_x,
           td_sink, td_V, l.rb.pos.x, l.gs, max_y2, l.crashed, l.crash_reason);
    CHECK(!l.crashed, "no crash on landing");
    CHECK(td_x > 0.0f && td_x < 1500.0f, "touchdown in the zone (x=%.0f m)", td_x);
    CHECK(td_sink < 3.5f, "smooth touchdown sink rate (%.2f m/s)", td_sink);
    CHECK(stopped && l.rb.pos.x < 2700.0f, "full stop on the runway (x=%.0f m)", l.rb.pos.x);
    CHECK(max_y2 < 12.0f, "centerline kept (%.1f m)", max_y2);

    if (ACMI_ON) { viper_acmi_close(&ACMI); ACMI_ON = 0; }
}

/* ---------------- 6. crash detection ---------------- */
static void test_crash_detection(void) {
    printf("[crash detection]\n");
    ViperCmd c; viper_cmd_neutral(&c);
    JetState j;
    /* gear up belly landing */
    viper_jet_spawn_air(&j, 0, 0, 8.0f, 0.0f, 80.0f); j.gear_pos = 0.0f;
    j.rb.vel.z = 14.0f; c.gear = 0;
    c.throttle = 0.3f; c.pitch = 0.6f;
    for (int i = 0; i < 600 && !j.crashed; i++) tick(&j, &c);
    CHECK(j.crashed && j.crash_reason == CRASH_HULL, "gear-up touchdown is a hull strike (reason %d)", j.crash_reason);
    /* excessive sink rate with gear down */
    viper_jet_spawn_air(&j, 0, 0, 8.0f, 0.0f, 80.0f); j.gear_pos = 1.0f; j.gear_cmd = 1;
    j.rb.vel.z = 10.0f;
    c.gear = 1; c.throttle = 0.0f; c.pitch = -0.15f;
    for (int i = 0; i < 400 && !j.crashed; i++) tick(&j, &c);
    CHECK(j.crashed && (j.crash_reason == CRASH_SINK || j.crash_reason == CRASH_HULL),
          "9 m/s sink-rate arrival destroys the aircraft (reason %d)", j.crash_reason);
    /* gear deploy blocked above 300 kt */
    viper_jet_spawn_air(&j, 0, 0, 3000.0f, 0.0f, 220.0f);
    c.gear = 1; c.throttle = 0.8f; c.pitch = 1.0f;
    for (int i = 0; i < 300; i++) tick(&j, &c);
    CHECK(j.gear_pos == 0.0f, "gear deploy blocked at 220 m/s (pos %.2f)", j.gear_pos);
}

/* ---------------- 7. fuzz ---------------- */
static uint32_t rng_s = 0x1234567u;
static uint32_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return rng_s; }
static float rndf(float lo, float hi) { return lo + (hi - lo) * ((rnd() >> 8) * (1.0f / 16777216.0f)); }

static void respawn(JetState* j) {
    if (rnd() & 1) {
        viper_jet_spawn_ground(j, 0, 0, rndf(-0.3f, 0.3f), &W);
        if (rnd() & 1) { j->rb.vel.x = rndf(0.0f, 90.0f); }
    } else {
        viper_jet_spawn_air(j, rndf(-5000, 5000), rndf(-5000, 5000), rndf(300.0f, 12000.0f), rndf(-3.14f, 3.14f),
                            rndf(110.0f, 450.0f));
        j->rb.q = qfrom_euler(rndf(-3.0f, 3.0f), rndf(-1.2f, 1.2f), rndf(-3.14f, 3.14f));
        float V = j->V; j->rb.vel = qrot(j->rb.q, v3(V, 0, 0));
        if (rnd() & 1) { j->gear_pos = 1.0f; j->gear_cmd = 1; }
        viper_jet_refresh(j, &W);
        viper_flcs_prime(j);
    }
}

static void test_fuzz(long n_steps) {
    printf("[fuzz %ld randomized action steps]\n", n_steps);
    JetState j; ViperCmd c; viper_cmd_neutral(&c);
    respawn(&j);
    long crashes = 0, bad = 0, resets = 0;
    for (long s = 0; s < n_steps; s++) {
        c.pitch = rndf(-3.0f, 9.0f);                    /* random Nz (air) / rate (gear) */
        if (j.gear_pos > 0.5f) c.pitch = rndf(-0.17f, 0.35f);
        c.roll = rndf(-3.84f, 3.84f);
        c.nws = rndf(-1.0f, 1.0f); c.rudder = rndf(-1.0f, 1.0f);
        c.throttle = (float)(rnd() % 5) * 0.25f; c.ab = (float)(rnd() % 3) * 0.5f;
        c.brake_l = (rnd() & 1) ? 1.0f : 0.0f; c.brake_r = (rnd() & 1) ? 1.0f : 0.0f;
        c.speedbrake = (rnd() & 1) ? 1.0f : 0.0f; c.gear = (uint8_t)(rnd() & 1);
        for (int k = 0; k < VIPER_SUBSTEPS; k++) viper_jet_step(&j, &c, &W, VIPER_PHYS_DT);
        const float* f = (const float*)&j.rb;
        int finite = 1;
        for (int i = 0; i < 13; i++) if (!isfinite(f[i])) finite = 0;
        if (!finite || j.crash_reason == CRASH_NAN) { bad++; }
        if (j.crashed || -j.rb.pos.z > 25000.0f || j.rb.pos.z > 50.0f || (s % 2000) == 1999) {
            if (j.crashed) crashes++;
            respawn(&j); resets++;
        }
    }
    printf("  non-finite states: %ld, crashes(reset): %ld, resets: %ld\n", bad, crashes, resets);
    CHECK(bad == 0, "zero NaN/Inf over %ld steps", n_steps);
}

int main(int argc, char** argv) {
    long fuzz_n = 1000000;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v")) g_verbose = 1;
        else if (!strcmp(argv[i], "--fuzz") && i + 1 < argc) fuzz_n = atol(argv[++i]);
        else if (!strcmp(argv[i], "--quick")) fuzz_n = 20000;
    }
    viper_world_default(&W);
    test_atmosphere();
    test_trim();
    test_9g_turn();
    test_combat_stress();
    test_takeoff_and_landing();
    test_crash_detection();
    test_fuzz(fuzz_n);

    /* acmi sanity */
    FILE* f = fopen("sanity.acmi", "r");
    char line[256] = {0};
    int ok = 0, frames = 0;
    if (f) {
        if (fgets(line, sizeof line, f) && strstr(line, "FileType=text/acmi/tacview")) ok = 1;
        while (fgets(line, sizeof line, f)) if (line[0] == '#') frames++;
        fclose(f);
    }
    printf("[acmi]\n");
    CHECK(ok && frames > 100, "sanity.acmi valid header, %d frames", frames);

    printf("\n%s (%d failures)\n", g_fail ? "PHYSICS SANITY: FAIL" : "PHYSICS SANITY: PASS", g_fail);
    return g_fail ? 1 : 0;
}

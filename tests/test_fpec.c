/* test_fpec.c - Sprint 1 flight-control gates for the two-rate FPEC (no RL, no FCC):
 *   a) envelope sweep   : speed x altitude x bank x AoA x Nz command, 0 departures / stalls, and no load factor above
 *                        9.0 g held for more than 0.5 s
 *   b) step responses   : bank, flight-path and speed steps (rise / overshoot / settle)
 *   c) ceiling          : FPEC through its discrete bins vs the best raw-stick optimiser, >= 95 % on six metrics
 *   d) pathological     : exact reversal, pole, masked reference, NaN cue, GCAS mid-loop
 * usage: test_fpec [a|b|c|d|all] [frame] [samples]   exit code 0 = every requested gate passed.
 * Confirmation pass (constants frozen): GRID=1 moves every envelope-sweep axis to values between the development grid
 * points; OPTSEED=n reseeds the raw-stick / interface optimiser of gate c. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_fpec.h"

#define R2D 57.29578f
#define D2R 0.017453293f

static ViperWorld W;
static Airfield RW;
static int g_fail = 0;

static float eas_to_tas(float eas, float alt) { float rho; viper_atmosphere(alt, &rho, 0, 0, 0); return eas / sqrtf(rho / 1.225f); }
static float es_of(const JetState* j) { return -j->rb.pos.z + j->V * j->V / (2.0f * VIPER_G0); }

static void spawn(JetState* j, float alt, float V, float bank, float alpha_add) {
    viper_jet_spawn_air(j, 0.0f, 0.0f, alt, 0.0f, V);
    float a = j->alpha + alpha_add;
    Quat q = qfrom_euler(0.0f, a, 0.0f);
    /* roll about the velocity vector (world north) so the flight path stays level */
    Quat qr = qmake(cosf(bank * 0.5f), sinf(bank * 0.5f), 0.0f, 0.0f);
    Quat o;
    o.w = qr.w * q.w - qr.x * q.x - qr.y * q.y - qr.z * q.z;
    o.x = qr.w * q.x + qr.x * q.w + qr.y * q.z - qr.z * q.y;
    o.y = qr.w * q.y - qr.x * q.z + qr.y * q.w + qr.z * q.x;
    o.z = qr.w * q.z + qr.x * q.y - qr.y * q.x + qr.z * q.w;
    j->rb.q = qnormalize(o);
    j->alive = 1;
    viper_jet_refresh(j, &W);
    viper_flcs_prime(j);
}

static FpecCmd mk_cmd(int ref, int daz, int del, int g, int speed, int floor_) {
    FpecCmd c; memset(&c, 0, sizeof(c));
    c.tgt = VIPER_NONE_SLOT; c.ref = (uint8_t)ref; c.daz = (uint8_t)daz; c.del = (uint8_t)del;
    c.gfrac = (uint8_t)g; c.speed = (uint8_t)speed; c.floor = (uint8_t)floor_;
    return c;
}

/* one 100 Hz tick: guidance every 10th, tracker + physics every tick */
static void fpec_tick(JetState* j, FpecState* f, const FpecRef* ref, int frame, int k) {
    ViperCmd c;
    if (k % VIPER_SUBSTEPS == 0) viper_fpec_guidance(f, j, &W, &RW, ref, frame, 0.0f, VIPER_AI_DT);
    viper_fpec_track(f, j, &W, &RW, &c, VIPER_PHYS_DT);
    viper_jet_step(j, &c, &W, VIPER_PHYS_DT);
}

/* ------------------------------------------------------------------ a) envelope sweep */
#define NZ_LIMIT     9.0f     /* structural limit (g) */
#define NZ_SUSTAIN_S 0.5f     /* longest continuous time allowed above it */
static int gate_a(void) {
    printf("[gate a: envelope sweep]\n");
    static float spd[6] = { 120.0f, 150.0f, 190.0f, 230.0f, 280.0f, 330.0f };     /* EAS m/s */
    static float alt[4] = { 800.0f, 3000.0f, 7000.0f, 11000.0f };
    static float bank[6] = { 0.0f, 45.0f, 90.0f, 135.0f, 180.0f, -90.0f };
    static float dalpha[3] = { 0.0f, 7.0f, 14.0f };
    if (getenv("GRID") && atoi(getenv("GRID"))) {                       /* offset grid: between the development points */
        static const float s2[6] = { 135.0f, 170.0f, 210.0f, 255.0f, 305.0f, 345.0f }, a2[4] = { 1900.0f, 5000.0f, 9000.0f, 12000.0f };
        static const float b2[6] = { 22.0f, 68.0f, 112.0f, 158.0f, -45.0f, -135.0f }, d2[3] = { 3.5f, 10.5f, 12.5f };
        memcpy(spd, s2, sizeof(spd)); memcpy(alt, a2, sizeof(alt)); memcpy(bank, b2, sizeof(bank)); memcpy(dalpha, d2, sizeof(dalpha));
        printf("  offset grid\n");
    }
    static const int daz[8] = { 6, 11, 1, 6, 6, 12, 6, 9 };
    static const int del[8] = { 5, 5, 5, 10, 0, 7, 8, 1 };
    long cases = 0, departures = 0, stalls = 0, crashes = 0, nan = 0;
    static long by_s[6][2], by_h[4][2], by_b[6][2], by_a[3][2], by_g[5][2], by_m[8][2];
    float max_alpha = -90, min_alpha = 90, max_beta = 0, max_nz = -9, min_nz = 9, max_p = 0;
    int base = getenv("BASE") ? atoi(getenv("BASE")) : 0;
    /* load-factor record: cases that exceed the limit at all, cases that hold it too long, the longest hold, and the state at the peak */
    long over_cases = 0, held_cases = 0; float worst_hold = 0.0f, pk_cmd = 0, pk_nzc = 0, pk_alpha = 0, pk_t = 0, pk_eas = 0, peak_cmd_all = -9.0f;
    float peak_nz = -9.0f;
    for (int frame = 0; frame < 2; frame++)
    for (int si = 0; si < 6; si++) for (int hi = 0; hi < 4; hi++) for (int bi = 0; bi < 6; bi++) for (int ai = 0; ai < 3; ai++)
    for (int g = 0; g < VIPER_N_GFRAC; g++) for (int m = 0; m < 8; m++) {
        float V = eas_to_tas(spd[si], alt[hi]);
        if (V > 520.0f) continue;
        JetState j; FpecState f; spawn(&j, alt[hi], V, bank[bi] * D2R, dalpha[ai] * D2R);
        if (j.alpha > 24.0f * D2R || j.nz > F16_NZ_MAX || j.nz < F16_NZ_MIN) continue;   /* initial condition outside the flight envelope */
        viper_fpec_reset(&f, &j);
        cases++;
        int tr = 0;
        if (getenv("ONE")) { int a0, a1, a2, a3, a4, a5, a6; sscanf(getenv("ONE"), "%d,%d,%d,%d,%d,%d,%d", &a0, &a1, &a2, &a3, &a4, &a5, &a6);
            if (!((int)spd[si] == a0 && (int)alt[hi] == a1 && (int)bank[bi] == a2 && (int)dalpha[ai] == a3 && g == a4 && m == a5 && frame == a6)) continue; tr = 1; }
        int dep = 0, stall_t = 0, over_t = 0, over_max = 0, over_any = 0;
        FpecCmd cm = mk_cmd(REF_OWN_VEL, daz[m], del[m], g, 1 + (m % 5), 1);
        for (int k = 0; k < 800 && !j.crashed; k++) {
            if (k % 20 == 0) {                                     /* 5 Hz brain; the command pattern alternates mid-run */
                FpecCmd c2 = cm;
                if (k >= 400) { c2.daz = (uint8_t)daz[(m + 3) % 8]; c2.del = (uint8_t)del[(m + 3) % 8]; }
                viper_fpec_command(&f, &j, &c2, frame);
            }
            if (tr && k % 25 == 0) { printf("    t %4.2f V %5.1f agl %5.0f nz %5.2f cmd %5.2f gl %4.1f be %6.1f push %d ep %d fl %d gcas %d alpha %5.1f gam %5.1f roll %6.1f d %.2f %.2f %.2f", k * 0.01f, j.V, j.agl, j.nz, f.nz_ceiling, f.g_lim, f.bank_err * R2D, f.push, f.energy_protect, f.floor_active, f.gcas_active, j.alpha * R2D, asinf(vclampf(-j.rb.vel.z / j.V, -1, 1)) * R2D, j.roll * R2D, f.d_hat.x, f.d_hat.y, -f.d_hat.z); puts(""); }
            if (base == 0) fpec_tick(&j, &f, 0, frame, k);
            else {                                                  /* attribution control: raw stick from the same initial condition */
                ViperCmd rc; viper_cmd_neutral(&rc); rc.throttle = 1.0f; rc.ab = 1.0f;
                if (base == 2) { rc.pitch = 9.0f; rc.roll = (k / 200) % 2 ? -3.84f : 3.84f; }
                if (base == 3) { rc.pitch = 9.0f; }
                viper_jet_step(&j, &rc, &W, VIPER_PHYS_DT);
            }
            float a = j.alpha * R2D, b = fabsf(j.beta) * R2D;
            /* the load factor is judged from the first tick; the departure checks below skip the first 0.2 s */
            if (j.nz > NZ_LIMIT) { over_any = 1; if (++over_t > over_max) over_max = over_t; } else over_t = 0;
            if (base == 0 && f.nz_ceiling > peak_cmd_all) peak_cmd_all = f.nz_ceiling;
            if (j.nz > peak_nz) { peak_nz = j.nz; pk_cmd = base == 0 ? f.nz_ceiling : 9.0f; pk_nzc = j.flcs_nzc; pk_alpha = a; pk_t = k * VIPER_PHYS_DT; pk_eas = viper_eas(&j); }
            static char hist[80][220]; static int traced = 0, skip = 0;
            if (getenv("FIRSTDEP") && !traced && k % 10 == 0)
                sprintf(hist[(k / 10) % 80], "    t %4.2f V %5.1f EAS %5.1f alpha %6.1f beta %5.1f p %5.0f nz %5.2f nzcmd %5.2f gl %4.1f be %6.1f push %d ep %d fl %d gam %5.1f roll %6.1f stick %.2f %.2f", k * 0.01f, j.V, viper_eas(&j), a, j.beta * R2D, j.rb.omega.x * R2D, j.nz, f.nz_ceiling, f.g_lim, f.bank_err * R2D, f.push, f.energy_protect, f.floor_active, asinf(vclampf(-j.rb.vel.z / j.V, -1, 1)) * R2D, j.roll * R2D, j.flcs_nzc, j.flcs_pc * R2D);
            if (k > 20 && getenv("FIRSTDEP") && !traced && (a > 30.0f || a < -16.0f || b > 25.0f || fabsf(j.rb.omega.x) > 5.5f)) {
                if (si == (getenv("SI") ? atoi(getenv("SI")) : si) && skip++ >= atoi(getenv("FIRSTDEP"))) {
                    traced = 1; printf("  [a %.1f b %.1f p %.0f nz %.1f] departure: spd %.0f alt %.0f bank %.0f dalpha %.0f g %d cmd %d frame %d at t=%.2f\n", spd[si], alt[hi], bank[bi], dalpha[ai], g, m, frame, k * 0.01f);
                    for (int q = (k / 10 > 40 ? k / 10 - 40 : 0); q <= k / 10; q++) puts(hist[q % 80]);
                } else k = 800;
            }
            if (k > 20 && k < 800) {
                if (a > max_alpha) max_alpha = a; if (a < min_alpha) min_alpha = a;
                if (b > max_beta) max_beta = b; if (j.nz > max_nz) max_nz = j.nz; if (j.nz < min_nz) min_nz = j.nz;
                if (fabsf(j.rb.omega.x) > max_p) max_p = fabsf(j.rb.omega.x);
                if (a > 30.0f || a < -16.0f || b > 25.0f || fabsf(j.rb.omega.x) > 5.5f) dep = 1;
                if (a > 26.5f || j.V < 55.0f) stall_t++; else stall_t = 0;
                if (stall_t > 50) { stalls++; break; }
            }
        }
        departures += dep;
        over_cases += over_any;
        float hold = over_max * VIPER_PHYS_DT;
        if (hold > worst_hold) worst_hold = hold;
        if (hold > NZ_SUSTAIN_S) held_cases++;
        if (getenv("DIAG")) {
            int bad = dep || stall_t > 50 || j.crashed;
            by_s[si][0]++; by_s[si][1] += bad; by_h[hi][0]++; by_h[hi][1] += bad; by_b[bi][0]++; by_b[bi][1] += bad;
            by_a[ai][0]++; by_a[ai][1] += bad; by_g[g][0]++; by_g[g][1] += bad; by_m[m][0]++; by_m[m][1] += bad;
        }
        if (j.crashed) { if (j.crash_reason == CRASH_NAN) nan++; else crashes++; }
        if (getenv("LIST") && (dep || stall_t > 50 || j.crashed)) {
            static int listed[3];
            int kind = j.crashed ? 0 : (stall_t > 50 ? 1 : 2);
            if (listed[kind]++ % 20 == 0) { printf("  %s spd %.0f alt %.0f bank %.0f dalpha %.0f g %d cmd %d frame %d", kind == 0 ? "CRASH" : (kind == 1 ? "STALL" : "DEP  "), spd[si], alt[hi], bank[bi], dalpha[ai], g, m, frame); puts(""); }
        }
    }
    if (getenv("DIAG")) {
#define DUMP(nm, arr, n) printf("  by %-6s", nm); for (int i = 0; i < n; i++) printf(" %ld/%ld", arr[i][1], arr[i][0]); puts("")
        DUMP("speed", by_s, 6); DUMP("alt", by_h, 4); DUMP("bank", by_b, 6); DUMP("alpha", by_a, 3); DUMP("gfrac", by_g, 5); DUMP("cmd", by_m, 8);
    }
    printf("  cases=%ld departures=%ld stalls=%ld NaN=%ld terrain_impacts=%ld\n", cases, departures, stalls, nan, crashes);
    printf("  envelope seen: alpha [%.1f, %.1f] deg, |beta| <= %.1f deg, nz [%.2f, %.2f], |p| <= %.0f deg/s\n",
           min_alpha, max_alpha, max_beta, min_nz, max_nz, max_p * R2D);
    printf("  load factor: peak %.2f g (at t=%.2f s, EAS %.0f, AoA %.1f; FPEC command %.2f g, FLCS slewed command %.2f g; largest FPEC command anywhere %.2f g)\n",
           peak_nz, pk_t, pk_eas, pk_alpha, pk_cmd, pk_nzc, peak_cmd_all);
    printf("  above %.1f g: %ld cases at all, %ld cases for more than %.1f s, longest continuous %.2f s\n", NZ_LIMIT, over_cases, held_cases, NZ_SUSTAIN_S, worst_hold);
    int ok = departures == 0 && stalls == 0 && nan == 0 && crashes == 0 && held_cases == 0;
    printf("  gate a: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* ------------------------------------------------------------------ b) step responses */
static void step_stats(const float* y, int n, float dt, float y0, float y1, float band, float* rise, float* over, float* settle) {
    float span = y1 - y0, t10 = -1, t90 = -1, mx = 0; int last_out = -1;
    for (int k = 0; k < n; k++) {
        float u = (y[k] - y0) / span;
        if (t10 < 0 && u >= 0.1f) t10 = k * dt;
        if (t90 < 0 && u >= 0.9f) t90 = k * dt;
        if (u - 1.0f > mx) mx = u - 1.0f;
        if (fabsf(y[k] - y1) > band) last_out = k;
    }
    *rise = (t10 >= 0 && t90 >= 0) ? t90 - t10 : -1.0f;
    *over = mx * 100.0f; *settle = last_out >= n - 1 ? -1.0f : (last_out + 1) * dt;
}

static int gate_b(void) {
    printf("[gate b: step responses]  thresholds: bank rise<=1.0s over<=10%% settle<=2.0s | path rise<=2.5s over<=15%% settle<=5s | speed rise<=30s over<=5%% settle<=45s\n");
    static float y[6000]; int ok = 1;
    static const float alts[3] = { 1500.0f, 5000.0f, 9000.0f };
    static const float eas[2] = { 180.0f, 250.0f };
    for (int hi = 0; hi < 3; hi++) for (int si = 0; si < 2; si++) {
        float V = eas_to_tas(eas[si], alts[hi]), r, o, s;
        JetState j; FpecState f; FpecRef ref; memset(&ref, 0, sizeof(ref));
        /* bank step: horizontal turn command that needs about 70 deg of bank */
        spawn(&j, alts[hi], V, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
        FpecCmd c = mk_cmd(REF_TARGET_LOS, VIPER_DAZ_ZERO, VIPER_DEL_ZERO, 2, SPD_540, 0);
        viper_fpec_command(&f, &j, &c, FRAME_HORIZON_BLEND);
        for (int k = 0; k < 300; k++) {
            float hdg = atan2f(j.rb.vel.y, j.rb.vel.x);
            ref.valid = 1; ref.r = v3(cosf(hdg + 1.5f), sinf(hdg + 1.5f), 0.0f);     /* reference stays 86 deg ahead: saturated level turn */
            fpec_tick(&j, &f, &ref, FRAME_HORIZON_BLEND, k);
            y[k] = j.roll * R2D;
        }
        float final_bank = 0; for (int k = 200; k < 300; k++) final_bank += y[k] / 100.0f;
        step_stats(y, 300, 0.01f, 0.0f, final_bank, 5.0f, &r, &o, &s);
        int p1 = r >= 0 && r <= 1.0f && o <= 10.0f && s >= 0 && s <= 2.0f;
        printf("  bank  h=%5.0f EAS=%3.0f : step %.1f deg  rise %.2fs over %.1f%% settle %.2fs  %s\n", alts[hi], eas[si], final_bank, r, o, s, p1 ? "ok" : "FAIL");
        /* flight-path step +10 deg */
        spawn(&j, alts[hi], V, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
        c = mk_cmd(REF_TARGET_LOS, VIPER_DAZ_ZERO, VIPER_DEL_ZERO, 2, SPD_540, 0);
        viper_fpec_command(&f, &j, &c, FRAME_HORIZON_BLEND);
        ref.valid = 1; ref.r = v3(cosf(10.0f * D2R), 0.0f, -sinf(10.0f * D2R));
        for (int k = 0; k < 800; k++) { fpec_tick(&j, &f, &ref, FRAME_HORIZON_BLEND, k); y[k] = atan2f(-j.rb.vel.z, sqrtf(j.rb.vel.x * j.rb.vel.x + j.rb.vel.y * j.rb.vel.y)) * R2D; }
        step_stats(y, 800, 0.01f, 0.0f, 10.0f, 1.0f, &r, &o, &s);
        int p2 = r >= 0 && r <= 2.5f && o <= 15.0f && s >= 0 && s <= 5.0f;
        printf("  path  h=%5.0f EAS=%3.0f : step 10.0 deg  rise %.2fs over %.1f%% settle %.2fs  %s\n", alts[hi], eas[si], r, o, s, p2 ? "ok" : "FAIL");
        /* speed step: 340 -> 440 KEAS (level) */
        float v0 = eas_to_tas(340.0f * FPEC_KT, alts[hi]);
        spawn(&j, alts[hi], v0, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
        c = mk_cmd(REF_TARGET_LOS, VIPER_DAZ_ZERO, VIPER_DEL_ZERO, 2, SPD_440, 0);
        viper_fpec_command(&f, &j, &c, FRAME_HORIZON_BLEND);
        for (int k = 0; k < 6000; k++) {
            float gam = vclampf((alts[hi] + j.rb.pos.z) * 0.0006f + j.rb.vel.z * 0.001f, -0.1f, 0.1f);
            ref.valid = 1; ref.r = v3(cosf(gam), 0.0f, -sinf(gam));
            fpec_tick(&j, &f, &ref, FRAME_HORIZON_BLEND, k);
            y[k] = viper_eas(&j) / FPEC_KT;
        }
        step_stats(y, 6000, 0.01f, 340.0f, 440.0f, 10.0f, &r, &o, &s);
        int p3 = r >= 0 && r <= 30.0f && o <= 5.0f && s >= 0 && s <= 45.0f;
        printf("  speed h=%5.0f 340->440 KEAS: rise %.1fs over %.1f%% settle %.1fs (final %.0f KEAS)  %s\n", alts[hi], r, o, s, y[5999], p3 ? "ok" : "FAIL");
        ok &= p1 && p2 && p3;
    }
    printf("  gate b: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* ------------------------------------------------------------------ c) ceiling */
enum { MT_SUS360 = 0, MT_ITR, MT_REV180, MT_SPLITS, MT_PULL60, MT_ENERGY, MT_N };
static const char* MT_NAME[MT_N] = { "sustained 360 time (s)", "instantaneous turn rate (deg/s)", "180 reversal time (s)", "Split-S altitude loss (m)", "60 deg pull-up time (s)", "energy retained, 180 turn" };

static uint32_t rs = 12345u;
static float rndf(float lo, float hi) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return lo + (hi - lo) * ((rs >> 8) * (1.0f / 16777216.0f)); }

#define NP 8
typedef struct { float p[NP]; } Params;

static int g_only = -1, g_itr_trace = 0;
/* score: larger is better for every metric (times and altitude losses negated) */
static float evaluate(int metric, int use_fpec, const Params* P, float alt, float V0, int frame) {
    JetState j; FpecState f; spawn(&j, alt, V0, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
    float turned = 0.0f, last_h = 0.0f, es0 = es_of(&j);
    Vec3 v0 = v3(1.0f, 0.0f, 0.0f), vprev = v0;
    float rate_hist[800]; int nh = 0;
    int phase = 0, inverted = 0; float h_max = alt;
    int tmax = metric == MT_SUS360 ? 6000 : (metric == MT_ITR ? 400 : 3000);
    FpecRef ref; memset(&ref, 0, sizeof(ref));
    for (int k = 0; k < tmax; k++) {
        float vl = v3len(j.rb.vel) + 1e-3f; Vec3 vh = v3scale(j.rb.vel, 1.0f / vl);
        float hdg = atan2f(vh.y, vh.x), dh = hdg - last_h;
        while (dh > 3.14159265f) dh -= 6.2831853f; while (dh < -3.14159265f) dh += 6.2831853f;
        last_h = hdg; turned += dh;
        float gam = asinf(vclampf(-vh.z, -1.0f, 1.0f));
        float from0 = acosf(vclampf(v3dot(vh, v0), -1.0f, 1.0f));
        if (!use_fpec) {
            /* raw stick: two-phase bank / G schedule with closed-loop bank capture and optional altitude hold */
            ViperCmd c; viper_cmd_neutral(&c); c.throttle = 1.0f; c.ab = 1.0f; c.gear = 0;
            float sw = P->p[3];
            if (metric == MT_SUS360 || metric == MT_ENERGY) {
                float bank = P->p[0] * D2R, g = P->p[1];
                c.roll = vclampf(4.0f * (bank - j.roll), -3.84f, 3.84f);
                c.pitch = vclampf(g + P->p[2] * 0.01f * (alt + j.rb.pos.z) + P->p[4] * 0.05f * j.rb.vel.z, -1.0f, 9.0f);
                if (fabsf(bank - j.roll) > P->p[5]) c.pitch = fminf(c.pitch, P->p[6]);
                if (metric == MT_ENERGY) c.ab = P->p[7] > 0.0f ? 1.0f : 0.0f;
            } else if (metric == MT_ITR) {
                float bank = P->p[0] * D2R;
                float be = bank - j.roll; while (be > 3.14159265f) be -= 6.2831853f; while (be < -3.14159265f) be += 6.2831853f;
                c.roll = vclampf(P->p[2] * be, -3.84f, 3.84f);
                c.pitch = fabsf(be) > P->p[5] ? P->p[6] : P->p[1];
                c.ab = P->p[7] > 0.0f ? 1.0f : 0.0f; c.speedbrake = P->p[4] > 0.5f;
            } else if (metric == MT_PULL60) {
                c.pitch = (k * 0.01f < sw * 0.02f) ? P->p[6] : P->p[1]; c.roll = vclampf(-3.0f * j.roll, -3.84f, 3.84f);
                if (gam > (60.0f - P->p[2] * 3.0f) * D2R) c.pitch = P->p[1];
            } else if (metric == MT_REV180) {
                float bank = (from0 < sw * D2R ? P->p[0] : P->p[2]) * D2R;
                float be = bank - j.roll; while (be > 3.14159265f) be -= 6.2831853f; while (be < -3.14159265f) be += 6.2831853f;
                if (fabsf(j.pitch) > 80.0f * D2R) be = 0.0f;
                c.roll = vclampf(4.0f * be, -3.84f, 3.84f);
                c.pitch = fabsf(be) > P->p[5] ? P->p[6] : (from0 < sw * D2R ? P->p[1] : P->p[4]);
                c.speedbrake = P->p[7] > 0.5f; if (c.speedbrake) c.ab = 0.0f;
            } else { /* Split-S: roll inverted, pull to the reciprocal heading, level */
                float be = P->p[0] * D2R - j.roll; while (be > 3.14159265f) be -= 6.2831853f; while (be < -3.14159265f) be += 6.2831853f;
                if (phase == 0 && fabsf(be) < P->p[5]) phase = 1;
                c.roll = phase == 0 ? vclampf(4.0f * be, -3.84f, 3.84f) : 0.0f;
                c.pitch = phase == 0 ? P->p[6] : P->p[1];
                c.throttle = P->p[2] > 0.0f ? 1.0f : 0.0f; c.ab = P->p[2] > 0.5f; c.speedbrake = P->p[4] > 0.0f;
            }
            viper_jet_step(&j, &c, &W, VIPER_PHYS_DT);
        } else {
            if (k % 20 == 0) {
                FpecCmd c = mk_cmd(REF_OWN_VEL, VIPER_DAZ_ZERO, VIPER_DEL_ZERO, 4, SPD_MAXAB, 0);
                int ph = from0 < P->p[3] * D2R ? 0 : 1;
                if (metric == MT_SUS360 || metric == MT_ENERGY) {
                    /* tracking reference: a point of the horizon ahead of the velocity, held at altitude */
                    c.ref = REF_TARGET_LOS; c.daz = (uint8_t)(int)P->p[0]; c.del = VIPER_DEL_ZERO;
                    c.gfrac = (uint8_t)(int)((fabsf(turned) < P->p[3] * 3.14159265f) ? P->p[1] : P->p[5]);   /* two-phase G through the interface */
                    c.speed = (uint8_t)((metric == MT_ENERGY && P->p[7] < 0.0f) ? SPD_540 : SPD_MAXAB);
                } else if (metric == MT_ITR) {
                    c.daz = (uint8_t)(int)P->p[0]; c.del = (uint8_t)(int)P->p[2]; c.gfrac = (uint8_t)(int)P->p[1];
                    c.speed = (uint8_t)(P->p[7] > 0.0f ? SPD_MAXAB : SPD_340);
                } else if (metric == MT_PULL60) {
                    c.del = (uint8_t)(int)P->p[0]; c.gfrac = (uint8_t)(int)P->p[1];
                } else if (metric == MT_REV180) {
                    c.daz = (uint8_t)(int)(ph == 0 ? P->p[0] : P->p[2]); c.del = (uint8_t)(int)(ph == 0 ? P->p[4] : P->p[5]);
                    c.gfrac = (uint8_t)(int)P->p[1]; c.speed = (uint8_t)(P->p[7] > 0.5f ? SPD_340 : SPD_MAXAB);
                    if (P->p[6] > 0.5f) c.ref = REF_TARGET_LOS;
                } else {
                    int ph2 = from0 >= P->p[3] * D2R;
                    c.daz = (uint8_t)(int)(ph2 ? P->p[4] : P->p[0]); c.del = (uint8_t)(int)(ph2 ? P->p[5] : P->p[2]); c.gfrac = (uint8_t)(int)P->p[1];
                    c.speed = (uint8_t)(int)P->p[7];
                    if (ph2 && P->p[6] > 0.5f) c.ref = REF_TARGET_LOS;
                }
                viper_fpec_command(&f, &j, &c, frame);
            }
            if (metric == MT_SUS360 || metric == MT_ENERGY) {
                float g = vclampf((alt + j.rb.pos.z) * 0.0012f * (1.0f + P->p[2]) + j.rb.vel.z * 0.004f * (1.0f + P->p[4]), -0.25f, 0.25f);
                float h2 = hdg + (P->p[5] > 0.0f ? 0.0f : 0.0f);
                ref.valid = 1; ref.r = v3(cosf(h2) * cosf(g), sinf(h2) * cosf(g), -sinf(g));
                ref.rdot = v3(0.0f, 0.0f, 0.0f);
            } else if (f.cmd.ref == REF_TARGET_LOS) {
                float g = (metric == MT_REV180) ? P->p[5] * 0.0f : 0.0f;
                ref.valid = 1; ref.r = v3(-cosf(g), 0.0001f, -sinf(g));     /* the reciprocal heading */
            }
            fpec_tick(&j, &f, &ref, frame, k);
        }
        if (j.crashed) return -1e9f;
        /* a manoeuvre that departs the aircraft or overstresses it is not a ceiling: both sides are held to the envelope
         * gate limits and to the structural load factor (9 g, 0.5 g measurement margin) with the 26.5 deg stall boundary */
        if (j.alpha > 26.5f * D2R || j.alpha < -16.0f * D2R || fabsf(j.beta) > 25.0f * D2R || fabsf(j.rb.omega.x) > 5.5f || j.nz > 9.5f) return -1e9f;
        if (metric == MT_ITR && g_itr_trace && k % 20 == 0) { printf("      t %.2f V %5.1f alpha %5.1f beta %5.1f nz %5.2f p %5.0f bank %6.1f gam %6.1f", k * 0.01f, j.V, j.alpha * R2D, j.beta * R2D, j.nz, j.rb.omega.x * R2D, j.roll * R2D, asinf(-j.rb.vel.z / j.V) * R2D); puts(""); }
        if (metric == MT_ITR) {
            Vec3 vn = v3scale(j.rb.vel, 1.0f / (v3len(j.rb.vel) + 1e-3f));
            if (nh < 800) rate_hist[nh++] = acosf(vclampf(v3dot(vn, vprev), -1.0f, 1.0f));
            vprev = vn;
        }
        float t = (k + 1) * 0.01f;
        if (-j.rb.pos.z > h_max) h_max = -j.rb.pos.z;
        if (qrot(j.rb.q, v3(0.0f, 0.0f, -1.0f)).z > 0.8f) inverted = 1;
        if (metric == MT_SUS360 && fabsf(turned) >= 6.2831853f) return fabsf(-j.rb.pos.z - alt) < 150.0f && j.V > 0.0f ? -t : -1000.0f - fabsf(-j.rb.pos.z - alt);
        if (metric == MT_PULL60 && gam >= 60.0f * D2R) return -t;
        float hdg_off = fabsf(atan2f(j.rb.vel.y, j.rb.vel.x));
        if (metric == MT_REV180 && hdg_off > 175.0f * D2R && fabsf(gam) < 30.0f * D2R) return -t;
        /* a Split-S goes DOWN: any solution that climbs more than 150 m (an Immelmann) is rejected */
        if (metric == MT_SPLITS && hdg_off > 170.0f * D2R && gam > -5.0f * D2R && gam < 30.0f * D2R && k > 100) return (inverted && h_max < alt + 150.0f && -j.rb.pos.z < alt - 200.0f) ? -(alt + j.rb.pos.z) : -1e8f;
        /* energy retention is only comparable for turns of bounded duration flown level: 180 deg within 14 s, +-300 m */
        if (metric == MT_ENERGY && fabsf(turned) >= 3.14159265f) return (t <= 14.0f && fabsf(-j.rb.pos.z - alt) < 300.0f && h_max < alt + 300.0f) ? es_of(&j) / es0 : -1.0f;
    }
    if (metric == MT_ITR) {
        float best = 0.0f;
        for (int i = 0; i + 100 <= nh; i++) { float s = 0; for (int k = 0; k < 100; k++) s += rate_hist[i + k]; if (s > best) best = s; }
        return best * R2D;
    }
    return -1e8f;
}

static void sample_params(int metric, int use_fpec, Params* P) {
    for (int i = 0; i < NP; i++) P->p[i] = rndf(0.0f, 1.0f);
    if (!use_fpec) {
        if (metric == MT_SUS360 || metric == MT_ENERGY) { P->p[0] = rndf(45.0f, 87.0f); P->p[1] = rndf(2.0f, 9.0f); P->p[2] = rndf(0.0f, 2.0f); P->p[4] = rndf(0.0f, 2.0f); P->p[5] = rndf(0.1f, 1.5f); P->p[6] = rndf(0.5f, 3.0f); P->p[7] = rndf(-1.0f, 1.0f); }
        else if (metric == MT_ITR) { P->p[0] = rndf(60.0f, 180.0f); P->p[1] = rndf(5.0f, 9.0f); P->p[2] = rndf(2.0f, 8.0f); P->p[4] = rndf(0.0f, 1.0f); P->p[5] = rndf(0.1f, 3.0f); P->p[6] = rndf(0.5f, 9.0f); P->p[7] = rndf(-1.0f, 1.0f); }
        else if (metric == MT_PULL60) { P->p[1] = rndf(4.0f, 9.0f); P->p[2] = rndf(-1.0f, 1.0f); P->p[3] = rndf(0.0f, 50.0f); P->p[6] = rndf(1.0f, 9.0f); }
        else if (metric == MT_REV180) { P->p[0] = rndf(-180.0f, 180.0f); P->p[1] = rndf(3.0f, 9.0f); P->p[2] = rndf(-180.0f, 180.0f); P->p[3] = rndf(20.0f, 185.0f); P->p[4] = rndf(2.0f, 9.0f); P->p[5] = rndf(0.1f, 3.0f); P->p[6] = rndf(0.5f, 9.0f); P->p[7] = rndf(0.0f, 1.0f); }
        else { P->p[0] = rndf(160.0f, 180.0f); P->p[1] = rndf(3.0f, 9.0f); P->p[2] = rndf(-1.0f, 1.0f); P->p[4] = rndf(-1.0f, 1.0f); P->p[5] = rndf(0.1f, 1.2f); P->p[6] = rndf(0.0f, 2.0f); }
    } else {
        if (metric == MT_SUS360 || metric == MT_ENERGY) { P->p[0] = (float)(int)rndf(7.0f, 12.99f); P->p[1] = (float)(int)rndf(0.0f, 4.99f); P->p[2] = rndf(-0.7f, 2.0f); P->p[3] = rndf(0.0f, 1.0f); P->p[4] = rndf(-0.7f, 2.0f); P->p[5] = (float)(int)rndf(0.0f, 4.99f); P->p[7] = rndf(-1.0f, 1.0f); }
        else if (metric == MT_ITR) { P->p[0] = (float)(int)rndf(0.0f, 12.99f); P->p[1] = (float)(int)rndf(2.0f, 4.99f); P->p[2] = (float)(int)rndf(0.0f, 10.99f); P->p[7] = rndf(-1.0f, 1.0f); }
        else if (metric == MT_PULL60) { P->p[0] = (float)(int)rndf(5.0f, 10.99f); P->p[1] = (float)(int)rndf(1.0f, 4.99f); }
        else if (metric == MT_REV180) { P->p[0] = (float)(int)rndf(0.0f, 12.99f); P->p[2] = (float)(int)rndf(0.0f, 12.99f); P->p[1] = (float)(int)rndf(1.0f, 4.99f); P->p[3] = rndf(20.0f, 185.0f); P->p[4] = (float)(int)rndf(0.0f, 10.99f); P->p[5] = (float)(int)rndf(0.0f, 10.99f); P->p[6] = rndf(0.0f, 1.0f); P->p[7] = rndf(0.0f, 1.0f); }
        else { P->p[0] = (float)(int)rndf(0.0f, 12.99f); P->p[1] = (float)(int)rndf(1.0f, 4.99f); P->p[2] = (float)(int)rndf(0.0f, 10.99f); P->p[3] = rndf(20.0f, 175.0f); P->p[4] = (float)(int)rndf(0.0f, 12.99f); P->p[5] = (float)(int)rndf(0.0f, 10.99f); P->p[6] = rndf(0.0f, 1.0f); P->p[7] = (float)(int)rndf(1.0f, 5.99f); }
    }
}

static float optimise(int metric, int use_fpec, float alt, float V0, int frame, int samples, Params* best_p) {
    float best = -1e30f; Params bp; memset(&bp, 0, sizeof(bp));
    for (int s = 0; s < samples; s++) {
        Params P;
        if (s < samples * 2 / 3 || best < -1e7f) sample_params(metric, use_fpec, &P);
        else {                                                      /* local refinement: resample one or two coordinates */
            P = bp; Params Q; sample_params(metric, use_fpec, &Q);
            int i = (int)rndf(0.0f, NP - 0.01f); P.p[i] = use_fpec ? Q.p[i] : bp.p[i] + (Q.p[i] - bp.p[i]) * rndf(0.05f, 0.4f);
            if (rndf(0, 1) > 0.5f) { i = (int)rndf(0.0f, NP - 0.01f); P.p[i] = use_fpec ? Q.p[i] : bp.p[i] + (Q.p[i] - bp.p[i]) * rndf(0.05f, 0.4f); }
        }
        float v = evaluate(metric, use_fpec, &P, alt, V0, frame);
        if (v > best) { best = v; bp = P; }
    }
    if (best_p) *best_p = bp;
    return best;
}

static int gate_c(int frame, int samples) {
    uint32_t seed_raw = 12345u, seed_if = 99991u;                    /* development seeds of the two searches */
    if (getenv("OPTSEED")) { uint32_t o = (uint32_t)strtoul(getenv("OPTSEED"), 0, 10); seed_raw = o * 2654435761u + 1u; seed_if = o * 40503u + 7u; printf("  optimiser seed %u\n", o); }
    printf("[gate c: ceiling, FPEC (frame %s) vs raw-stick optimiser, 4 x %d samples each]\n", frame ? "HORIZON_BLEND" : "LIFT", samples);
    static const float alts[2] = { 3000.0f, 6000.0f };
    static const float eas[2] = { 180.0f, 235.0f };
    int ok = 1;
    if (getenv("ONLY")) g_only = atoi(getenv("ONLY"));
    for (int m = 0; m < MT_N; m++) {
        if (g_only >= 0 && m != g_only) continue;
        float worst = 1e9f;
        for (int c = 0; c < 2; c++) {
            float V = eas_to_tas(eas[c], alts[c]);
            /* both sides get the same search budget: four independent restarts of `samples` random-plus-refinement trials each
             * (an under-searched raw reference would flatter the FPEC, an under-searched command space would penalise it) */
            float raw = -1e30f, fp = -1e30f;
            for (int rr = 0; rr < 4; rr++) {
                rs = (seed_raw + 7919u * (unsigned)(rr + 1) + (unsigned)(31 * m + c));
                Params bp_; float v = optimise(m, 0, alts[c], V, frame, samples, &bp_);
                if (v > raw) { raw = v; if (getenv("ITRT") && m == MT_ITR && c == 0 && v > 34.0f) { g_itr_trace = 1; evaluate(m, 0, &bp_, alts[c], V, frame); g_itr_trace = 0; } }
                rs = (seed_if + 104729u * (unsigned)(rr + 1) + (unsigned)(31 * m + c));
                v = optimise(m, 1, alts[c], V, frame, samples, 0); if (v > fp) fp = v;
            }
            float ratio, rv, fv;
            if (getenv("PARAMS")) { Params a_, b_; float r2 = optimise(m, 0, alts[c], V, frame, samples, &a_), f2 = optimise(m, 1, alts[c], V, frame, samples, &b_); printf("    raw %.3f p:", r2); for (int i = 0; i < NP; i++) printf(" %.2f", a_.p[i]); printf(" | fpec %.3f p:", f2); for (int i = 0; i < NP; i++) printf(" %.2f", b_.p[i]); puts(""); }
            if (m == MT_ITR || m == MT_ENERGY) { rv = raw; fv = fp; ratio = fv / rv; }
            else { rv = -raw; fv = -fp; ratio = (fv > 0.0f && fv < 1e6f) ? rv / fv : 0.0f; }
            printf("  %-34s h=%4.0f EAS=%3.0f : raw %9.3f  fpec %9.3f  ratio %.3f\n", MT_NAME[m], alts[c], eas[c], rv, fv, ratio);
            if (ratio < worst) worst = ratio;
        }
        int p = worst >= 0.95f;
        if (!p) ok = 0;
        printf("  -> %-30s worst ratio %.3f  %s\n", MT_NAME[m], worst, p ? "PASS" : "FAIL");
        fflush(stdout);
    }
    printf("  gate c: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* ------------------------------------------------------------------ d) pathological commands */
static int gate_d(void) {
    printf("[gate d: pathological commands]\n");
    int ok = 1;
    for (int frame = 0; frame < 2; frame++) {
        JetState j; FpecState f; FpecRef ref; memset(&ref, 0, sizeof(ref));
        /* 1. exact 180 deg reversal */
        spawn(&j, 6000.0f, 260.0f, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
        FpecCmd c = mk_cmd(REF_TARGET_LOS, VIPER_DAZ_ZERO, VIPER_DEL_ZERO, 3, SPD_MAXAB, 1);
        viper_fpec_command(&f, &j, &c, frame);
        float t_done = -1; float maxdl = 0; Vec3 lp = v3(0, 0, 0);
        for (int k = 0; k < 4000 && !j.crashed; k++) {
            ref.valid = 1; ref.r = v3(-1.0f, 0.0f, 0.0f);
            fpec_tick(&j, &f, &ref, frame, k);
            if (getenv("TRACE") && k % 100 == 0) printf("    t %4.1f V %5.1f alt %6.0f nz %5.2f nzc %5.2f gav %4.1f glim %4.1f theta %5.1f be %6.1f push %d ep %d fl %d alpha %4.1f gam %5.1f vx %5.2f\n", k * 0.01f, j.V, -j.rb.pos.z, j.nz, f.nz_ceiling, viper_g_avail(&j, &W), f.g_lim, f.theta * R2D, f.bank_err * R2D, f.push, f.energy_protect, f.floor_active, j.alpha * R2D, asinf(-j.rb.vel.z / j.V) * R2D, j.rb.vel.x / j.V);
            if (k > 10) { float dl = acosf(vclampf(v3dot(lp, f.l_prev), -1.0f, 1.0f)) * R2D; if (dl > maxdl) maxdl = dl; }
            lp = f.l_prev;
            if (j.rb.vel.x < -0.98f * j.V) { t_done = k * 0.01f; break; }
        }
        int p1 = t_done > 0 && !j.crashed;
        printf("  [%d] exact reversal: completed in %.2f s, max lift-command step %.1f deg/tick  %s\n", frame, t_done, maxdl, p1 ? "ok" : "FAIL");
        /* 2. vertical / through the pole: pull straight up and over the top */
        spawn(&j, 5000.0f, 320.0f, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
        maxdl = 0; float maxgam = -90, jumps = 0; int nanflag = 0; float inverted_t = -1;
        for (int k = 0; k < 3000 && !j.crashed; k++) {
            if (k % 20 == 0) { c = mk_cmd(REF_OWN_VEL, VIPER_DAZ_ZERO, 9, 2, SPD_MAXAB, 0); viper_fpec_command(&f, &j, &c, FRAME_LIFT); }
            fpec_tick(&j, &f, 0, FRAME_LIFT, k);
            float gam = asinf(vclampf(-j.rb.vel.z / j.V, -1.0f, 1.0f)) * R2D; if (gam > maxgam) maxgam = gam;
            if (k > 10) { float dl = acosf(vclampf(v3dot(lp, f.l_prev), -1.0f, 1.0f)) * R2D; if (dl > 20.0f) jumps++; }
            lp = f.l_prev;
            if (!isfinite(f.d_hat.x)) nanflag = 1;
            if (inverted_t < 0 && j.rb.vel.x < -0.9f * j.V) inverted_t = k * 0.01f;
        }
        int p2 = !j.crashed && !nanflag && maxgam > 80.0f && jumps == 0 && inverted_t > 0;
        printf("  [%d] through the pole: max path angle %.1f deg, over the top at %.1f s, lift-command jumps %.0f  %s\n", frame, maxgam, inverted_t, jumps, p2 ? "ok" : "FAIL");
        /* continuity of the deflection frame across the pole */
        float worst = 0; Vec3 prev = v3(0, 0, 0);
        for (int k = 0; k <= 2000; k++) {
            float th = k * 3.14159265f / 2000.0f;
            Vec3 r = v3(cosf(th), 0.0f, -sinf(th)), lift = v3(-sinf(th), 0.0f, -cosf(th));
            Vec3 d = viper_deflect(r, lift, 0.7f, 0.35f, frame, 0);
            if (k) { float a = acosf(vclampf(v3dot(d, prev), -1.0f, 1.0f)) * R2D; if (a > worst) worst = a; }
            prev = d;
        }
        int p2b = worst < 3.0f;
        printf("  [%d] frame continuity over the pole: worst step %.3f deg per 0.09 deg of path  %s\n", frame, worst, p2b ? "ok" : "FAIL");
        /* 3. masked / undefined reference falls back to OWN_VEL */
        spawn(&j, 5000.0f, 250.0f, 0.0f, 0.0f); viper_fpec_reset(&f, &j);
        c = mk_cmd(REF_LEAD, 9, VIPER_DEL_ZERO, 2, SPD_440, 1); viper_fpec_command(&f, &j, &c, frame);
        ref.valid = 0; fpec_tick(&j, &f, &ref, frame, 0);
        float dd = v3dot(f.d_hat, f.d_own);
        int p3 = f.fallback == 1 && dd > 0.999f;
        printf("  [%d] masked reference: fallback_flag=%d, d_hat . d_own = %.4f  %s\n", frame, f.fallback, dd, p3 ? "ok" : "FAIL");
        /* 4. NaN cue */
        Vec3 held = f.d_hat; ref.valid = 1; ref.r = v3(0.0f / 1.0f, 0.0f, 0.0f); ref.r.x = nanf("");
        viper_fpec_guidance(&f, &j, &W, &RW, &ref, frame, 0.0f, VIPER_AI_DT);
        int p4 = f.cue_invalid == 1 && v3dot(held, f.d_hat) > 0.99f && isfinite(f.a_turn.x) && isfinite(f.a_turn.y) && isfinite(f.a_turn.z);
        for (int k = 0; k < 300; k++) fpec_tick(&j, &f, &ref, frame, k);
        p4 = p4 && !j.crashed && isfinite(j.rb.pos.x);
        printf("  [%d] NaN cue: cue_invalid=%d, command held, state finite  %s\n", frame, f.cue_invalid, p4 ? "ok" : "FAIL");
        /* 5. GCAS fires mid-loop: low loop entry with a command straight down */
        spawn(&j, 900.0f, 250.0f, 0.0f, 0.0f);
        j.rb.vel = v3(250.0f * cosf(35.0f * D2R), 0.0f, 250.0f * sinf(35.0f * D2R)); j.rb.q = qfrom_euler(0.0f, -32.0f * D2R, 0.0f); viper_jet_refresh(&j, &W); viper_flcs_prime(&j);
        viper_fpec_reset(&f, &j);
        int fired = 0, resumed = 0; float min_agl = 1e9f; Vec3 n_before = v3(0, 0, 0); float latch_dot = 1.0f; int was = 0;
        for (int k = 0; k < 2500 && !j.crashed; k++) {
            if (k % 20 == 0) { c = mk_cmd(REF_OWN_VEL, VIPER_DAZ_ZERO, k < 900 ? VIPER_DEL_ZERO : 8, k < 900 ? 0 : 2, SPD_440, 0); viper_fpec_command(&f, &j, &c, FRAME_LIFT); }
            fpec_tick(&j, &f, 0, FRAME_LIFT, k);
            if (f.gcas_active) { if (!was) n_before = f.n_latch; fired = 1; was = 1; }
            else if (was) { resumed = 1; was = 0; float d = v3dot(n_before, f.n_latch); if (d < latch_dot) latch_dot = d; }
            if (j.agl < min_agl) min_agl = j.agl;
        }
        int p5 = fired && resumed && !j.crashed && min_agl > 0.0f;
        printf("  [%d] GCAS mid-manoeuvre: fired=%d resumed=%d min AGL %.0f m, crashed=%d  %s\n", frame, fired, resumed, min_agl, j.crashed, p5 ? "ok" : "FAIL");
        ok &= p1 && p2 && p2b && p3 && p4 && p5;
    }
    printf("  gate d: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    viper_world_default(&W);
    memset(&RW, 0, sizeof(RW)); RW.length = 2700.0f; RW.width = 45.0f;
    const char* which = argc > 1 ? argv[1] : "all";
    int frame = argc > 2 ? atoi(argv[2]) : FRAME_HORIZON_BLEND;
    int samples = argc > 3 ? atoi(argv[3]) : 3000;
    int all = !strcmp(which, "all");
    if (all || !strcmp(which, "a")) g_fail += !gate_a();
    if (all || !strcmp(which, "b")) g_fail += !gate_b();
    if (all || !strcmp(which, "c")) g_fail += !gate_c(frame, samples);
    if (all || !strcmp(which, "d")) g_fail += !gate_d();
    printf("\nFPEC: %s (%d gate(s) failed)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}

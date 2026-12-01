/* test_helo.c - the opt-in helicopter (core/src/viper_helo.c).
 *   1. hover, speed, sideways, climb and heading commands through the inner loop
 *   2. rotor behaviour: translational lift, power limit at altitude, ground effect, vortex ring, landing and crashing
 *   3. nap-of-the-earth flight over the Isle of Man, tree canopy
 *   4. radar: a hovering airframe in the clutter, the rotor's blade flash, masking
 *   5. the egocentric terrain / canopy / exposure patch
 * Run from the repository root: build\test_helo.exe */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_vmap.h"
#include "viper_rf.h"
#include "viper_helo.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); fails += !ok_; } while (0)

static ViperHeloParams P;
static ViperWorld flat;
static ViperEnv e;
static const float DEG = 0.017453293f;

typedef struct { float u, s, climb, alt, roll, pitch, yaw, power; } Now;
static Now now(const ViperHelo* h) {
    Now n; qto_euler(h->rb.q, &n.roll, &n.pitch, &n.yaw);
    n.u = h->rb.vel.x * cosf(n.yaw) + h->rb.vel.y * sinf(n.yaw); n.s = -h->rb.vel.x * sinf(n.yaw) + h->rb.vel.y * cosf(n.yaw);
    n.climb = -h->rb.vel.z; n.alt = -h->rb.pos.z; n.power = h->power;
    return n;
}

/* fly one command for `seconds` in 0.2 s decisions */
static void fly(ViperHelo* h, const ViperWorld* w, ViperHeloCmd c, float seconds) {
    for (int k = 0; k < (int)(seconds * 5.0f + 0.5f); k++) viper_helo_step(h, &P, w, &c, 0.2f);
}

static ViperHelo hovering(const ViperWorld* w, float alt) {
    ViperHelo h; viper_helo_reset(&h, &P, w, v3(0, 0, -alt), 0.0f, 0.0f);
    return h;
}

static void test_commands(void) {
    printf("[commands through the inner loop]\n");
    ViperHelo h = hovering(&flat, 200.0f);
    const ViperHeloCmd hold = { 0, 0, 0, 0 };
    fly(&h, &flat, hold, 20.0f);
    Now n = now(&h);
    const float drift = sqrtf(h.rb.pos.x * h.rb.pos.x + h.rb.pos.y * h.rb.pos.y);
    CHECK(!h.crashed && drift < 6.0f && fabsf(n.alt - 200.0f) < 2.0f && fabsf(n.u) < 0.3f && fabsf(n.s) < 0.3f && fabsf(n.climb) < 0.2f,
          "hover for 20 s: drift %.1f m, height %+.1f m, attitude roll %.1f pitch %.1f deg", drift, n.alt - 200.0f, n.roll / DEG, n.pitch / DEG);
    CHECK(n.power > 7.0e5f && n.power < 1.2e6f && fabsf(h.thrust - P.mass * VIPER_G0) < 0.05f * P.mass * VIPER_G0,
          "hover power %.0f kW, thrust %.1f kN for %.1f kN of weight", n.power / 1000.0f, h.thrust / 1000.0f, P.mass * VIPER_G0 / 1000.0f);

    const ViperHeloCmd dash = { 35.0f, 0, 0, 0 };
    float peak = 0.0f, low = 200.0f, high = 200.0f;
    for (int k = 0; k < 150; k++) {
        viper_helo_step(&h, &P, &flat, &dash, 0.2f); n = now(&h);
        peak = fmaxf(peak, n.u); low = fminf(low, n.alt); high = fmaxf(high, n.alt);
    }
    CHECK(!h.crashed && fabsf(n.u - 35.0f) < 1.5f && peak < 40.0f && high - low < 20.0f && fabsf(n.yaw) < 5.0f * DEG,
          "35 m/s ahead: %.1f m/s after 30 s (peak %.1f), height within %.0f..%.0f m, nose %.1f deg down", n.u, peak, low, high, -n.pitch / DEG);
    const float cruise_power = n.power, cruise_pitch = n.pitch;
    CHECK(cruise_power < 0.9f * 9.4e5f && cruise_pitch < -1.0f * DEG, "translational lift: %.0f kW at 35 m/s, less than in the hover", cruise_power / 1000.0f);

    h = hovering(&flat, 200.0f);
    const ViperHeloCmd side = { 0, 8.0f, 0, 0 };
    fly(&h, &flat, side, 15.0f); n = now(&h);
    CHECK(!h.crashed && fabsf(n.s - 8.0f) < 1.0f && fabsf(n.u) < 1.0f && h.rb.pos.y > 60.0f, "sideways: %.1f m/s right, %.0f m east", n.s, h.rb.pos.y);

    h = hovering(&flat, 200.0f);
    const ViperHeloCmd up = { 0, 0, 6.0f, 0 };
    fly(&h, &flat, up, 10.0f); n = now(&h);
    CHECK(fabsf(n.climb - 6.0f) < 0.7f && n.alt > 245.0f && n.alt < 265.0f, "climb 6 m/s: %.1f m/s, %.0f m gained in 10 s", n.climb, n.alt - 200.0f);

    h = hovering(&flat, 200.0f);
    const ViperHeloCmd turn = { 0, 0, 0, 90.0f * DEG };
    float t90 = -1.0f;
    for (int k = 0; k < 50; k++) {
        viper_helo_step(&h, &P, &flat, &turn, 0.2f);
        if (t90 < 0.0f && fabsf(now(&h).yaw - 90.0f * DEG) < 5.0f * DEG) t90 = 0.2f * (float)(k + 1);
    }
    n = now(&h);
    CHECK(t90 > 0.0f && t90 < 7.0f && fabsf(n.yaw - 90.0f * DEG) < 3.0f * DEG && fabsf(n.alt - 200.0f) < 6.0f,
          "turn to east: within 5 deg after %.1f s, ends %.1f deg, height %+.1f m", t90, n.yaw / DEG, n.alt - 200.0f);

    ViperHelo a = hovering(&flat, 100.0f), b = hovering(&flat, 100.0f);
    const ViperHeloCmd mix = { 20.0f, -3.0f, 1.0f, -1.0f };
    fly(&a, &flat, mix, 8.0f); fly(&b, &flat, mix, 8.0f);
    CHECK(!memcmp(&a, &b, sizeof a), "the same commands give the same flight, bit for bit");
}

static void test_rotor(void) {
    printf("[rotor, power and ground]\n");
    ViperHelo h; viper_helo_reset(&h, &P, &flat, v3(0, 0, -200.0f), 0.0f, 0.0f);
    const ViperHeloCmd fast = { 75.0f, 0, 0, 0 };
    fly(&h, &flat, fast, 45.0f);
    Now n = now(&h);
    CHECK(!h.crashed && n.u > 55.0f && n.u < 76.0f, "full speed: %.0f m/s at %.0f kW", n.u, n.power / 1000.0f);

    const ViperHeloCmd up = { 0, 0, 12.0f, 0 };
    ViperHelo low = hovering(&flat, 100.0f), high = hovering(&flat, 5500.0f);
    fly(&low, &flat, up, 8.0f); fly(&high, &flat, up, 8.0f);
    CHECK(high.power_limited && now(&high).climb < now(&low).climb - 2.0f,
          "power limit: %.1f m/s of climb at 5,500 m against %.1f m/s near sea level", now(&high).climb, now(&low).climb);

    ViperHelo near_ = hovering(&flat, 3.5f + P.gear_height), far_ = hovering(&flat, 100.0f);
    const ViperHeloCmd hold = { 0, 0, 0, 0 };
    fly(&near_, &flat, hold, 10.0f); fly(&far_, &flat, hold, 10.0f);
    CHECK(!near_.crashed && near_.power < 0.97f * far_.power, "ground effect: %.0f kW at 3.5 m, %.0f kW high up", near_.power / 1000.0f,
          far_.power / 1000.0f);

    ViperHeloParams none = P; none.ring_loss = 0.0f;
    ViperHelo ring = hovering(&flat, 600.0f), ref = ring;
    const ViperHeloCmd drop = { 0, 0, -8.0f, 0 };
    float with = 0.0f, without = 0.0f;
    for (int k = 0; k < 75; k++) {
        viper_helo_step(&ring, &P, &flat, &drop, 0.2f); viper_helo_step(&ref, &none, &flat, &drop, 0.2f);
        with = fminf(with, now(&ring).climb); without = fminf(without, now(&ref).climb);
    }
    CHECK(!ring.crashed && with < without - 0.8f,
          "vortex ring: asked for 8 m/s of vertical descent it sinks at up to %.1f m/s, %.1f without the thrust loss", -with, -without);

    ViperHelo land = hovering(&flat, 8.0f);
    const ViperHeloCmd gentle = { 0, 0, -1.0f, 0 }, hard = { 0, 0, -8.0f, 0 }, lift = { 0, 0, 3.0f, 0 };
    fly(&land, &flat, gentle, 12.0f);
    CHECK(!land.crashed && land.on_ground && fabsf(viper_helo_agl(&land, &P, &flat)) < 0.05f, "a gentle descent lands");
    fly(&land, &flat, lift, 5.0f);
    CHECK(!land.crashed && !land.on_ground && viper_helo_agl(&land, &P, &flat) > 5.0f, "and lifts off again (%.0f m)", viper_helo_agl(&land, &P, &flat));
    ViperHelo slam = hovering(&flat, 80.0f);
    fly(&slam, &flat, hard, 20.0f);
    CHECK(slam.crashed, "driving into the ground at 8 m/s is a crash");
}

/* first forest cell of the island with forest all round, nearest the centre */
static int find_forest(float* x, float* y) {
    const ViperVmap* m = viper_vmap();
    float best = 1.0e12f;
    for (int i = 5; i < m->n - 5; i++)
        for (int j = 5; j < m->n - 5; j++) {
            int all = 1;
            for (int a = -2; a <= 2 && all; a++) for (int b = -2; b <= 2 && all; b++) all = (m->surface[(i + a) * m->n + j + b] & 15) == VMAP_FOREST;
            if (!all) continue;
            const float px = m->x0 + i * m->cell, py = m->y0 + j * m->cell, d = px * px + py * py;
            if (d < best) { best = d; *x = px; *y = py; }
        }
    return best < 1.0e12f;
}

static void test_terrain(const ViperWorld* w) {
    printf("[nap of the earth over the Isle of Man]\n");
    const ViperVmap* m = viper_vmap();
    CHECK(m && m->surface != 0, "the terrain file carries surface classes");
    float sum = 0.0f, least = 1.0e9f, hills = 0.0f; int count = 0, crashed = 0;
    for (int leg = 0; leg < 4; leg++) {
        const float heading = (45.0f + 90.0f * leg) * DEG, sx = -6000.0f * cosf(heading), sy = -6000.0f * sinf(heading);
        ViperHelo h;
        const float g0 = viper_ground_height(w, sx, sy);
        viper_helo_reset(&h, &P, w, v3(sx, sy, -(g0 + viper_helo_canopy(w, sx, sy) + 40.0f)), heading, 25.0f);
        float lo = g0, hi = g0;
        for (int k = 0; k < 600 && !h.crashed; k++) {
            ViperHeloCmd c = { 25.0f, 0, 0, heading };
            c.climb = viper_helo_noe_climb(&h, &P, w, 25.0f, 8.0f);
            viper_helo_step(&h, &P, w, &c, 0.2f);
            const float g = viper_ground_height(w, h.rb.pos.x, h.rb.pos.y);
            const float clear = viper_helo_agl(&h, &P, w) - viper_helo_canopy(w, h.rb.pos.x, h.rb.pos.y);
            lo = fminf(lo, g); hi = fmaxf(hi, g);
            if (k > 50) { sum += clear; count++; least = fminf(least, clear); }
        }
        crashed += h.crashed; hills = fmaxf(hills, hi - lo);
    }
    CHECK(crashed == 0 && least > 5.0f && sum / count < 70.0f,
          "four 3 km legs at 25 m/s over up to %.0f m of relief: no crash, clearance mean %.0f m, least %.0f m", hills, sum / count, least);

    float fx = 0, fy = 0;
    const int found = find_forest(&fx, &fy);
    CHECK(found && viper_helo_canopy(w, fx, fy) > 10.0f, "a stand of trees at (%.0f, %.0f)", fx, fy);
    if (!found) return;
    const float g = viper_ground_height(w, fx, fy);
    const Vec3 under = v3(fx, fy, -(g + 5.0f)), over = v3(fx, fy, -(g + 80.0f));
    const Vec3 watcher = v3(fx + 400.0f, fy, -(viper_ground_height(w, fx + 400.0f, fy) + 5.0f));
    CHECK(!viper_helo_canopy_clear(w, watcher, under) && viper_helo_canopy_clear(w, v3(fx, fy, -(g + 900.0f)), over),
          "the canopy hides a point 5 m up from a ground observer 400 m away, not one in the open sky");
    ViperHelo h; viper_helo_reset(&h, &P, w, v3(fx, fy, -(g + 40.0f)), 0.0f, 0.0f);
    const ViperHeloCmd sink = { 0, 0, -2.0f, 0 };
    fly(&h, w, sink, 30.0f);
    CHECK(h.crashed && viper_helo_agl(&h, &P, w) > 3.0f, "settling into the trees is a crash (at %.0f m above the ground)", viper_helo_agl(&h, &P, w));
}

static void test_radar(void) {
    printf("[radar against a helicopter]\n");
    memset(&e, 0, sizeof e);
    viper_world_default(&e.world); e.world.preset.density_mult = 1.0f;
    e.rf.flags = VIPER_RF_RADAR;
    /* a fighter radar 4 km up and 25 km away looking down at a hover 30 m above flat ground */
    const float g = viper_ground_height(&e.world, 0, 0);
    ViperHelo h; viper_helo_reset(&h, &P, &e.world, v3(0, 0, -(g + 30.0f)), 0.0f, 0.0f);
    const Vec3 look_down = v3(25000.0f, 0, -(g + 4000.0f));
    ViperHeloLook l;
    viper_helo_radar_look(&e.world, &e.rf, look_down, VIPER_RF_R0_JET, VIPER_RF_LAMBDA_X, &h, &P, 0.05f, &l);
    CHECK(!l.body && l.rotor && l.flash_share >= 1.0f, "hovering over ground: airframe lost in the clutter (%.0f dB), blade flash seen (%.0f dB)",
          l.body_db, l.rotor_db);
    h.rb.vel = v3(60.0f, 0, 0);
    viper_helo_radar_look(&e.world, &e.rf, look_down, VIPER_RF_R0_JET, VIPER_RF_LAMBDA_X, &h, &P, 0.05f, &l);
    CHECK(l.body, "flying at the radar at 60 m/s the airframe shows (%.0f dB)", l.body_db);
    h.rb.vel = v3(0, 0, 0);
    viper_helo_radar_look(&e.world, &e.rf, v3(300.0f, 0, -(g + 6000.0f)), VIPER_RF_R0_JET, VIPER_RF_LAMBDA_X, &h, &P, 0.05f, &l);
    CHECK(l.rotor_db < 40.0f * log10f(VIPER_RF_R0_JET / 5972.0f) + 10.0f * log10f(P.rcs_flash) - 15.0f,
          "seen along the rotor axis the flash falls into the clutter too (%.0f dB)", l.rotor_db);
    viper_helo_radar_look(&e.world, &e.rf, look_down, VIPER_RF_R0_JET, VIPER_RF_LAMBDA_X, &h, &P, 0.005f, &l);
    CHECK(!l.rotor && fabsf(l.flash_share - 0.106f) < 0.01f, "a 5 ms dwell holds a flash %.0f%% of the time: not counted as a detection",
          100.0f * l.flash_share);
    viper_helo_radar_look(&e.world, &e.rf, v3(80000.0f, 0, -(g + 4000.0f)), VIPER_RF_R0_JET, VIPER_RF_LAMBDA_X, &h, &P, 0.05f, &l);
    CHECK(!l.rotor && !l.body && l.rotor_db < 0.0f, "out of range: neither");
    CHECK(fabsf(viper_rf_rotor_flash_share(0.02f, 5, 220.0f, 6.6f) - fminf(1.0f, 0.02f * 220.0f / (6.2831853f * 6.6f) * 10.0f)) < 1e-5f,
          "an odd number of blades flashes twice as often");
}

static void test_patch(const ViperWorld* w) {
    printf("[egocentric patch]\n");
    static float out[VIPER_HELO_CHANNELS][VIPER_HELO_PATCH][VIPER_HELO_PATCH], high[VIPER_HELO_CHANNELS][VIPER_HELO_PATCH][VIPER_HELO_PATCH];
    const float g = viper_ground_height(w, 1000.0f, 1000.0f);
    ViperHelo h; viper_helo_reset(&h, &P, w, v3(1000.0f, 1000.0f, -(g + 25.0f)), 0.0f, 0.0f);
    viper_helo_patch(w, &h, &P, 0, 0, 150.0f, &out[0][0][0]);
    float rough = 0.0f, lit = 0.0f;
    for (int i = 0; i < VIPER_HELO_PATCH; i++) for (int j = 0; j < VIPER_HELO_PATCH; j++) { rough += fabsf(out[0][i][j]); lit += out[2][i][j]; }
    CHECK(fabsf(out[0][5][5]) < 1e-6f && rough > 0.0f && lit == 0.0f, "centre cell is the ground below; no emitters, no exposure");
    CHECK(fabsf(out[0][10][5] - vclampf((viper_ground_height(w, 1750.0f, 1000.0f) - g) / 200.0f, -1.0f, 1.0f)) < 1e-5f,
          "heading north, row 10 is 750 m north");
    ViperHelo east; viper_helo_reset(&east, &P, w, v3(1000.0f, 1000.0f, -(g + 25.0f)), 90.0f * DEG, 0.0f);
    viper_helo_patch(w, &east, &P, 0, 0, 150.0f, &high[0][0][0]);
    CHECK(fabsf(high[0][10][5] - vclampf((viper_ground_height(w, 1000.0f, 1750.0f) - g) / 200.0f, -1.0f, 1.0f)) < 1e-5f,
          "heading east, row 10 is 750 m east");
    /* three emitters round the island: climbing shows the helicopter to more of them */
    Vec3 radar[3];
    const float at[3][2] = { { 9000.0f, 2000.0f }, { -7000.0f, -5000.0f }, { 1500.0f, 9000.0f } };
    for (int k = 0; k < 3; k++) radar[k] = v3(at[k][0], at[k][1], -(viper_ground_height(w, at[k][0], at[k][1]) + 20.0f));
    viper_helo_patch(w, &h, &P, radar, 3, 150.0f, &out[0][0][0]);
    ViperHelo up = h; up.rb.pos.z = -(g + 800.0f);
    viper_helo_patch(w, &up, &P, radar, 3, 150.0f, &high[0][0][0]);
    float low_sum = 0.0f, high_sum = 0.0f; int ranged = 1;
    for (int i = 0; i < VIPER_HELO_PATCH; i++)
        for (int j = 0; j < VIPER_HELO_PATCH; j++) {
            low_sum += out[2][i][j]; high_sum += high[2][i][j];
            ranged &= out[2][i][j] >= 0.0f && out[2][i][j] <= 1.0f && out[1][i][j] >= 0.0f && out[1][i][j] <= 1.0f;
        }
    CHECK(ranged && high_sum > low_sum + 10.0f, "mean exposure to three radars: %.2f at 25 m, %.2f at 800 m", low_sum / 121.0f, high_sum / 121.0f);
}

int main(void) {
    printf("helicopter\n");
    viper_helo_params_default(&P);
    viper_world_default(&flat); flat.preset.density_mult = 1.0f;
    test_commands(); test_rotor(); test_radar();
    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { printf("  FAIL  core/data/isle_of_man.vmap missing\n"); return 1; }
    ViperWorld island; viper_world_default(&island); island.preset.density_mult = 1.0f; viper_world_use_real(&island);
    test_terrain(&island); test_patch(&island);
    printf(fails ? "FAILED: %d\n" : "all ok\n", fails);
    return fails != 0;
}

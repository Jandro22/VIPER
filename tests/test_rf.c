/* test_rf.c - the optional sensor physics (core/src/viper_rf.c) and the ground-defence coast / handoff bits.
 *
 *   1. knife-edge diffraction: the loss curve, VHF against X band over a synthetic ridge and over Snaefell
 *   2. look-down clutter notch: a beaming jet drops out, closing and opening jets stay tracked
 *   3. noise jamming: burn-through range falls as 1 / sqrt(power), sidelobes, one-way warning receivers
 *   4. cloud deck: infrared sight and heat seekers blocked, radar unaffected
 *   5. SAM coast-and-reacquire, battery handoff and the VHF search cue
 * Run from the repository root: build\test_rf.exe */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_dlz_lut.h"
#include "viper_vmap.h"
#include "viper_rf.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); fails += !ok_; } while (0)

static ViperEnv e;
static float obs[VIPER_OBS_DIM], rew[1];
static unsigned char mask[VIPER_MASK_DIM], term[1], trunc_[1];
static int32_t act[VIPER_ACT_BRANCHES];
static const float DEG = 0.017453293f;

/* a flat episode with one blue jet (0) and one red jet (1), everything else removed */
static void fresh(void) {
    memset(&e, 0, sizeof e);
    e.observations = obs; e.masks = mask; e.actions = act; e.rewards = rew; e.terminals = term; e.truncations = trunc_;
    viper_env_init(&e, 4242u, 1, SCEN_BVR, 2);
    e.dr_scale = 0.0f; e.next_episode_seed = 4242u; e.next_episode_level = 2; viper_env_reset(&e);
    e.n_jets = 2; e.jets[1].team = 1; e.jets[0].team = 0;
    memset(e.missiles, 0, sizeof e.missiles); memset(e.sams, 0, sizeof e.sams); memset(e.ground, 0, sizeof e.ground);
    e.n_traffic = 0; memset(e.traffic, 0, sizeof e.traffic);
}

static void place(int i, float x, float y, float alt, float hdg_deg) {
    JetState* j = &e.jets[i];
    const float h = hdg_deg * DEG;
    j->rb.pos = v3(x, y, -alt); j->rb.q = qfrom_euler(0.0f, 0.0f, h); j->rb.vel = v3(250.0f * cosf(h), 250.0f * sinf(h), 0.0f);
    j->yaw = h; j->alive = 1; j->radar_on = 1; j->target = ENT_NONE; j->cm_timer = 0.0f;
    j->agl = alt - viper_ground_height(&e.world, x, y);
}

static int sees(int viewer, int code) { viper_sensors_update(&e); return (int)(e.trk_own[viewer] >> code & 1ull); }

/* ------------------------------------------------------------------ 1. diffraction */
static float hm[101 * 101];

static void ridge(float H, float alt, float* lx, float* lv) {
    ViperWorld w; viper_world_default(&w);
    for (int i = 0; i < 101; i++) for (int j = 0; j < 101; j++) hm[i * 101 + j] = (i >= 48 && i <= 52) ? H : 0.0f;
    w.heightmap = hm; w.terrain_id = 0; w.hm_n = 101; w.hm_cell = 200.0f; w.hm_x0 = 0.0f; w.hm_y0 = -10000.0f; w.hm_scale = 1.0f;
    w.ground_elev = 0.0f; w.los_mode = 1;
    const Vec3 a = v3(0, 0, -alt), b = v3(20000.0f, 0, -alt);
    *lx = viper_rf_diffraction_db(&w, a, b, VIPER_RF_LAMBDA_X);
    *lv = viper_rf_diffraction_db(&w, a, b, VIPER_RF_LAMBDA_VHF);
}

static void test_diffraction(void) {
    printf("[knife-edge diffraction]\n");
    CHECK(fabsf(viper_rf_knife_edge_db(0.0f) - 6.03f) < 0.05f, "grazing (nu = 0): %.2f dB one way", viper_rf_knife_edge_db(0.0f));
    CHECK(viper_rf_knife_edge_db(-0.78f) == 0.0f && viper_rf_knife_edge_db(-3.0f) == 0.0f && viper_rf_knife_edge_db(-0.77f) < 0.2f,
          "no loss at and below nu = -0.78, continuous there (%.2f dB just above)", viper_rf_knife_edge_db(-0.77f));
    CHECK(fabsf(viper_rf_knife_edge_db(2.4f) - 20.54f) < 0.05f, "nu = 2.4: %.2f dB", viper_rf_knife_edge_db(2.4f));
    const float alt = 500.0f, bulge = 20000.0f * 20000.0f / (8.0f * VIPER_K_RADAR * 6371000.0f);
    float x, v;
    ridge(alt - bulge, alt, &x, &v);
    CHECK(fabsf(x - 6.03f) < 0.3f && fabsf(v - 6.03f) < 0.3f, "ridge touching the ray over 20 km: X %.2f dB, VHF %.2f dB (both about 6)", x, v);
    ridge(alt - bulge + 50.0f, alt, &x, &v);
    CHECK(fabsf(x - 28.1f) < 0.6f && fabsf(v - 12.7f) < 0.6f, "ridge 50 m above the ray: X %.1f dB, VHF %.1f dB", x, v);
    ridge(alt - bulge - 15.0f, alt, &x, &v);
    CHECK(x == 0.0f && fabsf(v - 3.96f) < 0.3f,"ridge 15 m below the ray: X %.2f dB, VHF %.2f dB (long waves still feel it)", x, v);

    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { printf("  FAIL  core/data/isle_of_man.vmap missing\n"); fails++; return; }
    const ViperRealTerrain* R = viper_real_terrain();
    int pk = 0;
    for (int i = 1; i < R->n * R->n; i++) if (R->h[i] > R->h[pk]) pk = i;
    const float px = R->x0 + (pk / R->n) * R->cell, py = R->y0 + (pk % R->n) * R->cell, ph = R->h[pk];
    ViperWorld w; viper_world_default(&w); viper_world_use_real(&w);
    const Vec3 a = v3(px, py - 6000.0f, -(viper_ground_height(&w, px, py - 6000.0f) + 80.0f));
    const Vec3 b = v3(px, py + 6000.0f, -(viper_ground_height(&w, px, py + 6000.0f) + 80.0f));
    x = viper_rf_diffraction_db(&w, a, b, VIPER_RF_LAMBDA_X); v = viper_rf_diffraction_db(&w, a, b, VIPER_RF_LAMBDA_VHF);
    CHECK(!viper_los_clear(&w, a, b) && v > 0.0f && x > v + 8.0f,
          "across Snaefell (%.0f m), 80 m above the ground either side: X %.1f dB, VHF %.1f dB one way", ph, x, v);
    const Vec3 hi_a = v3(a.x, a.y, -(ph + 1500.0f)), hi_b = v3(b.x, b.y, -(ph + 1500.0f));
    CHECK(viper_rf_diffraction_db(&w, hi_a, hi_b, VIPER_RF_LAMBDA_X) == 0.0f && viper_rf_diffraction_db(&w, hi_a, hi_b, VIPER_RF_LAMBDA_VHF) == 0.0f,
          "1500 m above the summit: no loss at either band");
}

/* ------------------------------------------------------------------ 2. clutter notch */
static void test_notch(void) {
    printf("[look-down clutter notch, 40 km, radar at 6000 m]\n");
    fresh(); e.rf.flags = VIPER_RF_RADAR;
    place(0, 0, 0, 6000.0f, 0);
    place(1, 40000.0f, 0, 300.0f, 90.0f);
    CHECK(!sees(0, 1), "beaming at 300 m: lost (%.1f dB)", viper_rf_radar_margin_db(&e, 0, e.jets[0].rb.pos, VIPER_RF_R0_JET,
          VIPER_RF_LAMBDA_X, e.jets[1].rb.pos, e.jets[1].rb.vel, viper_rf_jet_rcs(&e.jets[1], e.jets[0].rb.pos)));
    place(1, 40000.0f, 0, 300.0f, 180.0f); CHECK(sees(0, 1), "closing at 300 m: tracked");
    place(1, 40000.0f, 0, 300.0f, 0.0f);   CHECK(sees(0, 1), "opening at 300 m: tracked");
    place(1, 40000.0f, 0, 9000.0f, 90.0f); CHECK(sees(0, 1), "beaming above the radar (sky behind it): tracked");
    place(1, 40000.0f, 0, 300.0f, 90.0f);
    e.rf.notch_ms = 0.001f; e.jets[1].rb.vel = v3(5.0f, 250.0f, 0.0f);
    CHECK(sees(0, 1), "the notch width is a parameter: narrowed to nothing, the same jet is tracked");
    e.rf.flags = 0; e.rf.notch_ms = 0.0f; place(1, 40000.0f, 0, 300.0f, 90.0f);
    CHECK(sees(0, 1), "original radar (flags 0): the same beaming jet is tracked");
    const float nose = viper_rf_jet_rcs(&e.jets[1], v3(40000.0f, 90000.0f, -300.0f)), beam = viper_rf_jet_rcs(&e.jets[1], e.jets[0].rb.pos);
    CHECK(fabsf(nose - 3.0f) < 0.01f && beam > 14.0f, "cross-section: %.1f m^2 nose on, %.1f m^2 on the beam", nose, beam);
}

/* ------------------------------------------------------------------ 3. jamming */
/* the longest slant range at which a radar still detects jet 1, nose on and jamming with erp watts: a fighter's radar at
 * 9000 m (jet 0), or a site's fire-control radar on the ground with the jet low enough (500 m) to stay nearly nose on */
static float burn_through_km(float erp, int site) {
    e.rf.jam_erp_w[site ? 0 : 1] = erp; e.rf.jam_erp_w[site ? 1 : 0] = 0.0f;
    e.jets[1].team = site ? 0 : 1;
    const Vec3 radar = site ? v3(0, 0, -17.0f) : v3(0, 0, -9000.0f);
    const float alt = site ? 500.0f : 9000.0f;
    float lo = 100.0f, hi = 150000.0f, slant = 0.0f;
    for (int it = 0; it < 40; it++) {
        const float mid = 0.5f * (lo + hi);
        place(1, mid, 0, alt, 180.0f);
        const float m = viper_rf_radar_margin_db(&e, site ? 1 : 0, radar, site ? VIPER_RF_R0_SAM_FC : VIPER_RF_R0_JET,
                                                 VIPER_RF_LAMBDA_X, e.jets[1].rb.pos, e.jets[1].rb.vel,
                                                 viper_rf_jet_rcs(&e.jets[1], radar));
        if (m >= 0.0f) { lo = mid; slant = v3len(v3sub(e.jets[1].rb.pos, radar)); } else hi = mid;
    }
    e.jets[1].team = 1;
    return slant / 1000.0f;
}

static void test_jamming(void) {
    printf("[noise jamming]\n");
    fresh(); e.rf.flags = VIPER_RF_JAMMING;                      /* switches the radar equation on by itself */
    place(0, 0, 0, 9000.0f, 0);
    const float r0 = burn_through_km(0.0f, 1), r1 = burn_through_km(1000.0f, 1), r4 = burn_through_km(4000.0f, 1),
                r16 = burn_through_km(16000.0f, 1);
    CHECK(fabsf(r0 - VIPER_RF_R0_SAM_FC / 1000.0f * powf(3.0f, 0.25f)) < 0.6f, "fire control, no jamming, nose on: detected at %.1f km", r0);
    CHECK(r1 > 12.0f && r1 < 22.0f, "fire control against a 1 kW self-protection jammer: burns through at %.1f km", r1);
    CHECK(r16 > 1.0f && fabsf(r4 / r1 - 0.5f) < 0.04f && fabsf(r16 / r4 - 0.5f) < 0.04f,
          "4x the power halves it each time, never to zero: %.1f -> %.1f -> %.1f km", r1, r4, r16);
    const float f0 = burn_through_km(0.0f, 0), f1 = burn_through_km(1000.0f, 0);
    CHECK(fabsf(f0 - 45.0f * powf(3.0f, 0.25f)) < 0.3f && f1 > r1 && f1 < f0, "fighter radar: %.1f km clean, %.1f km against 1 kW", f0, f1);
    e.rf.eccm_db = 40.0f;
    CHECK(burn_through_km(1000.0f, 1) > 1.8f * r1, "the anti-jam margin is a parameter: 40 dB burns through at %.1f km", burn_through_km(1000.0f, 1));
    e.rf.eccm_db = 0.0f; e.rf.jam_erp_w[0] = 0.0f;
    e.rf.jam_erp_w[1] = 1000.0f; place(0, 0, 0, 9000.0f, 0); place(1, 40000.0f, 0, 9000.0f, 180.0f);
    const float main_jn = viper_rf_jam_to_noise(&e, 0, e.jets[0].rb.pos, e.jets[1].rb.pos);
    const float side_jn = viper_rf_jam_to_noise(&e, 0, e.jets[0].rb.pos, v3(0, 40000.0f, -9000.0f));
    CHECK(fabsf(10.0f * log10f(main_jn / side_jn) - 30.0f) < 0.1f, "jammer to noise at 40 km: %.1f dB in the beam, %.1f dB in the sidelobes",
          10.0f * log10f(main_jn), 10.0f * log10f(side_jn));
    CHECK(viper_rf_jam_to_noise(&e, 1, e.jets[1].rb.pos, e.jets[0].rb.pos) == 0.0f, "a side's jammers do not jam its own radars");

    e.rf.jam_erp_w[1] = 0.0f;
    place(0, 0, 0, 9000.0f, 0); e.jets[0].radar_on = 0;
    place(1, 100000.0f, 0, 9000.0f, 180.0f);
    viper_sensors_update(&e);
    CHECK(e.rwr[0][1] == 1, "warning receiver hears a radar at 100 km, beyond that radar's own reach");
    e.jets[1].radar_on = 0; viper_sensors_update(&e);
    CHECK(e.rwr[0][1] == 0, "radar off: silent");
    e.rf.jam_erp_w[1] = 1000.0f; viper_sensors_update(&e);
    CHECK(e.rwr[0][1] == 1, "radar off but jamming: a bearing to the jammer");
    e.rf.flags = 0; e.rf.jam_erp_w[1] = 0.0f; e.jets[1].radar_on = 1; viper_sensors_update(&e);
    CHECK(e.rwr[0][1] == 0, "original receivers (flags 0): nothing at 100 km");
}

/* ------------------------------------------------------------------ 4. cloud deck */
static int heat_seeker_holds(void) {
    MissileState* m = &e.missiles[0];
    memset(m, 0, sizeof(*m));
    m->type = MSL_AIM9X; m->active = 1; m->team = 0; m->owner = 0; m->target = 1; m->age = 1.0f;
    m->pos = e.jets[0].rb.pos; m->vel = v3scale(v3sub(e.jets[1].rb.pos, m->pos), 600.0f / v3len(v3sub(e.jets[1].rb.pos, m->pos)));
    m->performance_mult = m->life_mult = m->pk_mult = 1.0f; m->tv_prev = e.jets[1].rb.vel;
    viper_weapons_step(&e, VIPER_PHYS_DT);
    const int held = m->target == 1;
    memset(m, 0, sizeof(*m));
    return held;
}

static void test_cloud(void) {
    printf("[cloud deck 6000-7800 m]\n");
    fresh();
    place(0, 0, 0, 5000.0f, 0); place(1, 3500.0f, 0, 8500.0f, 0);
    e.jets[0].radar_on = 0; CHECK(sees(0, 1) && heat_seeker_holds(), "clouds off: seen by infrared across the deck, heat seeker holds");
    e.rf.flags = VIPER_RF_CLOUD;
    e.jets[0].radar_on = 0; CHECK(!sees(0, 1), "clouds on, radar off: hidden (%.0f m of cloud on the path, range factor %.1e)",
        viper_rf_cloud_path_m(&e, e.jets[0].rb.pos, e.jets[1].rb.pos), viper_rf_optic_factor(&e, e.jets[0].rb.pos, e.jets[1].rb.pos));
    CHECK(!heat_seeker_holds(), "heat seeker loses it");
    e.jets[0].radar_on = 1; CHECK(sees(0, 1), "radar on: tracked through the cloud");
    place(1, 4000.0f, 0, 5000.0f, 0); e.jets[0].radar_on = 0;
    CHECK(sees(0, 1) && viper_rf_optic_factor(&e, e.jets[0].rb.pos, e.jets[1].rb.pos) == 1.0f, "both below the deck: unaffected");
}

/* ------------------------------------------------------------------ 5. ground defence */
static void battery(int s, float x, float y, int state, int target) {
    SamState* sm = &e.sams[s];
    memset(sm, 0, sizeof(*sm));
    sm->pos = v3(x, y, -5.0f); sm->alive = 1; sm->missiles = 6; sm->state = (uint8_t)state; sm->target = (int8_t)target;
    sm->range_mult = sm->pk_mult = 1.0f;
}

/* a missile of battery 0 climbing straight up, its seeker pointing far from the jet */
static void up_missile(int keep_coast) {
    MissileState* m = &e.missiles[0];
    const float coast = m->coast_t; const int8_t tgt = m->target;
    memset(m, 0, sizeof(*m));
    m->type = MSL_SAM; m->active = 1; m->team = 1; m->owner = -1; m->target = keep_coast ? tgt : 0; m->age = 2.0f;
    m->pos = v3(0, 0, -2000.0f); m->vel = v3(0, 0, -600.0f); m->performance_mult = m->life_mult = m->pk_mult = 1.0f;
    m->mem = e.jets[0].rb.pos; m->mem_vel = e.jets[0].rb.vel; m->tv_prev = e.jets[0].rb.vel;
    if (keep_coast) m->coast_t = coast;
}

static void sam_world(void) {
    fresh(); e.n_jets = 1;
    place(0, 20000.0f, 0, 5000.0f, 180.0f);
    battery(0, 0, 0, SAM_TRACK, 0); battery(1, 0, 5000.0f, SAM_RADAR_OFF, -1);
}

static int guided_after_one_tick(void) { viper_weapons_step(&e, VIPER_PHYS_DT); return e.missiles[0].target == 0; }

static float coast_seconds(void) {                    /* how long the missile keeps its target with no track at all */
    up_missile(0);
    for (int k = 0; k < 2000; k++) {
        viper_weapons_step(&e, VIPER_PHYS_DT);
        if (e.missiles[0].target != 0) return k * VIPER_PHYS_DT;
        up_missile(1);
    }
    return -1.0f;
}

/* one missile launched at a still jet `range` metres away at 5000 m, the site tracking throughout: s to the fuze or -1 */
static float engage(int bits, float range) {
    sam_world(); e.sam_doctrine = (uint8_t)bits; e.sams[1].alive = 0;
    place(0, range, 0, 5000.0f, 180.0f); e.jets[0].rb.vel = v3(0, 0, 0); e.jets[0].health = 1.0f;
    MissileState* m = &e.missiles[0];
    m->type = MSL_SAM; m->active = 1; m->team = 1; m->owner = -1; m->target = 0; m->pos = v3(0, 0, -10.0f); m->vel = v3(0, 0, -150.0f);
    m->performance_mult = m->life_mult = m->pk_mult = 1.0f; m->mem = e.jets[0].rb.pos;
    viper_sam_launch_setup(&e, m);
    for (int k = 0; k < 12000 && m->active; k++) {
        viper_weapons_step(&e, VIPER_PHYS_DT);
        if (e.jets[0].health < 1.0f) return k * VIPER_PHYS_DT;
    }
    return -1.0f;
}

/* missiles a site fires in 10 s at a still jet `range` metres away */
static int launches(int bits, float range) {
    sam_world(); e.sam_doctrine = (uint8_t)bits; e.sams[1].alive = 0;
    battery(0, 0, 0, SAM_SEARCH, -1);
    place(0, range, 0, 5000.0f, 180.0f); e.jets[0].rb.vel = v3(0, 0, 0);
    for (int k = 0; k < 100; k++) viper_defenses_step(&e, VIPER_AI_DT);
    return 6 - e.sams[0].missiles;
}

static void test_defences(void) {
    printf("[coast and reacquire]\n");
    sam_world(); up_missile(0);
    CHECK(guided_after_one_tick(), "battery tracking: guided");
    e.sams[0].state = SAM_RADAR_OFF; e.sams[0].target = -1; up_missile(0);
    CHECK(!guided_after_one_tick(), "original behaviour: radar off, the missile drops its target at once");
    e.sam_doctrine = VIPER_SAM_COAST; up_missile(0);
    CHECK(guided_after_one_tick() && e.missiles[0].coast_t > 0.0f, "coast: keeps its target without a track");
    const Vec3 v0 = e.missiles[0].vel;
    for (int k = 0; k < 100; k++) viper_weapons_step(&e, VIPER_PHYS_DT);
    CHECK(e.missiles[0].target == 0 && e.missiles[0].vel.x > v0.x + 50.0f, "coast: turns toward the predicted point (north speed %.0f -> %.0f m/s)",
          v0.x, e.missiles[0].vel.x);
    up_missile(1); e.sams[0].state = SAM_TRACK; e.sams[0].target = 0;
    CHECK(guided_after_one_tick() && e.missiles[0].coast_t == 0.0f, "radar back inside the window: guidance resumes");
    e.sams[0].state = SAM_RADAR_OFF; e.sams[0].target = -1;
    float t = coast_seconds();
    CHECK(fabsf(t - 8.0f) < 0.05f, "default window: dropped after %.2f s", t);
    e.sam_coast_s = 3.0f; t = coast_seconds();
    CHECK(fabsf(t - 3.0f) < 0.05f, "window set to 3 s: dropped after %.2f s", t);

    printf("[handoff]\n");
    sam_world();
    e.sams[0].state = SAM_RADAR_OFF; e.sams[0].target = -1; e.sams[1].state = SAM_TRACK; e.sams[1].target = 0;
    up_missile(0); CHECK(!guided_after_one_tick(), "original behaviour: another battery's track does not help");
    e.sam_doctrine = VIPER_SAM_HANDOFF;
    up_missile(0); CHECK(guided_after_one_tick(), "handoff: the second battery guides it");
    e.sams[0].alive = 0; up_missile(0); CHECK(guided_after_one_tick(), "handoff: also after the launching battery is destroyed");
    e.sams[1].target = -1; up_missile(0); CHECK(!guided_after_one_tick(), "handoff needs that battery to track the same jet");
    e.sams[1].target = 0; e.sams[1].state = SAM_SEARCH; up_missile(0); CHECK(!guided_after_one_tick(), "searching is not tracking");

    printf("[VHF search cue, radar physics on]\n");
    sam_world(); e.rf.flags = VIPER_RF_RADAR;
    battery(0, 0, 0, SAM_SEARCH, -1); e.sams[1].alive = 0;
    place(0, 55000.0f, 0, 9000.0f, 180.0f);
    for (int k = 0; k < 40; k++) viper_defenses_step(&e, VIPER_AI_DT);
    CHECK(e.sams[0].state == SAM_SEARCH && e.sams[0].target == 0 && e.sams[0].missiles == 6,
          "55 km nose on: the search radar holds it, fire control cannot (state %d)", e.sams[0].state);
    place(0, 30000.0f, 0, 9000.0f, 180.0f);
    viper_defenses_step(&e, VIPER_AI_DT);
    CHECK(e.sams[0].state == SAM_TRACK, "closing to 30 km: fire control takes the cued jet at once");
    for (int k = 0; k < 60; k++) viper_defenses_step(&e, VIPER_AI_DT);
    CHECK(e.sams[0].missiles < 6, "and launches (%d missiles left)", e.sams[0].missiles);

    printf("[a site against a jamming jet]\n");
    sam_world(); e.rf.flags = VIPER_RF_JAMMING; e.rf.jam_erp_w[0] = 1000.0f;
    battery(0, 0, 0, SAM_SEARCH, -1); e.sams[1].alive = 0;
    place(0, 30000.0f, 0, 3000.0f, 180.0f);
    for (int k = 0; k < 80; k++) viper_defenses_step(&e, VIPER_AI_DT);
    CHECK(e.sams[0].state == SAM_SEARCH && e.sams[0].missiles == 6, "30 km, 1 kW: no fire-control track, no launch");
    place(0, 11000.0f, 0, 3000.0f, 180.0f);
    for (int k = 0; k < 80; k++) viper_defenses_step(&e, VIPER_AI_DT);
    CHECK(e.sams[0].missiles < 6, "11 km, 1 kW: burnt through, launches (%d missiles left)", e.sams[0].missiles);

    printf("[longer-reach interceptor]\n");
    float t0 = engage(0, 36000.0f), t8 = engage(VIPER_SAM_REACH, 36000.0f);
    CHECK(t0 < 0.0f && t8 > 0.0f, "still jet at 36 km and 5000 m: the original misses, the longer-reach one reaches the fuze after %.0f s", t8);
    CHECK(launches(0, 38000.0f) == 0 && launches(VIPER_SAM_REACH, 38000.0f) > 0, "launches at 38 km only with the longer reach");
    CHECK(launches(VIPER_SAM_REACH | VIPER_SAM_DISCIPLINE, 38000.0f) > 0 && launches(VIPER_SAM_DISCIPLINE, 30000.0f) == 0,
          "the launch gate follows the missile: still jet, discipline allows 38 km with it and refuses 30 km without");
    CHECK(viper_sam_launch_range(&e) == 35000.0f && (e.sam_doctrine = VIPER_SAM_REACH, viper_sam_launch_range(&e) == 40000.0f),
          "site range the pilots are told: 35 km, 40 km with the longer reach");
}

int main(void) {
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    viper_terrain_pool_init();
    test_notch();
    test_jamming();
    test_cloud();
    test_defences();
    test_diffraction();
    printf("SENSOR PHYSICS AND GROUND DEFENCE: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

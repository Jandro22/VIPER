/* test_fcc.c - fire control computer unit tests: error / latency / dropout hooks with NON-ZERO values (defaults are zero),
 * stable track-ID -> slot mapping, hard masks and the fire-control state machine (0.4 s dwell at 5 and 10 Hz, cancel,
 * duplicate suppression). */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fcc.h"
#include "viper_fpec.h"
#include "viper_dlz_lut.h"

static int g_fail = 0;
#define CHECK(c, ...) do { printf("  %s ", (c) ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); if (!(c)) g_fail++; } while (0)

static ViperEnv E;
static float OBS[VIPER_OBS_DIM], REW[1]; static unsigned char MASK[VIPER_MASK_DIM], TERM[1], TRUNC[1]; static int32_t ACT[VIPER_ACT_BRANCHES];

/* a clean BVR geometry: bandit 25 km ahead, hot */
static void setup(uint32_t seed) {
    memset(&E, 0, sizeof(E));
    E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
    viper_env_init(&E, seed, 1, SCEN_BVR, 2);
    E.dr_scale = 0.0f; viper_env_reset(&E);
    JetState* a = &E.jets[0]; JetState* b = &E.jets[1];
    viper_jet_spawn_air(a, 0, 0, 7000, 0, 280); viper_jet_spawn_air(b, 25000, 500, 7000, 3.14159f, 280);
    a->team = 0; b->team = 1; a->health = b->health = 1; a->alive = b->alive = 1; a->radar_on = b->radar_on = 1;
    a->n_amraam = 4; a->n_aim9 = 2; b->n_amraam = 0; b->n_aim9 = 0; a->cm_charges = 10; a->target = b->target = ENT_NONE;
    viper_sensors_update(&E); viper_sensors_update(&E); viper_sensors_update(&E);
    for (int i = 0; i < 2; i++) { viper_fcc_reset(&E, i); viper_fpec_reset(&E.fpec[i], &E.jets[i]); viper_fcc_update(&E, i, 0.1f); }
}

static void idle_action(int32_t* a) { memset(a, 0, sizeof(int32_t) * VIPER_ACT_BRANCHES); a[A_TGT] = VIPER_NONE_SLOT; a[A_DAZ] = VIPER_DAZ_ZERO; a[A_DEL] = VIPER_DEL_ZERO; a[A_GFRAC] = 1; a[A_SPEED] = SPD_440; a[A_FLOOR] = 1; }

int main(void) {
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing  FAIL\n"); return 1; }
    printf("[FCC defaults]\n");
    setup(11u);
    int s = viper_fcc_slot_of(&E, 0, 1);
    CHECK(s >= 0, "bandit has a slot (%d)", s);
    FccTrack t0 = E.fcc[0].trk[s];
    CHECK(v3len(v3sub(t0.pos, E.jets[1].rb.pos)) < 1.0f && v3len(v3sub(t0.vel, E.jets[1].rb.vel)) < 1.0f, "zero hooks: track equals truth");
    CHECK(t0.pk_aam > 0.0f && t0.rn[0] > 0.0f, "DLZ cue: Pk %.2f, R/R50 %.2f %.2f %.2f %.2f", t0.pk_aam, t0.rn[0], t0.rn[1], t0.rn[2], t0.rn[3]);

    printf("[error hooks, non-zero]\n");
    setup(11u); E.noise.pos_per_km = 20.0f; E.noise.vel_noise = 15.0f;
    double se = 0, sv = 0; int n = 0;
    for (int k = 0; k < 200; k++) { viper_fcc_update(&E, 0, 0.1f); s = viper_fcc_slot_of(&E, 0, 1); se += v3len(v3sub(E.fcc[0].trk[s].pos, E.jets[1].rb.pos)); sv += v3len(v3sub(E.fcc[0].trk[s].vel, E.jets[1].rb.vel)); n++; }
    CHECK(se / n > 200.0 && se / n < 2000.0, "position noise: mean error %.0f m at 25 km with 20 m/km", se / n);
    CHECK(sv / n > 5.0 && sv / n < 60.0, "velocity noise: mean error %.1f m/s", sv / n);
    setup(11u); E.noise.wind_err = 6.0f; E.noise.mass_err = 0.1f; viper_fcc_reset(&E, 0);
    CHECK(fabsf(E.fcc[0].wind_err_x) + fabsf(E.fcc[0].wind_err_y) > 0.5f && fabsf(E.fcc[0].mass_err) > 0.001f, "wind estimate error (%.1f, %.1f) m/s, mass error %.1f%%", E.fcc[0].wind_err_x, E.fcc[0].wind_err_y, 100 * E.fcc[0].mass_err);
    for (int lat = 1; lat <= 2; lat++) {
        setup(11u); E.noise.latency = (uint8_t)lat;
        viper_fcc_reset(&E, 0); viper_fcc_update(&E, 0, 0.1f);
        Vec3 hist[4];
        for (int k = 0; k < 4; k++) { E.jets[1].rb.pos.y += 100.0f; viper_fcc_update(&E, 0, 0.1f); hist[k] = E.jets[1].rb.pos; }
        s = viper_fcc_slot_of(&E, 0, 1);
        float d = v3len(v3sub(E.fcc[0].trk[s].pos, hist[3 - lat]));
        CHECK(d < 1.0f, "latency %d tick(s): measurement is %d ticks old (residual %.2f m)", lat, lat, d);
    }
    setup(11u); E.noise.gimbal_drop = 1.0f;
    {   /* put the bandit near the gimbal edge: 55 deg off the nose */
        E.jets[1].rb.pos = v3(25000.0f * cosf(0.96f), 25000.0f * sinf(0.96f), -7000.0f); E.jets[1].rb.vel = v3(-250.0f, -100.0f, 0.0f);
        viper_sensors_update(&E); viper_fcc_update(&E, 0, 0.1f); s = viper_fcc_slot_of(&E, 0, 1);
        CHECK(s >= 0 && E.fcc[0].trk[s].source != SRC_RADAR, "gimbal-edge dropout: radar track lost (source %d)", s >= 0 ? E.fcc[0].trk[s].source : -1);
    }

    printf("[slot stability]\n");
    setup(12u);
    s = viper_fcc_slot_of(&E, 0, 1);
    int stable = 1;
    for (int k = 0; k < 100; k++) { idle_action(ACT); viper_env_step(&E); if (TERM[0] || TRUNC[0]) break; int s2 = viper_fcc_slot_of(&E, 0, 1); if (s2 >= 0 && s2 != s) stable = 0; }
    CHECK(stable, "a track keeps its slot for its whole life");

    printf("[masks and fire control]\n");
    for (int hz = 5; hz <= 10; hz += 5) {
        setup(13u); E.substeps = (uint8_t)(hz == 5 ? 20 : 10); E.crank_refs = 1;
        E.jets[1].rb.pos = v3(18000.0f, 0.0f, -7000.0f); viper_sensors_update(&E); viper_sensors_update(&E); viper_sensors_update(&E); viper_fcc_update(&E, 0, 0.1f); viper_fcc_update(&E, 1, 0.1f);
        s = viper_fcc_slot_of(&E, 0, 1);
        viper_fcc_masks(&E, 0, 0, MASK);
        CHECK(MASK[VM_TGT + s] && MASK[VM_WPN + s * VIPER_N_WPN + VWPN_AAM], "%d Hz: radar AAM legal on the bandit", hz);
        CHECK(!MASK[VM_WPN + s * VIPER_N_WPN + VWPN_HARM] && !MASK[VM_WPN + s * VIPER_N_WPN + VWPN_BOMB], "%d Hz: HARM / bomb illegal on an air target", hz);
        CHECK(!MASK[VM_WPN + VIPER_NONE_SLOT * VIPER_N_WPN + VWPN_AAM], "%d Hz: no weapon on the NONE target", hz);
        idle_action(ACT); ACT[A_TGT] = s; ACT[A_WPN] = VWPN_AAM; ACT[A_REF] = REF_TARGET_LOS;
        float t_launch = -1.0f; int before = E.jets[0].n_amraam; float t0_ = E.time_s;
        viper_env_apply_action(&E, 0, ACT, 0);
        for (int k = 0; k < 10; k++) { viper_env_tick(&E); if (t_launch < 0 && E.jets[0].n_amraam < before) t_launch = E.time_s - t0_ - 0.1f + 0.1f; if (hz == 10 || k % 2 == 1) viper_env_apply_action(&E, 0, ACT, 0); }
        CHECK(t_launch >= 0.39f && t_launch <= 0.51f, "%d Hz: launch after %.2f s of dwell (0.4 s sim time)", hz, t_launch);
        CHECK(E.jets[0].n_amraam == before - 1, "%d Hz: held request fires exactly one round (duplicate masked)", hz);
        CHECK(E.fcc[0].fire_state == FS_SUPPORT && E.fcc[0].support_required, "%d Hz: SUPPORT with support_required, time to active %.1f s", hz, E.fcc[0].time_to_active);
        viper_fcc_masks(&E, 0, 0, MASK);
        CHECK(!MASK[VM_WPN + s * VIPER_N_WPN + VWPN_AAM] && MASK[VM_REF + s * VIPER_N_REF + REF_CRANK_L], "%d Hz: AAM masked while one is guiding; crank available", hz);
    }
    setup(14u);
    E.jets[1].rb.pos = v3(18000.0f, 0.0f, -7000.0f); viper_sensors_update(&E); viper_sensors_update(&E); viper_sensors_update(&E); viper_fcc_update(&E, 0, 0.1f);
    s = viper_fcc_slot_of(&E, 0, 1);
    idle_action(ACT); ACT[A_TGT] = s; ACT[A_WPN] = VWPN_AAM; viper_env_apply_action(&E, 0, ACT, 0); viper_env_tick(&E); viper_env_tick(&E);
    CHECK(E.fcc[0].fire_state == FS_DWELL && E.fcc[0].dwell_t > 0.1f, "dwell progresses (%.2f s)", E.fcc[0].dwell_t);
    ACT[A_WPN] = VWPN_NONE; viper_env_apply_action(&E, 0, ACT, 0); for (int k = 0; k < 6; k++) viper_env_tick(&E);
    CHECK(E.fcc[0].fire_state == FS_IDLE && E.jets[0].n_amraam == 4, "wpn=NONE cancels before launch");
    ACT[A_WPN] = VWPN_AAM; viper_env_apply_action(&E, 0, ACT, 0); viper_env_tick(&E);
    E.jets[1].rb.pos = v3(-18000.0f, 0.0f, -7000.0f); viper_sensors_update(&E); viper_sensors_update(&E); viper_sensors_update(&E); viper_fcc_update(&E, 0, 0.1f);
    for (int k = 0; k < 6; k++) viper_env_tick(&E);
    CHECK(E.fcc[0].fire_state == FS_IDLE && E.jets[0].n_amraam == 4, "lock loss during dwell aborts");
    setup(15u); E.agent[0].intent.roe = 0; viper_fcc_update(&E, 0, 0.1f); s = viper_fcc_slot_of(&E, 0, 1); viper_fcc_masks(&E, 0, 0, MASK);
    CHECK(!MASK[VM_WPN + s * VIPER_N_WPN + VWPN_AAM], "weapons HOLD masks every release");
    E.jets[0].cm_charges = 0; viper_fcc_masks(&E, 0, 0, MASK);
    CHECK(MASK[VM_CM + VCM_NONE] && !MASK[VM_CM + VCM_BOTH], "no countermeasure charges masks the programs");
    idle_action(ACT); ACT[A_TGT] = 5; ACT[A_REF] = REF_ILS; E.fcc[0].ils_valid = 0;
    viper_env_apply_action(&E, 0, ACT, 0);
    CHECK(E.fpec[0].cmd.ref == REF_OWN_VEL && E.fpec[0].fallback, "illegal reference falls back to OWN_VEL with the flag raised");
    printf("FCC: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}

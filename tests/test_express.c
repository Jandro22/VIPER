/* test_express.c - Sprint 1 gate e: expressiveness THROUGH THE DISCRETE INTERFACE, A/B of the two deflection frames, and the
 * CRANK-reference redundancy check.  A frame-agnostic script picks, each 5 Hz brain tick, the (reference, d_az, d_el, g,
 * speed, floor) bins that best express a desired flight-path direction; success is judged on the flown trajectory against a
 * raw-stick reference flown through the same frozen FLCS (vertical-plane manoeuvres) or a geometric tolerance. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fpec.h"
#include "viper_fcc.h"
#include "viper_dlz_lut.h"

#define D2R 0.017453293f
#define R2D 57.29578f

static ViperEnv E;
static unsigned g_seed = 0;          /* episode-seed offset (argv[1]) for confirmation runs */
static float OBS[VIPER_OBS_DIM], REW[1]; static unsigned char MASK[VIPER_MASK_DIM], TERM[1], TRUNC[1]; static int32_t ACT[VIPER_ACT_BRANCHES];

static void world(int frame, float alt, float V, float bandit_x, float bandit_y) {
    memset(&E, 0, sizeof(E));
    E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
    viper_env_init(&E, 31u, 1, SCEN_BVR, 2);
    E.dr_scale = 0.0f; viper_env_reset(&E); E.frame_cfg = (uint8_t)frame; E.max_ticks = 100000; E.crank_refs = 1;
    JetState* a = &E.jets[0]; JetState* b = &E.jets[1];
    viper_jet_spawn_air(a, 0, 0, alt, 0.0f, V);
    viper_jet_spawn_air(b, bandit_x, bandit_y, alt, 3.14159f, 200.0f);
    a->team = 0; b->team = 1; a->health = b->health = 1.0f; a->alive = b->alive = 1; a->radar_on = 1; b->radar_on = 0;
    a->n_amraam = 4; a->n_aim9 = 2; b->n_amraam = 0; b->n_aim9 = 0; b->gun_rounds = 0; a->target = b->target = ENT_NONE;
    viper_sensors_update(&E); viper_sensors_update(&E); viper_sensors_update(&E);
    for (int i = 0; i < 2; i++) { viper_fcc_reset(&E, i); viper_fpec_reset(&E.fpec[i], &E.jets[i]); }
    viper_fcc_update(&E, 0, 0.1f); viper_fcc_update(&E, 1, 0.1f);
}

static Vec3 vhat(void) { const JetState* j = &E.jets[0]; return v3scale(j->rb.vel, 1.0f / (v3len(j->rb.vel) + 1e-3f)); }
static Vec3 heading_dir(float h, float g) { return v3(cosf(h) * cosf(g), sinf(h) * cosf(g), -sinf(g)); }

/* best deflection bins for a desired direction about a reference direction, in the environment's frame */
static void express(int slot, int ref, Vec3 want, int gfrac, int speed, int floor_) {
    FpecRef r; memset(&r, 0, sizeof(r));
    Vec3 base = vhat();
    if (ref != REF_OWN_VEL) { viper_fcc_ref(&E, 0, ref, slot, &r); if (r.valid) base = r.r; else ref = REF_OWN_VEL; }
    Vec3 lift = viper_lift_axis(&E.jets[0], vhat());
    int ba = VIPER_DAZ_ZERO, be = VIPER_DEL_ZERO; float bd = -2.0f;
    for (int a = 0; a < VIPER_N_DAZ; a++) for (int el = 0; el < VIPER_N_DEL; el++) {
        Vec3 d = viper_deflect(base, lift, viper_daz_rad(a), viper_del_rad(el), E.frame_cfg, 0);
        float c = v3dot(d, want) - 1e-5f * (fabsf((float)(a - VIPER_DAZ_ZERO)) + fabsf((float)(el - VIPER_DEL_ZERO)));
        if (c > bd) { bd = c; ba = a; be = el; }
    }
    memset(ACT, 0, sizeof(ACT));
    ACT[A_TGT] = slot; ACT[A_REF] = ref; ACT[A_DAZ] = ba; ACT[A_DEL] = be; ACT[A_GFRAC] = gfrac; ACT[A_SPEED] = speed; ACT[A_FLOOR] = floor_;
    viper_env_apply_action(&E, 0, ACT, 0);
}
static void brain_tick(void) { viper_env_tick(&E); viper_env_tick(&E); }

typedef struct { int pass; float err; char note[160]; } Res;

/* ---- vertical-plane manoeuvres: raw-stick reference versus the discrete interface ---- */
enum { V_IMMEL = 0, V_SPLIT, V_LOOP };
static void raw_vertical(int kind, float* dh, float* t) {
    ViperWorld w; viper_world_default(&w);
    JetState j; viper_jet_spawn_air(&j, 0, 0, 5000.0f, 0.0f, kind == V_SPLIT ? 200.0f : 300.0f);
    float theta = 0.0f; Vec3 prev = v3(1, 0, 0); int phase = kind == V_SPLIT ? 0 : 1;
    for (int k = 0; k < 6000; k++) {
        ViperCmd c; viper_cmd_neutral(&c); c.throttle = 1.0f; c.ab = 1.0f;
        if (kind == V_SPLIT && phase == 0) { c.roll = vclampf(4.0f * (3.14159f - fabsf(j.roll)), 0.0f, 3.0f); if (fabsf(j.roll) > 170.0f * D2R) phase = 1; }
        else if (phase == 1) c.pitch = 6.0f;
        else { c.roll = vclampf(-3.0f * j.roll, -3.0f, 3.0f); }
        viper_jet_step(&j, &c, &w, VIPER_PHYS_DT);
        Vec3 v = v3scale(j.rb.vel, 1.0f / v3len(j.rb.vel));
        if (phase == 1) theta += acosf(vclampf(v3dot(v, prev), -1.0f, 1.0f));
        prev = v;
        if (kind != V_LOOP && phase == 1 && theta > 177.0f * D2R) phase = 2;
        if (kind != V_LOOP && phase == 2 && fabsf(j.roll) < 10.0f * D2R) { *dh = -j.rb.pos.z - 5000.0f; *t = k * 0.01f; return; }
        if (kind == V_LOOP && theta > 355.0f * D2R) { *dh = -j.rb.pos.z - 5000.0f; *t = k * 0.01f; return; }
    }
    *dh = 0; *t = 60.0f;
}

static Res vertical(int frame, int kind) {
    float rdh, rt; raw_vertical(kind, &rdh, &rt);
    world(frame, 5000.0f, kind == V_SPLIT ? 200.0f : 300.0f, 60000.0f, 0.0f);
    float theta = 0.0f; Vec3 prev = vhat(); int done = 0; float t = 0, top = 0, bot = 1e9f;
    float sgn = kind == V_SPLIT ? -1.0f : 1.0f;
    for (int k = 0; k < 300; k++) {
        const JetState* j = &E.jets[0];
        Vec3 v = vhat();
        if (!done && (kind == V_LOOP ? theta < 355.0f * D2R : theta < 170.0f * D2R)) {
            /* the wanted direction lies 45 deg ahead in the vertical (x, z) plane */
            float cur = atan2f(-v.z, v.x);
            float ang = cur + sgn * 45.0f * D2R;
            express(VIPER_NONE_SLOT, REF_OWN_VEL, v3(cosf(ang), 0.0f, -sinf(ang)), kind == V_SPLIT ? 3 : 2, SPD_MAXAB, 0);
        } else {
            if (kind == V_LOOP) { done = 1; break; }
            done = 1;
            express(VIPER_NONE_SLOT, REF_OWN_VEL, heading_dir(3.14159f, 0.0f), 2, SPD_MAXAB, 0);
            if (fabsf(j->roll) < 15.0f * D2R && v.x < -0.9f) break;
        }
        brain_tick();
        Vec3 v2 = vhat(); theta += done ? 0.0f : acosf(vclampf(v3dot(v2, v), -1.0f, 1.0f)); t += 0.2f;
        float h = -E.jets[0].rb.pos.z; if (h > top) top = h; if (h < bot) bot = h;
        if (!E.jets[0].alive) break;
        (void)prev;
    }
    const JetState* j = &E.jets[0];
    float dh = -j->rb.pos.z - 5000.0f;
    Vec3 v = vhat();
    Res r; r.pass = 0; r.err = 0;
    float herr = kind == V_LOOP ? acosf(vclampf(v.x, -1.0f, 1.0f)) * R2D : acosf(vclampf(-v.x, -1.0f, 1.0f)) * R2D;
    float tol_h = fmaxf(0.35f * fabsf(rdh), 400.0f);
    int ok = j->alive && herr < 25.0f && fabsf(dh - rdh) < tol_h && t < 1.5f * rt + 2.0f;
    if (kind != V_LOOP) ok = ok && fabsf(j->roll) < 25.0f * D2R;
    r.pass = ok; r.err = herr / 25.0f + fabsf(dh - rdh) / tol_h + fmaxf(t - rt, 0.0f) / rt;
    snprintf(r.note, sizeof(r.note), "height change %+.0f m (raw %+.0f), time %.1f s (raw %.1f), heading error %.0f deg", dh, rdh, t, rt, herr);
    return r;
}

/* ---- tracking manoeuvres against a bandit ---- */
static float horiz_off(void) {                      /* heading of the ground track relative to the LOS, deg (+ = right of target) */
    const JetState* j = &E.jets[0];
    Vec3 d = v3sub(E.jets[1].rb.pos, j->rb.pos);
    float a = atan2f(j->rb.vel.y, j->rb.vel.x) - atan2f(d.y, d.x);
    return atan2f(sinf(a), cosf(a)) * R2D;
}

static Res crank(int frame, int use_crank_ref, float side) {
    world(frame, 8000.0f, 300.0f, 45000.0f, 0.0f);
    int s = viper_fcc_slot_of(&E, 0, 1);
    memset(ACT, 0, sizeof(ACT)); ACT[A_TGT] = s; ACT[A_WPN] = VWPN_AAM; ACT[A_REF] = REF_TARGET_LOS; ACT[A_DAZ] = VIPER_DAZ_ZERO; ACT[A_DEL] = VIPER_DEL_ZERO; ACT[A_GFRAC] = 2; ACT[A_SPEED] = SPD_440; ACT[A_FLOOR] = 1;
    for (int k = 0; k < 4; k++) { viper_env_apply_action(&E, 0, ACT, 0); brain_tick(); }
    float err = 0, lock = 0, mean = 0, alt = 0; int n = 0;
    for (int k = 0; k < 100; k++) {
        Vec3 d = v3sub(E.jets[1].rb.pos, E.jets[0].rb.pos);
        float brg = atan2f(d.y, d.x);
        if (use_crank_ref && E.fcc[0].own_msl_n > 0) { express(s, side > 0 ? REF_CRANK_R : REF_CRANK_L, heading_dir(brg + side * 50.0f * D2R, 0.0f), 2, SPD_440, 1); }
        else express(s, REF_TARGET_LOS, heading_dir(brg + side * 40.0f * D2R, 0.0f), 2, SPD_440, 1);
        brain_tick();
        if (k >= 30 && k < 90) {
            float o = horiz_off(), want = side * ((use_crank_ref && E.fcc[0].own_msl_n > 0) ? 50.0f : 40.0f);
            err += fabsf(o - want); mean += o; n++;
            Vec3 b = qrot_inv(E.jets[0].rb.q, v3sub(E.jets[1].rb.pos, E.jets[0].rb.pos));
            lock += atan2f(sqrtf(b.y * b.y + b.z * b.z), b.x) < 60.0f * D2R;
            alt += fabsf(-E.jets[0].rb.pos.z - 8000.0f);
        }
    }
    Res r; err /= n; mean /= n; lock /= n; alt /= n;
    r.pass = err < 8.0f && lock > 0.95f && alt < 700.0f; r.err = err / 8.0f;
    snprintf(r.note, sizeof(r.note), "mean off-LOS %+.1f deg, mean error %.1f deg, inside the gimbal %.0f%% of the time, altitude error %.0f m", mean, err, 100 * lock, alt);
    return r;
}

static Res notch(int frame, float side) {
    world(frame, 6000.0f, 280.0f, 30000.0f, 2000.0f);
    int s = viper_fcc_slot_of(&E, 0, 1);
    float t_in = -1, hold = 0; int n = 0;
    for (int k = 0; k < 100; k++) {
        Vec3 d = v3sub(E.jets[1].rb.pos, E.jets[0].rb.pos);
        express(s, side > 0 ? REF_NOTCH_R : REF_NOTCH_L, E.fcc[0].trk[s].code >= 0 && v3len(E.fcc[0].trk[s].notch_l) > 0.5f ? (side > 0 ? E.fcc[0].trk[s].notch_r : E.fcc[0].trk[s].notch_l) : heading_dir(atan2f(d.y, d.x) + side * 1.5708f, -0.14f), 3, SPD_540, 1);
        brain_tick();
        float o = fabsf(fabsf(horiz_off()) - 90.0f);
        if (t_in < 0 && o < 15.0f) t_in = (k + 1) * 0.2f;
        if (k >= 50) { hold += o < 22.0f; n++; }
    }
    Res r; hold /= n;
    r.pass = t_in > 0 && t_in < 8.0f && hold > 0.9f; r.err = (t_in > 0 ? t_in / 8.0f : 2.0f) + (1.0f - hold);
    snprintf(r.note, sizeof(r.note), "on the beam after %.1f s, held %.0f%% of the second half", t_in, 100 * hold);
    return r;
}

static Res yoyo(int frame, float vert) {
    world(frame, 6000.0f, 260.0f, 4000.0f, 5000.0f);
    int s = viper_fcc_slot_of(&E, 0, 1);
    float gmax = 0, off0 = fabsf(horiz_off()), v0 = E.jets[0].V, vext = v0, gend = 90.0f;
    for (int k = 0; k < 60; k++) {
        Vec3 d = v3sub(E.jets[1].rb.pos, E.jets[0].rb.pos);
        float brg = atan2f(d.y, d.x), el = atan2f(-d.z, sqrtf(d.x * d.x + d.y * d.y));
        float g = k < 20 ? vert * 28.0f * D2R : el;
        express(s, REF_LEAD, heading_dir(brg, g), 3, SPD_440, 1);
        brain_tick();
        Vec3 v = vhat(); float gam = asinf(vclampf(-v.z, -1.0f, 1.0f)) * R2D;
        if (gam * vert > gmax) gmax = gam * vert;
        if (k == 20) vext = E.jets[0].V;
        if (k >= 35 && fabsf(horiz_off()) < 20.0f) { gend = fabsf(gam - atan2f(-d.z, sqrtf(d.x * d.x + d.y * d.y)) * R2D); break; }
    }
    float turned = off0 - fabsf(horiz_off());
    Res r;
    r.pass = gmax > 15.0f && turned > 30.0f && gend < 20.0f && (vert > 0 ? vext < v0 + 25.0f : vext > v0 - 25.0f) && E.jets[0].alive;
    r.err = fmaxf(0.0f, (25.0f - gmax) / 25.0f) + gend / 90.0f;
    snprintf(r.note, sizeof(r.note), "peak %s path angle %.0f deg, angle-off reduced %.0f deg, rejoin path error %.0f deg, speed %.0f -> %.0f m/s", vert > 0 ? "climb" : "dive", gmax, turned, gend, v0, vext);
    return r;
}

/* ---- CCIP pass and valley ingress on procedural terrain, flown through whole episodes ---- */
static Res ccip_pass(int frame) {
    int hits = 0, n = 40; double err = 0; int ne = 0;
    for (int k = 0; k < n; k++) {
        memset(&E, 0, sizeof(E));
        E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
        viper_env_init(&E, 500u + k, 1, SCEN_CAS, 2);
        E.frame_cfg = (uint8_t)frame; E.dr_scale = (k & 1) ? 1.0f : 0.0f; E.next_episode_seed = 600000u + g_seed + 7919u * k; E.next_episode_level = 2; viper_env_reset(&E); viper_env_write_obs(&E);
        for (int s = 0; s < 4000; s++) { viper_tactician(OBS, MASK, 0, ACT); viper_env_step(&E); if (TERM[0] || TRUNC[0]) break; }
        hits += E.last_episode_success;
        if (E.last_metrics[VM_CCIP_ERR] >= 0) { err += E.last_metrics[VM_CCIP_ERR]; ne++; }
    }
    Res r; float m = ne ? (float)(err / ne) : 999.0f;
    r.pass = m < 20.0f && hits >= (int)(0.85f * n); r.err = m / 20.0f + (1.0f - (float)hits / n);
    snprintf(r.note, sizeof(r.note), "mean release miss %.1f m, mission success %d/%d", m, hits, n);
    return r;
}

static Res valley(int frame) {
    int n = 24, alive = 0; double agl = 0, masked = 0, masked_hi = 0; long cnt = 0; double gcas = 0, prog = 0;
    for (int k = 0; k < n; k++) {
        memset(&E, 0, sizeof(E));
        E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
        viper_env_init(&E, 900u + k, 1, SCEN_SEAD, 2);
        E.frame_cfg = (uint8_t)frame; E.dr_scale = 1.0f; E.next_episode_seed = 700000u + g_seed + 7919u * k; E.next_episode_level = 2; viper_env_reset(&E);
        for (int s = 0; s < VIPER_MAX_SAMS; s++) E.sams[s].missiles = 0;
        JetState* j = &E.jets[0];
        Vec3 threat = E.sams[0].pos; threat.z -= 12.0f;
        Vec3 d0 = v3sub(threat, j->rb.pos);
        float hdg = atan2f(d0.y, d0.x), x = j->rb.pos.x, y = j->rb.pos.y;
        viper_jet_spawn_air(j, x, y, viper_ground_height(&E.world, x, y) + 600.0f, hdg, 250.0f);
        j->team = 0; j->health = 1; j->alive = 1; j->radar_on = 1; j->cm_charges = 30;
        viper_jet_refresh(j, &E.world); viper_flcs_prime(j); viper_fpec_reset(&E.fpec[0], j); viper_fcc_reset(&E, 0); viper_sensors_update(&E); viper_fcc_update(&E, 0, 0.1f);
        float r0 = sqrtf(d0.x * d0.x + d0.y * d0.y);
        for (int s = 0; s < 300; s++) {
            Vec3 d = v3sub(threat, j->rb.pos); float rr = sqrtf(d.x * d.x + d.y * d.y);
            if (rr < 8000.0f || !j->alive) break;
            /* steer to the lowest of five headings around the threat bearing; the floor filter holds the height */
            float brg = atan2f(d.y, d.x), best = 0; float bh = 1e9f;
            for (int o = -2; o <= 2; o++) {
                float h = brg + o * 20.0f * D2R, hm = 0;
                for (int q = 1; q <= 5; q++) hm = fmaxf(hm, viper_ground_height(&E.world, j->rb.pos.x + cosf(h) * q * 900.0f, j->rb.pos.y + sinf(h) * q * 900.0f));
                float c = hm + 120.0f * fabsf((float)o);
                if (c < bh) { bh = c; best = h; }
            }
            float gam = vclampf((420.0f - j->agl) * 0.0006f, -0.10f, 0.14f);
            express(VIPER_NONE_SLOT, REF_OWN_VEL, heading_dir(best, gam), 2, SPD_440, 1);
            brain_tick();
            agl += j->agl; cnt++;
            masked += !viper_los_clear(&E.world, j->rb.pos, threat);
            Vec3 hi = j->rb.pos; hi.z = -(viper_ground_height(&E.world, hi.x, hi.y) + 3000.0f);
            masked_hi += !viper_los_clear(&E.world, hi, threat);
        }
        alive += j->alive; gcas += E.m_gcas;
        Vec3 d = v3sub(threat, j->rb.pos); prog += 1.0 - sqrtf(d.x * d.x + d.y * d.y) / r0;
    }
    Res r; float ma = (float)(agl / cnt), mf = (float)(masked / cnt), mh = (float)(masked_hi / cnt);
    r.pass = alive >= n - 1 && ma < 600.0f && mf > mh + 0.10f; r.err = ma / 600.0f + (n - alive) / (float)n;
    snprintf(r.note, sizeof(r.note), "mean AGL %.0f m, masked %.0f%% (3 km AGL reference %.0f%%), survived %d/%d, progress %.0f%%, GCAS %.1f/run", ma, 100 * mf, 100 * mh, alive, n, 100 * prog / n, gcas / n);
    return r;
}

int main(int argc, char** argv) {
    if (argc > 1) g_seed = (unsigned)strtoul(argv[1], 0, 10);
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    viper_terrain_pool_init();
    static const char* NAME[] = { "CCIP pass", "40 deg crank (TARGET_LOS +-40)", "crank (CRANK refs, 50 deg)", "notch", "high yo-yo", "low yo-yo", "Immelmann", "Split-S", "full loop", "valley-masked ingress" };
    int npass[2] = { 0, 0 }; float errsum[2] = { 0, 0 }; int crank_los_ok[2] = { 0, 0 };
    for (int frame = 0; frame < 2; frame++) {
        printf("[frame %s]\n", frame ? "HORIZON_BLEND" : "LIFT");
        for (int m = 0; m < 10; m++) {
            Res r;
            if (m == 0) r = ccip_pass(frame);
            else if (m == 1 || m == 2) {
                Res a = crank(frame, m == 2, 1.0f), b = crank(frame, m == 2, -1.0f);
                r = a.pass && b.pass ? (a.err > b.err ? a : b) : (a.pass ? b : a);
                r.pass = a.pass && b.pass;
                if (m == 1) crank_los_ok[frame] = r.pass;
            } else if (m == 3) { Res a = notch(frame, 1.0f), b = notch(frame, -1.0f); r = a.pass ? b : a; r.pass = a.pass && b.pass; }
            else if (m == 4) r = yoyo(frame, 1.0f);
            else if (m == 5) r = yoyo(frame, -1.0f);
            else if (m == 6) r = vertical(frame, V_IMMEL);
            else if (m == 7) r = vertical(frame, V_SPLIT);
            else if (m == 8) r = vertical(frame, V_LOOP);
            else r = valley(frame);
            printf("  %-32s %s  %s\n", NAME[m], r.pass ? "PASS" : "FAIL", r.note);
            if (m != 2) { npass[frame] += r.pass; errsum[frame] += fminf(r.err, 4.0f); }
        }
    }
    int win = npass[1] > npass[0] || (npass[1] == npass[0] && errsum[1] <= errsum[0]) ? 1 : 0;
    printf("frame A/B (9 required manoeuvres): LIFT %d/9 (error sum %.2f), HORIZON_BLEND %d/9 (error sum %.2f) -> winner %s\n",
           npass[0], errsum[0], npass[1], errsum[1], win ? "HORIZON_BLEND" : "LIFT");
    printf("CRANK_L/R redundancy: TARGET_LOS +-40 deg holds the crank within tolerance and inside the gimbal: %s -> CRANK refs %s\n",
           crank_los_ok[win] ? "yes" : "no", crank_los_ok[win] ? "REDUNDANT (could be dropped)" : "NOT redundant (keep)");
    printf("expressiveness: %s\n", npass[win] == 9 ? "PASS" : "FAIL");
    return npass[win] == 9 ? 0 : 1;
}

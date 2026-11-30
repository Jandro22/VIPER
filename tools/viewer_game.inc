/* viewer_game.inc - included by viper_viewer.c: the 1v1 neural-AI dogfight showcase.
 *   states: MENU (live AI-vs-AI cinematic behind the menu) -> COUNTDOWN (3 s, weapons held) -> PLAYING <-> PAUSED -> DEBRIEF;
 *   modes: WVR dogfight (13 km bracket entry, Fox-2 + guns), BVR to merge (32 km, full loadout), Ace Gauntlet (three named
 *   aces one after another, repair between waves), 2v2 Furball (player and a neural wingman against two bandits);
 *   difficulty: ROOKIE = scripted red, VETERAN = the brain with 3 decisions (0.6 s) of reaction latency, ACE = the brain;
 *   spectate: brain vs brain (or vs script) with Blue / Red / orbit cameras and the live brain telemetry panel.
 * The circling fix: when two AI jets lock into a level turning circle with nobody able to shoot, the one that has turned
 * longest breaks into the vertical and comes back down on the other (see stalemate_breaker). */
#include <stdlib.h>
#include "viper_mouseaim.h"
#include "viper_sim.h"
#include "viper_fcc.h"
#include "viper_fpec.h"
#include "viper_dynamics.h"

#ifndef WVR_AIM9
#define WVR_AIM9 4      /* showcase loadout: four Fox-2s so knife fights end in a kill, not a time limit */
#endif
enum { ST_MENU = 0, ST_COUNTDOWN, ST_PLAYING, ST_PAUSED, ST_DEBRIEF, ST_KILLCAM, ST_REPLAY };
static void replay_reset(void);
static void replay_open(int end);
static void replay_decision(int jet, const ViperNetTrace* trace);
enum { MODE_WVR = 0, MODE_BVR, MODE_GAUNTLET, MODE_FURBALL, MODE_COUNT };
enum { DIFF_ROOKIE = 0, DIFF_VETERAN, DIFF_ACE };
static const char* MODE_NAMES[MODE_COUNT] = { "WVR DOGFIGHT", "BVR TO MERGE", "ACE GAUNTLET", "2V2 FURBALL" };
static const char* DIFF_NAMES[3] = { "ROOKIE", "VETERAN", "VIPER NEURAL ACE" };
/* the gauntlet ladder: one new opponent per wave */
static const struct { const char* name; const char* tag; int brain, latency, aim9; uint8_t livery; } ACES[3] = {
    { "KESTREL-1",  "SCRIPTED ROOKIE",        0, 0, 2,        LIV_KESTREL },
    { "VANGUARD-1", "VETERAN / 0.6 S REACTION", 1, 3, WVR_AIM9, LIV_SPLINTER },
    { "SOL-1",      "NEURAL ACE",             1, 0, WVR_AIM9, LIV_BOSS },
};
#define WAVE_CLEAR_S 4.5f

static int g_state = ST_MENU, g_mode = MODE_WVR, g_diff = DIFF_ACE, g_spectate = 0, g_spec_red_script = 0, g_menu_page = 0;
static int g_debug = 0, g_tele = 0, g_tele_user_override = 0, g_invert = 0, g_spec_cam = 0, g_zoom;
static int g_player_cam, g_rack_ir, g_rack_radar;
static int g_radio_enabled = 1;
static int g_seeker_state, g_seeker_target = -1;
static int g_seeker_weapon = -1;
static float g_seeker_dwell, g_hit_until;
static int g_hit_flash;
static unsigned int g_hit_serial;
static float g_sens = 1.0f, g_fov = 62.0f, g_count = 0.0f, g_match_t = 0.0f, g_end_t = -1.0f, g_cur_fov = 62.0f;
static const char* g_result = NULL;
static char g_cause[64];
static int g_shots, g_hits, g_quit;
static int g_msl_fired, g_splashes, g_rank = -1, g_new_best;
static float g_peak_g, g_gun_fired_t = -99.0f, g_gun_t[VIPER_MAX_JETS];
static float g_closest_merge, aftermath_t;
static int aftermath_valid, aftermath_wreck = -1;
static int g_wave = 1; static float g_wave_wait;
static char g_banner[96], g_banner_sub[96]; static float g_banner_t, g_banner_life; static Color g_banner_col;
static int g_friendly_collisions; static float g_min_friendly_sep = 1e30f;
static int g_force_kill = -1;                  /* tests only: shoot this jet down on the next step */
static float g_impact;                         /* 0..1: the player was just hit (red vignette, camera jolt) */
static void audio_player_hit(int fatal);
#define PLAYER_GUN_ROUNDS 2400                  /* the human's M61; AI jets keep 510, the load their pilot was trained on */
static int g_rack_gun = 510;
static int g_launches, g_envelope_faults; static float g_longest_ir;      /* launch audit against the shared envelope */

static void banner(const char* main_line, const char* sub_line, Color col, float life) {
    snprintf(g_banner, sizeof g_banner, "%s", main_line); snprintf(g_banner_sub, sizeof g_banner_sub, "%s", sub_line);
    g_banner_col = col; g_banner_t = 0; g_banner_life = life;
}

#include "viewer_profile.inc"
#include "viewer_radio.inc"
#include "viewer_mcam.inc"

/* ------------------------------------------------------------------ AI pilots */
typedef struct {
    ViperBrainPilot brain;
    ViperNetTrace trace[VIPER_MAX_JETS];
    uint8_t brainy[VIPER_MAX_JETS], latency[VIPER_MAX_JETS];
    int32_t hist[VIPER_MAX_JETS][4][VIPER_ACT_BRANCHES]; int hist_n[VIPER_MAX_JETS];
    int32_t last[VIPER_MAX_JETS][VIPER_ACT_BRANCHES];
    float yaw_prev[VIPER_MAX_JETS], turn_s[VIPER_MAX_JETS], brk[VIPER_MAX_JETS], cool[VIPER_MAX_JETS];
    int turn_sign[VIPER_MAX_JETS], gun_prev[VIPER_MAX_JETS], hold;
    float quiet_s;                                     /* seconds without a missile in the air or a gun burst */
} GamePilot;
static GamePilot gp;
static void graph_reset(void);
static void graph_reset_jet(int jet);
static float g_vol_master, g_vol_sfx; static void audio_reset(void);

static int opponent_of(int jet) {
    int best = -1; float bd = 1e30f;
    for (int i = 0; i < env.n_jets; i++) {
        if (!env.jets[i].alive || env.jets[i].team == env.jets[jet].team) continue;
        float d = v3len(v3sub(env.jets[i].rb.pos, env.jets[jet].rb.pos));
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}
/* the jet's radar target when it is a live enemy, else the nearest bandit */
static int target_of(int jet) {
    int t = env.jets[jet].target;
    if (t >= 0 && t < env.n_jets && env.jets[t].alive && env.jets[t].team != env.jets[jet].team) return t;
    return opponent_of(jet);
}
static int jets_alive(int team) {
    int n = 0;
    for (int i = 0; i < env.n_jets; i++) n += env.jets[i].alive && env.jets[i].team == team;
    return n;
}

/* Two equal pilots in a level turning fight can chase each other's tails forever: neither ever gets the nose on.  When an
 * AI jet has held one turn direction for 20 s inside 9 km with nobody shooting, it breaks the circle with a vertical
 * move (pull up at full afterburner, then pure pursuit back down onto the bandit).  One jet at a time, 25 s cooldown. */
static void stalemate_breaker(ViperEnv* e, int jet, int32_t* act) {
    const JetState* j = &e->jets[jet];
    float dt = (e->substeps ? e->substeps : 20) * VIPER_PHYS_DT;
    float hdg = atan2f(j->rb.vel.y, j->rb.vel.x), rate = atan2f(sinf(hdg - gp.yaw_prev[jet]), cosf(hdg - gp.yaw_prev[jet])) / dt;
    gp.yaw_prev[jet] = hdg;
    gp.cool[jet] = fmaxf(0.0f, gp.cool[jet] - dt);
    int opp = opponent_of(jet);
    float range = opp >= 0 ? v3len(v3sub(e->jets[opp].rb.pos, j->rb.pos)) : 1e9f;
    int sign = rate > 0.07f ? 1 : (rate < -0.07f ? -1 : 0);
    if (sign && sign == gp.turn_sign[jet] && range < 9000.0f && gp.quiet_s > 6.0f) gp.turn_s[jet] += dt;
    else gp.turn_s[jet] = fmaxf(0.0f, gp.turn_s[jet] - 2.0f * dt);
    if (sign) gp.turn_sign[jet] = sign;
    int someone_breaking = 0;
    for (int i = 0; i < VIPER_MAX_JETS; i++) someone_breaking |= gp.brk[i] > 0.0f;
    static int disabled = -1; if (disabled < 0) disabled = getenv("VIPER_NO_BREAK") != NULL;
    if (!disabled && gp.turn_s[jet] > 20.0f && gp.cool[jet] <= 0.0f && !someone_breaking) { gp.brk[jet] = 7.0f; gp.cool[jet] = 25.0f; gp.turn_s[jet] = 0.0f; }
    if (gp.brk[jet] > 0.0f) {
        gp.brk[jet] -= dt;
        act[A_GFRAC] = VIPER_N_GFRAC - 1; act[A_SPEED] = SPD_MAXAB;
        if (gp.brk[jet] > 3.5f) { act[A_REF] = REF_OWN_VEL; act[A_DAZ] = VIPER_DAZ_ZERO; act[A_DEL] = VIPER_N_DEL - 1; }   /* up into the vertical */
        else { act[A_REF] = REF_LEAD; act[A_DAZ] = VIPER_DAZ_ZERO; act[A_DEL] = VIPER_DEL_ZERO; }                           /* and back down on him */
    }
}

/* Formation safety on top of the core Auto-ACAS (which only reacts in the last second or so): an AI jet that is closing on a
 * friendly steers away from it, the higher one up and the lower one down.  It works through the same action heads the
 * pilot uses, so physics and the flight-control stack are untouched.  Returns 1 while it is steering. */
static int wingman_deconflict(ViperEnv* e, int jet, int32_t* act) {
    const JetState* j = &e->jets[jet];
    Vec3 vh = v3scale(j->rb.vel, 1.0f / fmaxf(v3len(j->rb.vel), 1.0f));
    int worst = -1; float urgency = 0; Vec3 miss_w = v3(0, 0, 0);
    for (int k = 0; k < e->n_jets; k++) {
        const JetState* o = &e->jets[k];
        if (k == jet || !o->alive || o->team != j->team) continue;
        Vec3 r = v3sub(o->rb.pos, j->rb.pos), dv = v3sub(o->rb.vel, j->rb.vel);
        float range = v3len(r);
        if (range > 1600.0f) continue;
        float t = vclampf(-v3dot(r, dv) / fmaxf(v3dot(dv, dv), 1.0f), 0.0f, 5.0f);
        Vec3 miss = v3add(r, v3scale(dv, t));
        float md = v3len(miss);
        if (!(range < 260.0f || (md < 260.0f && v3dot(r, dv) < 0))) continue;
        float u = (260.0f - fminf(md, range)) / 260.0f + (5.0f - t) / 5.0f + 0.01f;
        if (u > urgency) { urgency = u; worst = k; miss_w = miss; }
    }
    if (worst < 0) return 0;
    const JetState* o = &e->jets[worst];
    float dz = j->rb.pos.z - o->rb.pos.z;                                      /* NED: negative = we are higher */
    float vertical = dz < -5.0f ? 1.0f : dz > 5.0f ? -1.0f : (jet > worst ? 1.0f : -1.0f);
    if (vertical < 0 && j->agl < 900.0f) vertical = 1.0f;
    Vec3 away = v3scale(miss_w, -1.0f);
    away = v3sub(away, v3scale(vh, v3dot(away, vh)));
    if (v3len(away) < 8.0f) { Vec3 rt = v3(-vh.y, vh.x, 0); away = v3scale(rt, jet > worst ? 1.0f : -1.0f); }
    away = v3scale(away, 1.0f / fmaxf(v3len(away), 1e-3f));
    Vec3 want = v3add(vh, v3add(v3scale(away, 0.55f), v3(0, 0, -0.45f * vertical)));
    want = v3scale(want, 1.0f / fmaxf(v3len(want), 1e-3f));
    Vec3 right, up; float pole = 0;
    viper_frame_basis(vh, viper_lift_axis(j, vh), e->frame_cfg, &right, &up, &pole);
    float az = atan2f(v3dot(want, right), v3dot(want, vh)), el = asinf(vclampf(v3dot(want, up), -1.0f, 1.0f));
    int baz = 0, bel = 0; float da = 1e9f, de = 1e9f;
    for (int k = 0; k < VIPER_N_DAZ; k++) if (fabsf(viper_daz_rad(k) - az) < da) { da = fabsf(viper_daz_rad(k) - az); baz = k; }
    for (int k = 0; k < VIPER_N_DEL; k++) if (fabsf(viper_del_rad(k) - el) < de) { de = fabsf(viper_del_rad(k) - el); bel = k; }
    act[A_REF] = REF_OWN_VEL; act[A_DAZ] = baz; act[A_DEL] = bel; act[A_GFRAC] = VIPER_N_GFRAC - 1;
    return 1;
}

static void game_hook(ViperEnv* e, int jet, int32_t* act, void* user) {
    (void)user;
    if (gp.brainy[jet]) {
        ViperNetTrace* trace = g_state != ST_MENU ? &gp.trace[jet] : NULL;
        viper_brain_hook_traced(e, jet, act, &gp.brain, trace);
        if (g_state == ST_PLAYING && !g_result && trace && trace->hidden_count)
            replay_decision(jet,trace);
    } else viper_autopilot_action(e, jet, act);
    int L = gp.latency[jet];
    if (L > 0) {                                                       /* reaction latency: act on what it decided L ticks ago */
        int32_t now[VIPER_ACT_BRANCHES]; memcpy(now, act, sizeof(now));
        if (gp.hist_n[jet] < L) { memcpy(gp.hist[jet][gp.hist_n[jet]++], now, sizeof(now)); }
        else { memcpy(act, gp.hist[jet][0], sizeof(now)); memmove(gp.hist[jet][0], gp.hist[jet][1], sizeof(gp.hist[jet][0]) * (size_t)(L - 1)); memcpy(gp.hist[jet][L - 1], now, sizeof(now)); }
    }
    if (gp.brainy[jet]) stalemate_breaker(e, jet, act);
    wingman_deconflict(e, jet, act);
    if (gp.hold) {                                                     /* countdown: straight and level, weapons held */
        act[A_WPN] = 0; act[A_REF] = REF_OWN_VEL; act[A_DAZ] = VIPER_DAZ_ZERO; act[A_DEL] = VIPER_DEL_ZERO; act[A_SPEED] = SPD_440; act[A_CM] = 0;
    }
    memcpy(gp.last[jet], act, sizeof(gp.last[jet]));
}

/* ------------------------------------------------------------------ fair showcase spawns */
static void place_jet(int i, float x, float y, float alt, float hdg, int amraam, int aim9) {
    JetState* j = &env.jets[i];
    JetState old = *j;
    viper_jet_spawn_air(j, x, y, alt, hdg, 221.0f);                   /* 430 kt */
    j->team = old.team; j->cm_charges = old.cm_charges ? old.cm_charges : 30; j->radar_on = 1; j->health = 1.0f;
    j->weapon_range_mult = old.weapon_range_mult > 0 ? old.weapon_range_mult : 1.0f; j->weapon_pk_mult = old.weapon_pk_mult > 0 ? old.weapon_pk_mult : 1.0f;
    j->n_amraam = (int16_t)amraam; j->n_aim9 = (int16_t)aim9; j->n_harm = 0; j->n_bomb = 0;
    j->gun_rounds = (int16_t)(i == 0 && !g_spectate ? PLAYER_GUN_ROUNDS : 510);
    j->throttle_cmd = 0.9f; j->power = 0.9f;
    viper_jet_refresh(j, &env.world); viper_flcs_prime(j);
    viper_fpec_reset(&env.fpec[i], j); viper_fcc_reset(&env, i);
}

static void engage_intent(int i, int target) {
    if (target < 0) return;
    CommanderIntent* in = &env.agent[i].intent;
    in->mode = MODE_ENGAGE_AIR; in->roe = 1; in->override_ok = 1; in->aggr = 0.7f;
    in->wp = env.jets[target].rb.pos; in->des_alt = -env.jets[i].rb.pos.z; in->des_speed = 221;
}

/* clear a jet slot's pilot memory (new match, or a new ace taking over the slot) */
static void gp_reset_jet(int i) {
    gp.brain.tick[i] = 0; gp.brain.seen[i] = 0; memset(gp.brain.h[i], 0, sizeof gp.brain.h[i]);
    memset(&gp.trace[i], 0, sizeof gp.trace[i]); memset(gp.hist[i], 0, sizeof gp.hist[i]); memset(gp.last[i], 0, sizeof gp.last[i]);
    gp.hist_n[i] = 0; gp.yaw_prev[i] = gp.turn_s[i] = gp.brk[i] = gp.cool[i] = 0; gp.turn_sign[i] = 0;
    gp.gun_prev[i] = env.jets[i].gun_rounds;
}

static void assign_ace(int slot, int wave) {
    gp.brainy[slot] = (uint8_t)(nn && ACES[wave - 1].brain);
    gp.latency[slot] = (uint8_t)ACES[wave - 1].latency;
    snprintf(g_callsign[slot], sizeof g_callsign[slot], "%s", ACES[wave - 1].name);
    g_livery[slot] = ACES[wave - 1].livery;
}

static void duel_start(int mode, int diff, int spectate) {
    g_mode = mode; g_diff = diff; g_spectate = spectate;
    scen_idx = mode == MODE_BVR ? SCEN_BVR : SCEN_WVR; level = 2;
    seed++;
    use_nn = 0; red_nn = 0;
    int team_size = mode == MODE_FURBALL ? 2 : 1;
    g_sim_agents = team_size; sim_reset(); g_sim_agents = 1;
    showcase_terrain_apply();
    int red[2] = { -1, -1 }, n_red = 0;
    for (int i = team_size; i < env.n_jets; i++) {
        if (env.jets[i].team == 1 && n_red < team_size) red[n_red++] = i; else env.jets[i].alive = 0;
    }
    float sep = mode == MODE_BVR ? 32000.0f : 13000.0f;
    float x0 = env.jets[0].rb.pos.x, y0 = env.jets[0].rb.pos.y, hdg = (float)(seed % 360) * DEG2RAD;
    if (world_is_island()) { x0 = -0.5f * cosf(hdg) * sep; y0 = -0.5f * sinf(hdg) * sep; }   /* the merge is over the middle of the island */
    float top = 0.0f;                                                  /* clear the highest ground on the way */
    for (float t = -0.4f; t <= 1.4f; t += 0.02f) top = fmaxf(top, viper_ground_height(&env.world, x0 + cosf(hdg) * sep * t, y0 + sinf(hdg) * sep * t));
    float alt = fmaxf(4500.0f + (float)(seed % 1000), top + 1800.0f);
    /* bracket entry: both sides point 35-45 deg off the line of sight, to opposite sides, so neither starts in the
     * other's lock cone; the 3 s hold keeps seekers cold, and both must turn in to earn the first lock */
    float off = (35.0f + (float)(seed % 11)) * DEG2RAD * ((seed & 1) ? 1.0f : -1.0f);
    int am = mode == MODE_BVR ? 4 : 0;
    for (int side = 0; side < 2; side++) {
        float h = hdg + off + (side ? PI_F : 0.0f);
        float lx = x0 + (side ? cosf(hdg) * sep : 0.0f), ly = y0 + (side ? sinf(hdg) * sep : 0.0f);
        for (int k = 0; k < team_size; k++) {
            int i = side ? red[k] : k;
            if (i < 0) continue;
            /* second ship: 700 m abeam, 350 m in trail, 150 m high */
            float x = lx + k * (-sinf(h) * 700.0f - cosf(h) * 350.0f), y = ly + k * (cosf(h) * 700.0f - sinf(h) * 350.0f);
            place_jet(i, x, y, alt + k * 150.0f, h, am, mode == MODE_GAUNTLET && side ? ACES[0].aim9 : WVR_AIM9);
        }
    }
    for (int k = 0; k < team_size; k++) {
        if (red[k] < 0) continue;
        engage_intent(k, red[k]);
        engage_intent(red[k], k);
    }
    snapshot_prev();
    memset(&gp, 0, sizeof(gp));
    graph_reset();
    viper_brain_pilot_init(&gp.brain, nn);
    for (int i = 0; i < VIPER_MAX_JETS; i++) {
        int blue = env.jets[i].team == 0;
        gp.brainy[i] = (uint8_t)(nn && (blue ? spectate || i > 0 : (spectate ? !g_spec_red_script : diff != DIFF_ROOKIE)));
        gp.latency[i] = (uint8_t)((!blue && !spectate && diff == DIFF_VETERAN) ? 3 : 0);
        gp.gun_prev[i] = env.jets[i].gun_rounds;
        snprintf(g_callsign[i], sizeof g_callsign[i], "%s", i < team_size ? (i ? "VIPER-2" : "VIPER-1") : (i == red[1] ? "CRIMSON-2" : "CRIMSON-1"));
        g_livery[i] = (uint8_t)(i < team_size ? (i ? LIV_WING : LIV_VIPER) : LIV_CRIMSON);
        g_gun_t[i] = -99.0f;
    }
    g_wave = 1; g_wave_wait = 0;
    if (mode == MODE_GAUNTLET && red[0] >= 0) assign_ace(red[0], 1);
    gp.hold = 1;
    env.live_accum = 0; env.live_phase = 0; env.max_ticks = 100000000u;
    env.player_jet = spectate ? 255 : 0;
    viper_mouseaim_reset(&env.player_aim, &env.jets[0]); env.player_aim.enabled = !spectate;
    viper_set_ai_hook(&env, game_hook, &gp); viper_set_red_hook(&env, game_hook, &gp);
    fx_reset(); clear_trails();
    g_count = 3.0f; g_match_t = 0.0f; g_end_t = -1.0f; g_result = NULL; g_cause[0] = 0; g_shots = g_hits = 0; g_peak_g = 1.0f;
    g_msl_fired = 0; g_splashes = 0; g_rank = RANK_NONE; g_new_best = 0; g_banner_life = 0;
    g_state = ST_COUNTDOWN;
}

/* Gauntlet: the next ace arrives 12 km out, nose on, from the side of the map with the most room; the player is repaired
 * and rearmed in the same breath. */
static void gauntlet_spawn_wave(int wave) {
    const int r = 1;
    JetState* p = &env.jets[0];
    float cx = env.world.hm_x0 + 0.5f * (env.world.hm_n - 1) * env.world.hm_cell;
    float cy = env.world.hm_y0 + 0.5f * (env.world.hm_n - 1) * env.world.hm_cell;
    float dx = cx - p->rb.pos.x, dy = cy - p->rb.pos.y;
    float bearing = sqrtf(dx * dx + dy * dy) > 9000.0f ? atan2f(dy, dx) : atan2f(p->rb.vel.y, p->rb.vel.x);
    float sx = p->rb.pos.x + cosf(bearing) * 12000.0f, sy = p->rb.pos.y + sinf(bearing) * 12000.0f;
    float top = 0.0f;
    for (float t = 0.0f; t <= 1.0f; t += 0.02f)
        top = fmaxf(top, viper_ground_height(&env.world, p->rb.pos.x + (sx - p->rb.pos.x) * t, p->rb.pos.y + (sy - p->rb.pos.y) * t));
    float alt = vclampf(fmaxf(-p->rb.pos.z, top + 1800.0f), top + 1800.0f, fmaxf(top + 1800.0f, 7500.0f));
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) env.missiles[m].active = 0;
    g_wave = wave;
    env.jets[r].team = 1; env.jets[r].cm_charges = 30;
    place_jet(r, sx, sy, alt, bearing + PI_F + 0.5f * ((wave & 1) ? 1.0f : -1.0f), 0, ACES[wave - 1].aim9);
    gp_reset_jet(r); assign_ace(r, wave);
    graph_reset_jet(r);
    engage_intent(r, 0); engage_intent(0, r);
    env.agent[r].done = 0;
    p->health = 1.0f; p->n_aim9 = WVR_AIM9; p->gun_rounds = (int16_t)g_rack_gun; p->cm_charges = 30; p->wpn_cd = 0; p->fuel_kg = fmaxf(p->fuel_kg, 2200.0f);
    jtrail[r].n = jtrail[r].head = 0;
    snapshot_prev();
    char line[96];
    if (wave == 3) snprintf(line, sizeof line, "// WAVE 3/3 - BOSS INBOUND: %s //", ACES[2].name);
    else snprintf(line, sizeof line, "// WAVE %d/3 - INBOUND: %s //", wave, ACES[wave - 1].name);
    banner(line, TextFormat("%s   |   AMMO + HULL RESTORED", ACES[wave - 1].tag), wave == 3 ? RC_BOSS : RC_AWACS, 5.0f);
    radio_say("AWACS", RC_AWACS, RK_ENTRY, 1.0f, 4, wave == 3 ? "New contact: SOL-1. That is their ace." : TextFormat("New contact: %s, nose on, twelve kilometres.", ACES[wave - 1].name));
    if (wave == 3) radio_say("SOL-1", RC_BOSS, RK_TAUNT, 1.0f, 4, "Two down. Now show me what you have, Viper.");
}

/* missile interpolation: the simulator moves missiles at 20 Hz; the display draws them between the last two positions */
static Vec3 mi_prev[VIPER_MAX_MISSILES], mi_cur[VIPER_MAX_MISSILES]; static float mi_t[VIPER_MAX_MISSILES]; static uint8_t mi_act[VIPER_MAX_MISSILES];
static void missile_interp_reset(void) { memset(mi_act, 0, sizeof(mi_act)); memset(mi_t, 0, sizeof(mi_t)); for (int m = 0; m < VIPER_MAX_MISSILES; m++) g_mrender[m] = mi_prev[m] = mi_cur[m] = env.missiles[m].pos; g_mrender_on = 1; }
static void missile_interp_after_step(void) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (ms->active && !mi_act[m]) { mi_prev[m] = mi_cur[m] = ms->pos; mi_t[m] = 0.0f; }          /* fresh launch: never lerp from old data */
        else if (ms->active && (ms->pos.x != mi_cur[m].x || ms->pos.y != mi_cur[m].y || ms->pos.z != mi_cur[m].z)) { mi_prev[m] = mi_cur[m]; mi_cur[m] = ms->pos; mi_t[m] = 0.0f; }
        mi_act[m] = ms->active;
    }
}
static void missile_interp_frame(float dt) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        mi_t[m] += dt;
        float a = vclampf(mi_t[m] / 0.05f, 0.0f, 1.0f);
        g_mrender[m] = mi_act[m] ? v3add(mi_prev[m], v3scale(v3sub(mi_cur[m], mi_prev[m]), a)) : env.missiles[m].pos;
    }
}

/* Every way into a match (menu background, duel, spectate, restart, rematch, back to menu) goes through here: a full
 * simulator reset with fresh spawns, ammo and held weapons, and every display-side table (ribbons, particles, missile
 * interpolation, trails, camera smoothing) cleared.  The terrain mesh is rebuilt from the new world on the next frame. */
static Vector3 cam_dir, cam_upv;
static void viewer_reset_match(int mode, int diff, int spectate, int state) {
    replay_reset();
    terrain_dirty = 1;
    aftermath_valid = 0; aftermath_t = 0; aftermath_wreck = -1; g_impact = 0;
    g_closest_merge = INFINITY; g_gun_fired_t = -99.0f;
    radio_reset();
    mc_reset();
    g_seeker_state = 0; g_seeker_target = -1; g_seeker_weapon = -1; g_seeker_dwell = 0;
    g_hit_until = 0; g_hit_flash = 0;
    g_hit_serial = 0;
    g_zoom = 0;
    g_player_cam = 0;
    g_spec_cam = 0;
    if (!g_tele_user_override) g_tele = !!spectate;
    duel_start(mode, diff, spectate);
    g_rack_ir = env.jets[0].n_aim9;
    g_rack_radar = env.jets[0].n_amraam;
    g_rack_gun = env.jets[0].gun_rounds;
    fx_reset(); clear_trails(); missile_interp_reset(); memset(blasts, 0, sizeof(blasts)); audio_reset();
    cam_dir = norm3(ned2r(env.jets[0].rb.vel)); cam_upv = (Vector3){ 0, 1, 0 };
    g_state = state;
    if (state == ST_MENU) g_menu_page = 0;
    if (!spectate && state != ST_MENU) viewer_cursor(0); else viewer_cursor(1);
}

/* ------------------------------------------------------------------ simulation step with event detection */
static int enemies_alive(void) { return jets_alive(1); }

/* who brought a jet down: the owner of a missile that was guiding on it and ended this step, else a recent cannon shooter */
static int find_killer(int victim, const MissileState* before, int* weapon) {
    *weapon = MSL_NONE;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* b = &before[m];
        if (!b->active || b->team == env.jets[victim].team || b->type == MSL_BOMB) continue;
        int ended = !env.missiles[m].active || env.missiles[m].owner != b->owner;
        if (ended && v3len(v3sub(env.missiles[m].pos, env.jets[victim].rb.pos)) < 600.0f) { *weapon = b->type; return b->owner; }
    }
    if (env.jets[victim].crash_reason != CRASH_SHOT) return -1;
    int best = -1; float bd = 1500.0f;
    for (int k = 0; k < env.n_jets; k++) {
        if (env.jets[k].team == env.jets[victim].team || g_match_t - g_gun_t[k] > 0.7f) continue;
        float d = v3len(v3sub(env.jets[k].rb.pos, env.jets[victim].rb.pos));
        if (d < bd) { bd = d; best = k; }
    }
    return best;
}

static int find_hit_owner(int victim, const MissileState* before) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (before[m].active && !env.missiles[m].active && before[m].target == victim) return before[m].owner;
    return -1;
}

static void on_kill(int i, int killer, int weapon) {
    const JetState* j = &env.jets[i];
    int shot = j->crash_reason == CRASH_SHOT;
    if (j->team == 1) {
        g_splashes++;
        if (!shot) snprintf(g_cause, sizeof g_cause, "%s CRASHED (%s)", g_callsign[i], j->crash_reason == CRASH_HULL ? "terrain" : "departure");
        else if (weapon == MSL_AIM9X) snprintf(g_cause, sizeof g_cause, "AIM-9X SPLASH");
        else if (weapon == MSL_AMRAAM) snprintf(g_cause, sizeof g_cause, "AIM-120 SPLASH");
        else snprintf(g_cause, sizeof g_cause, killer >= 0 ? "GUNS KILL" : "BANDIT DOWN");
        int wing = killer == 1 && env.jets[1].team == 0;
        const char* call = g_mode == MODE_GAUNTLET && g_wave == 3 ? "SPLASH! SOL-1 is down!"
                           : g_splashes == 1 ? "SPLASH ONE!" : g_splashes == 2 ? "SPLASH TWO!" : "SPLASH THREE!";
        radio_say(wing ? "VIPER-2" : "AWACS", wing ? RC_WING : RC_AWACS, RK_SPLASH, 1.0f, 5, call);
        if (g_state == ST_PLAYING && enemies_alive() > 0)
            banner(TextFormat("// SPLASH: %s //", g_callsign[i]), wing ? "KILL CREDIT: VIPER-2" : g_cause, (Color){ 255, 205, 110, 255 }, 2.6f);
    } else if (i == 0 && (!g_spectate || jets_alive(0) == 0)) {
        if (!shot) snprintf(g_cause, sizeof g_cause, j->crash_reason == CRASH_HULL ? "FLEW INTO TERRAIN" : "DEPARTED CONTROLLED FLIGHT");
        else snprintf(g_cause, sizeof g_cause, "SHOT DOWN BY %s", killer >= 0 ? g_callsign[killer] : "BANDIT");
    } else {
        if (jets_alive(0) == 0) snprintf(g_cause, sizeof g_cause, "%s DOWN, NO SURVIVORS", g_callsign[i]);
        radio_say("AWACS", RC_AWACS, RK_DOWN, 1.0f, 5, TextFormat("%s is down.", g_callsign[i]));
        if (g_state == ST_PLAYING && jets_alive(0) > 0) banner(TextFormat("// %s DOWN //", g_callsign[i]), "FIGHT ON", RC_BOSS, 2.6f);
    }
}

static void game_sim(float dt) {
    if (dt <= 0.0f) return;
    aftermath_valid = 0;
    uint8_t ja[VIPER_MAX_JETS], sa[VIPER_MAX_SAMS], ga[VIPER_MAX_GROUND]; float hp[VIPER_MAX_JETS]; int guns_before[VIPER_MAX_JETS];
    static MissileState mb[VIPER_MAX_MISSILES];
    int msl_before = env.jets[0].n_amraam + env.jets[0].n_aim9 + env.jets[0].n_harm, gun_before = env.jets[0].gun_rounds;
    for (int i = 0; i < VIPER_MAX_JETS; i++) { ja[i] = env.jets[i].alive; hp[i] = env.jets[i].health; guns_before[i] = env.jets[i].gun_rounds; }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) sa[i] = env.sams[i].alive;
    for (int i = 0; i < VIPER_MAX_GROUND; i++) ga[i] = env.ground[i].alive;
    memcpy(mb, env.missiles, sizeof mb);
    int any_msl = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) any_msl |= env.missiles[m].active && env.missiles[m].type != MSL_BOMB;
    int guns = 0;
    for (int i = 0; i < env.n_jets; i++) { guns |= env.jets[i].gun_rounds < gp.gun_prev[i]; gp.gun_prev[i] = env.jets[i].gun_rounds; }
    gp.quiet_s = (any_msl || guns) ? 0.0f : gp.quiet_s + dt;
    snapshot_prev();
    viper_step_live(&env, dt);
    if (g_force_kill >= 0) { viper_jet_damage(&env, g_force_kill, 99.0f, 0); g_force_kill = -1; }
    missile_interp_after_step();
    snapshot_prev();
    for (int i = 0; i < env.n_jets; i++) if (env.jets[i].gun_rounds < guns_before[i]) g_gun_t[i] = g_match_t;
    if (!g_spectate) {
        int opp = opponent_of(0);
        if (opp >= 0 && env.jets[0].alive)
            g_closest_merge = fminf(g_closest_merge, v3len(v3sub(env.jets[opp].rb.pos, env.jets[0].rb.pos)));
        int msl_after = env.jets[0].n_amraam + env.jets[0].n_aim9 + env.jets[0].n_harm;
        if (msl_after < msl_before) { g_shots += msl_before - msl_after; g_msl_fired += msl_before - msl_after; }
        if (env.jets[0].gun_rounds < gun_before) { if (g_match_t - g_gun_fired_t > 0.5f) g_shots++; g_gun_fired_t = g_match_t; }
        if (env.jets[0].alive && env.jets[0].nz > g_peak_g) g_peak_g = env.jets[0].nz;
    }
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (!ms->active || (mb[m].active && ms->age >= mb[m].age && ms->owner == mb[m].owner)) continue;
        if (ms->owner == 0) mc_note_launch(m);
        if ((ms->type == MSL_AIM9X || ms->type == MSL_AMRAAM) && ms->owner >= 0 && ms->target >= 0 && ms->target < env.n_jets) {
            const JetState* from = &env.jets[ms->owner];
            float r = v3len(v3sub(env.jets[ms->target].rb.pos, from->rb.pos));
            int wpn = ms->type == MSL_AIM9X ? VWPN_IR : VWPN_AAM;
            g_launches++;
            if (wpn == VWPN_IR) g_longest_ir = fmaxf(g_longest_ir, r);
            /* measured one step after release, so allow the distance both jets cover in that time */
            if (viper_showcase_envelope && r > viper_showcase_range(wpn, from->rb.pos, &env.jets[ms->target]) + 150.0f) g_envelope_faults++;
        }
        if (ms->owner == 1 && env.jets[1].team == 0 && ms->type != MSL_BOMB)
            radio_say("VIPER-2", RC_WING, RK_FOX, 4.0f, 3, ms->type == MSL_AMRAAM ? "FOX THREE!" : "FOX TWO!");
    }
    for (int a = 0; a < env.n_jets; a++) for (int b = a + 1; b < env.n_jets; b++) {
        if (!ja[a] || !ja[b] || env.jets[a].team != env.jets[b].team) continue;
        float d = v3len(v3sub(env.jets[a].rb.pos, env.jets[b].rb.pos));
        if (env.jets[a].alive && env.jets[b].alive) g_min_friendly_sep = fminf(g_min_friendly_sep, d);
        else if (!env.jets[a].alive && !env.jets[b].alive && d < 80.0f && env.jets[a].crash_reason == CRASH_HULL) g_friendly_collisions++;
    }
    for (int i = 0; i < env.n_jets; i++) {
        if (!ja[i]) continue;
        int died = !env.jets[i].alive, hit = env.jets[i].health < hp[i] - 0.02f;
        int weapon = MSL_NONE, killer = died ? find_killer(i, mb, &weapon) : -1;
        if (i == 0 && !g_spectate && (died || hit)) { g_impact = 1.0f; audio_player_hit(died); }
        if (died) {
            int w = kill_spawn(env.jets[i].rb.pos, env.jets[i].rb.vel, env.jets[i].rb.q, g_livery[i], i);
            if (!aftermath_valid || i == 0) { aftermath_valid = 1; aftermath_wreck = w; aftermath_t = 0; }
            on_kill(i, killer, weapon);
        } else if (hit) { fx_hit_burst(ned2r(env.jets[i].rb.pos)); audio_explosion(env.jets[i].rb.pos, g_listener); }
        if (env.jets[i].team != env.jets[0].team && (died || hit)) {
            int mine = !g_spectate && (died ? killer == 0 : g_match_t - g_gun_fired_t < 1.0f || find_hit_owner(i, mb) == 0);
            if (mine) { g_hits++; fx_record_hit(env.jets[i].rb.pos, env.jets[i].health < .5f); }
        }
    }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) if (sa[i] && !env.sams[i].alive) add_blast(env.sams[i].pos);
    for (int i = 0; i < VIPER_MAX_GROUND; i++) if (ga[i] && !env.ground[i].alive) add_blast(env.ground[i].pos);
    static float tclock; tclock += dt;
    if (tclock > 0.2f) { tclock = 0; for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive) trail_push(&jtrail[i], ned2r(env.jets[i].rb.pos)); }
    /* gauntlet intermission: the wave is down, give the explosion its moment, then bring in the next ace */
    if (g_mode == MODE_GAUNTLET && g_wave < 3 && !enemies_alive() && jets_alive(0) > 0 && env.jets[0].alive) {
        if (g_wave_wait <= 0.0f) {
            g_wave_wait = WAVE_CLEAR_S;
            banner(TextFormat("// WAVE %d/3 CLEARED //", g_wave), "REARM AND HULL REPAIR ON THE WAY", (Color){ 255, 205, 110, 255 }, WAVE_CLEAR_S);
        } else {
            g_wave_wait -= dt;
            if (g_wave_wait <= 0.0f) gauntlet_spawn_wave(g_wave + 1);
        }
    }
}

/* Ace-Combat style grade: victory earns B, plus one step each for two of {fast, hull intact, economical}, all three = S */
static int match_rank(void) {
    static const float PAR[MODE_COUNT] = { 90.0f, 150.0f, 330.0f, 150.0f };
    static const int BANDITS[MODE_COUNT] = { 1, 1, 3, 2 };
    if (!g_result || strcmp(g_result, "VICTORY")) return RANK_C;
    int points = (g_end_t <= PAR[g_mode]) + (env.jets[0].health >= 0.75f) + (g_msl_fired <= 2 * BANDITS[g_mode]);
    return points >= 3 ? RANK_S : points == 2 ? RANK_A : RANK_B;
}

static void game_check_end(void) {
    if (g_result) return;
    int me = g_spectate ? jets_alive(0) > 0 : env.jets[0].alive;
    int them = enemies_alive() + (g_mode == MODE_GAUNTLET ? 3 - g_wave : 0);
    float limit = g_mode == MODE_GAUNTLET ? 900.0f : g_mode == MODE_FURBALL ? 480.0f : 360.0f;
    if (!me && !them) g_result = "DRAW";
    else if (!me) g_result = g_spectate ? "RED WINS" : "DEFEAT";
    else if (!them) g_result = g_spectate ? "BLUE WINS" : "VICTORY";
    else if (g_match_t > limit) { g_result = "DRAW"; snprintf(g_cause, sizeof g_cause, "TIME LIMIT"); }
    if (g_result) {
        g_end_t = g_match_t;
        if (!g_spectate && g_state == ST_PLAYING) {
            g_rank = match_rank();
            g_new_best = profile_record(g_mode, g_rank, !strcmp(g_result, "VICTORY"), g_end_t);
        }
    }
}

/* combat-beat radio calls that depend on the picture rather than on a single event */
static void tactical_radio_update(float dt) {
    radio_tick(dt);
    if (g_state != ST_PLAYING || g_result) return;
    const JetState* me = &env.jets[0];
    int bandit = opponent_of(0);
    if (!radio_started && bandit >= 0) {
        radio_started = 1;
        Vec3 d = v3sub(env.jets[bandit].rb.pos, me->rb.pos);
        int brg = ((int)roundf(atan2f(d.y, d.x) * RAD2DEG) + 360) % 360;
        const char* what = g_mode == MODE_FURBALL ? "two bandits" : g_mode == MODE_GAUNTLET ? "KESTREL-1" : "bandit";
        radio_say("AWACS", RC_AWACS, RK_START, 600.0f, 2, TextFormat("Viper, %s bearing %03d for %.0f km. Weapons free.", what, brg, v3len(d) * 0.001f));
    }
    int warn = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (ms->active && ms->team != me->team && ms->target == 0) warn |= 1 << m;
    }
    if (me->alive && (warn & ~radio_warn_mask))
        radio_say("AWACS", RC_AWACS, RK_WARN, 8.0f, 4, "Missile launch, Viper! Break and flare!");
    radio_warn_mask = warn;
    if (me->alive && bandit >= 0 && me->nz > 4.5f && v3len(v3sub(env.jets[bandit].rb.pos, me->rb.pos)) < 900.0f) {
        int wing = g_mode == MODE_FURBALL && env.jets[1].alive;
        radio_say(wing ? "VIPER-2" : "AWACS", wing ? RC_WING : RC_AWACS, RK_MERGE, 30.0f, 1,
                  wing ? "Tight merge, Lead. I have your six." : "Close merge. Watch your energy.");
    }
}

/* ------------------------------------------------------------------ camera rig */
static float cam_roll, recenter_t, orbit_y = 0.6f, orbit_p = 0.25f, orbit_d = 90.0f;
static int prev_pitch_ovr, prev_free;
static Vector2 g_mouse_smooth;                 /* ~20 ms mouse smoothing (player_input) */

static void rig_chase(Camera3D* cam, int jet, Vector3 want_dir, float dt, int with_roll) {
    const JetState* j = &env.jets[jet];
    Vector3 pos = ned2r(j->rb.pos), vel = norm3(ned2r(j->rb.vel));
    Vector3 goal = norm3(Vector3Add(Vector3Scale(want_dir, 0.85f), Vector3Scale(vel, 0.15f)));        /* elastic pull to the velocity */
    cam_dir = norm3(Vector3Lerp(cam_dir, goal, 1.0f - expf(-dt * 5.0f)));
    Vector3 up = { 0, 1, 0 };
    if (fabsf(cam_dir.y) > 0.92f) up = ned2r(qrot(j->rb.q, v3(0, 0, -1)));
    cam_upv = norm3(Vector3Lerp(cam_upv, up, 1.0f - expf(-dt * 3.0f)));
    float bank = with_roll ? vclampf(j->roll, -1.2f, 1.2f) * 0.18f : 0.0f;
    cam_roll += (bank - cam_roll) * (1.0f - expf(-dt * 3.0f));
    Vector3 right = norm3(Vector3CrossProduct(cam_dir, cam_upv));
    Vector3 rup = norm3(Vector3Add(Vector3Scale(cam_upv, cosf(cam_roll)), Vector3Scale(right, sinf(cam_roll))));
    cam->position = Vector3Add(Vector3Subtract(pos, Vector3Scale(cam_dir, 58.0f)), Vector3Scale(rup, 13.0f));
    cam->target = Vector3Add(pos, Vector3Add(Vector3Scale(cam_dir, 600.0f), Vector3Scale(rup, 55.0f)));  /* jet sits in the lower third */
    cam->up = rup;
    float want_fov = g_fov + 8.0f * j->ab + 6.0f * vclampf((j->nz - 4.0f) / 5.0f, 0.0f, 1.0f);
    if (g_zoom && !g_spectate) want_fov = 32.0f;
    g_cur_fov += (want_fov - g_cur_fov) * (1.0f - expf(-dt * 2.5f));
    cam->fovy = g_cur_fov;
}

static void rig_orbit(Camera3D* cam, int jet, float dt) {
    Vector2 md = GetMouseDelta();
    if ((!g_spectate && IsKeyDown(KEY_C)) || IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        orbit_y = remainderf(orbit_y - md.x * 0.005f, 2.0f * PI_F);
        orbit_p = vclampf(orbit_p + md.y * 0.005f, -1.4f, 1.4f);
    }
    else orbit_y += dt * 0.08f;
    orbit_d = vclampf(orbit_d * expf(-GetMouseWheelMove() * 0.12f), 35.0f, 4000.0f);
    Vector3 pos = ned2r(env.jets[jet].rb.pos);
    cam->position = (Vector3){ pos.x + orbit_d * cosf(orbit_p) * sinf(orbit_y), pos.y + orbit_d * sinf(orbit_p), pos.z + orbit_d * cosf(orbit_p) * cosf(orbit_y) };
    cam->target = pos; cam->up = (Vector3){ 0, 1, 0 }; cam->fovy = g_fov;
}

static void player_input(Camera3D* cam, float dt) {
    ViperMouseAim* m = &env.player_aim;
    JetState* j = &env.jets[0];
    Vector2 raw = IsWindowFocused() ? GetMouseDelta() : (Vector2){ 0, 0 };
    Vector2 md_f = g_mouse_smooth; float k = 1.0f - expf(-dt / 0.020f);                  /* ~20 ms smoothing against DPI jitter */
    md_f.x += (raw.x - md_f.x) * k; md_f.y += (raw.y - md_f.y) * k;
    g_mouse_smooth = md_f;
    Vector2 md = md_f;
    int free_look = IsKeyDown(KEY_C), padlock = IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0));
    int riding = mc_flying();                          /* missile cam: the Instructor holds gentle level flight */
    if (riding) { free_look = 0; padlock = 0; }
    if (!free_look && !padlock && !riding) {
        Vec3 cr = v3(-0, 0, 0), cu;
        Vector3 f = norm3(Vector3Subtract(cam->target, cam->position)), r = norm3(Vector3CrossProduct(f, cam->up)), u = Vector3CrossProduct(r, f);
        cr = v3(-r.z, r.x, -r.y); cu = v3(-u.z, u.x, -u.y);
        float zoom_scale = tanf(cam->fovy * 0.5f * DEG2RAD) / tanf(g_fov * 0.5f * DEG2RAD);
        float aim_angle = acosf(vclampf(v3dot(nose, m->aim), -1.0f, 1.0f));
        float large_angle = 1.0f + 0.35f * vclampf((aim_angle - 12.0f * DEG2RAD) / (38.0f * DEG2RAD), 0.0f, 1.0f);
        float s = 0.0022f * g_sens * fminf(1.0f, zoom_scale) * large_angle;
        viper_mouseaim_orbit(m, cr, cu, md.x * s, (g_invert ? md.y : -md.y) * s);
    }
    if (padlock) m->aim = v3scale(j->rb.vel, 1.0f / fmaxf(v3len(j->rb.vel), 1.0f));          /* WASD flies, the aim rides along */
    m->pitch_ovr = (int8_t)(IsKeyDown(KEY_W) - IsKeyDown(KEY_S));
    m->roll_ovr = (int8_t)(IsKeyDown(KEY_D) - IsKeyDown(KEY_A));
    m->yaw_ovr = (int8_t)(IsKeyDown(KEY_E) - IsKeyDown(KEY_Q));
    if (riding) {
        m->pitch_ovr = m->roll_ovr = m->yaw_ovr = 0;
        float h = atan2f(j->rb.vel.y, j->rb.vel.x), climb = j->agl < 900.0f ? 0.14f : 0.0f;
        Vec3 level_aim = v3(cosf(climb) * cosf(h), cosf(climb) * sinf(h), -sinf(climb));
        Vec3 a = v3add(m->aim, v3scale(v3sub(level_aim, m->aim), 1.0f - expf(-dt / 0.35f)));
        m->aim = v3scale(a, 1.0f / fmaxf(v3len(a), 1e-6f));
        recenter_t = 0;
    }
    if ((prev_pitch_ovr && !m->pitch_ovr) || (prev_free && !free_look) || (m->roll_ovr && !m->pitch_ovr)) recenter_t = 0.35f;
    prev_pitch_ovr = m->pitch_ovr; prev_free = free_look;
    if (recenter_t > 0) {                                              /* glide the aim to the nose: no snap back to an old cursor */
        recenter_t -= dt;
        Vec3 a = v3add(m->aim, v3scale(v3sub(nose, m->aim), 1.0f - expf(-dt / 0.08f)));
        m->aim = v3scale(a, 1.0f / fmaxf(v3len(a), 1e-6f));
    }
    if (IsKeyDown(KEY_LEFT_SHIFT)) m->throttle = fminf(1.5f, m->throttle + 0.6f * dt);
    if (IsKeyDown(KEY_LEFT_CONTROL)) m->throttle = fmaxf(0.0f, m->throttle - 0.6f * dt);
    m->throttle = vclampf(m->throttle + GetMouseWheelMove() * 0.05f, 0.0f, 1.5f);
    if (IsKeyPressed(KEY_B)) m->speedbrake ^= 1;
    if (IsKeyPressed(KEY_G)) m->gear ^= 1;
    if (IsKeyPressed(KEY_Z)) g_zoom ^= 1;
    if (IsKeyPressed(KEY_V)) g_player_cam = (g_player_cam + 1) % 3;
    if (IsKeyPressed(KEY_ONE)) g_weapon_sel = VWPN_IR;
    if (IsKeyPressed(KEY_TWO)) g_weapon_sel = VWPN_AAM;
    if (IsKeyPressed(KEY_X) || IsMouseButtonPressed(MOUSE_BUTTON_MIDDLE)) {
        float best_dot = cosf(55.0f * DEG2RAD);
        int best = ENT_NONE;
        Vec3 player_pos = j->rb.pos;
        for (int c = 1; c < ENT_MISSILE0; c++) {
            Vec3 p, v; float rc; int kd;
            if (c == j->target || !viper_entity(&env, c, 0, &p, &v, &rc, &kd) ||
                (kd != EK_ENEMY_JET && kd != EK_SAM && kd != EK_HOSTILE_GND)) continue;
            Vec3 to_target = v3sub(p, player_pos);
            float score = v3dot(m->aim, v3scale(to_target, 1.0f / fmaxf(v3len(to_target), 1.0f)));
            if (score > best_dot) { best_dot = score; best = c; }
        }
        if (best != ENT_NONE) j->target = (int8_t)best;
    }
    g_seeker_state = 0;
    const int target = j->target;
    if (g_state != ST_PLAYING) {                       /* weapons hold: seeker cold, nothing carried into the fight */
        g_seeker_target = -1; g_seeker_weapon = -1; g_seeker_dwell = 0.0f;
    } else if (target >= 0 && target < env.n_jets && env.jets[target].alive) {
        JetState* bandit = &env.jets[target];
        Vec3 delta = v3sub(bandit->rb.pos, j->rb.pos);
        float range = v3len(delta);
        Vec3 los = v3scale(delta, 1.0f / fmaxf(range, 1.0f));
        float nose_angle = acosf(vclampf(v3dot(nose, los), -1.0f, 1.0f));
        int has_weapon = g_weapon_sel == VWPN_IR ? j->n_aim9 > 0 : j->n_amraam > 0;
        int same_target = target == g_seeker_target && g_seeker_weapon == g_weapon_sel;
        /* the same limits the simulator applies at release, for this jet and every AI jet alike */
        int inside = has_weapon && range <= viper_showcase_range(g_weapon_sel, j->rb.pos, bandit)
                     && nose_angle <= viper_showcase_cone(g_weapon_sel);
        if (inside) {
            if (!same_target) { g_seeker_target = target; g_seeker_weapon = g_weapon_sel; g_seeker_dwell = 0.0f; }
            g_seeker_dwell += dt;
            g_seeker_state = g_seeker_dwell >= 0.75f ? 2 : 1;
        } else {
            g_seeker_dwell = 0.0f;
            g_seeker_target = target;
        }
    } else {
        g_seeker_target = target;
        g_seeker_dwell = 0.0f;
        g_seeker_weapon = g_weapon_sel;
    }
        viewer_seeker_audio(g_state == ST_PLAYING ? g_seeker_state : 0);
    int fire = 0;
    if (g_state == ST_PLAYING) {
        if (IsKeyPressed(KEY_SPACE)) {
            if (g_weapon_sel == VWPN_GUN) fire = VWPN_GUN;
            else if (g_seeker_state == 2) fire = g_weapon_sel;
        }
        else if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) && !riding) fire = VWPN_GUN;
    }
    viper_set_player(&env, 0, NULL, fire, IsKeyPressed(KEY_F) ? 1 : 0);
}

static void fx_record_hit(Vec3 position, int strong) {
    Vector3 p = ned2r(position);
    for (int i = 0; i < 16; i++) {
        Vector3 velocity = { frnd(-28, 28), frnd(8, 38), frnd(-28, 28) };
        fx_emit(BK_SPARK, p, velocity, frnd(.18f, .5f), 1.8f, 0.0f, (Color){ 255, 220, 140, 255 }, 2.3f);
    }
    fx_emit(BK_GLOW, p, (Vector3){ 0 }, .10f, 2.0f, 0, WHITE, 2.0f);
    g_hit_until = g_match_t + .38f;
    g_hit_flash = strong;
    g_hit_serial++;
}

/* ------------------------------------------------------------------ HUD */
static const Color HG = { 140, 255, 170, 255 }, HY = { 255, 220, 90, 255 }, HR = { 255, 70, 60, 255 };
static int proj(Camera3D cam, Vec3 p, Vector2* s) {
    Vector3 r = ned2r(p);
    if (Vector3DotProduct(Vector3Subtract(r, cam.position), norm3(Vector3Subtract(cam.target, cam.position))) <= 1.0f) return 0;
    *s = GetWorldToScreen(r, cam);
    return s->x > -50 && s->y > -50 && s->x < GetScreenWidth() + 50 && s->y < GetScreenHeight() + 50;
}
static int hud_target_visible(Camera3D cam, Vec3 p, Vector2* s) {
    return proj(cam, p, s) && s->x >= 28 && s->x <= GetScreenWidth() - 120
        && s->y >= 28 && s->y <= GetScreenHeight() - 48;
}
static void edge_arrow(Camera3D cam, Vec3 p, Color c, const char* label, Vector2* used, int* count) {
    Vector3 f = norm3(Vector3Subtract(cam.target, cam.position)), r = norm3(Vector3CrossProduct(f, cam.up)), u = Vector3CrossProduct(r, f);
    Vector3 d = Vector3Subtract(ned2r(p), cam.position);
    float x = Vector3DotProduct(d, r), y = Vector3DotProduct(d, u);
    float a = atan2f(-y, x); int W = GetScreenWidth(), H = GetScreenHeight();
    Vector2 c0 = { W * 0.5f + cosf(a) * W * 0.42f, H * 0.5f + sinf(a) * H * 0.40f };
    int preferred = (int)vclampf(c0.y, 18, (float)(H-34));
    int best = -1, distance = H;
    for (int py = 18; py <= H-34; ++py) {
        int delta = abs(py-preferred);
        if (delta >= distance) continue;
        int clear = 1;
        for (int k = 0; k < *count; ++k) {
            if (fabsf(c0.x-used[k].x) <= 60 && fabsf(py-used[k].y) < 50) {
                clear = 0;
                break;
            }
        }
        if (clear) { best = py; distance = delta; }
    }
    if (best < 0) return;
    c0.y = (float)best;
    used[(*count)++] = c0;
    Vector2 t = { c0.x + cosf(a) * 16, c0.y + sinf(a) * 16 }, b1 = { c0.x + cosf(a + 2.4f) * 12, c0.y + sinf(a + 2.4f) * 12 }, b2 = { c0.x + cosf(a - 2.4f) * 12, c0.y + sinf(a - 2.4f) * 12 };
    DrawTriangle(t, b2, b1, c);
    if (label) DrawText(label, (int)vclampf(c0.x - 20.0f, 6.0f, (float)(W - 60)), (int)c0.y + 14, 16, c);
}
static void heading_tape(int jet) {
    const JetState* j = &env.jets[jet];
    Vec3 nose = qrot(j->rb.q, v3(1,0,0));
    float heading = atan2f(nose.y,nose.x)*RAD2DEG;
    int cx = GetScreenWidth()/2;
    Color ink = (Color){240,243,246,230};
    DrawLine(cx-154, 29, cx+154, 29, Fade(ink,.55f));
    int first = (int)floorf((heading-45)/10)*10;
    const char* cardinal[] = {"N","E","S","W"};
    for (int deg = first; deg <= heading+45; deg += 10) {
        int dx = (int)((deg-heading)*3.4f);
        if (abs(dx)>150) continue;
        int value = (deg+360)%360;
        DrawLine(cx+dx, 29, cx+dx, value%30 ? 25 : 22, ink);
        if (value%30 == 0) {
            const char* label = value%90 ? TextFormat("%03d",value) : cardinal[value/90];
            DrawText(label,cx+dx-MeasureText(label,13)/2,5,13,ink);
        }
    }
    DrawTriangle((Vector2){cx-4.f,34},(Vector2){cx+4.f,34},(Vector2){(float)cx,29},ink);
    int opp = opponent_of(jet);
    if (opp >= 0) {
        Vec3 d = v3sub(env.jets[opp].rb.pos,j->rb.pos);
        float bearing = remainderf(atan2f(d.y,d.x)*RAD2DEG-heading,360.f);
        int x = cx+(int)(3.4f*vclampf(bearing,-45,45));
        DrawRectangle(x-1,27,3,6,HR);
    }
}
static void diamond(Vector2 s, float r, Color c, int solid) {
    Vector2 d[5] = { { s.x, s.y - r }, { s.x + r, s.y }, { s.x, s.y + r }, { s.x - r, s.y }, { s.x, s.y - r } };
    if (solid) { DrawTriangle(d[0], d[3], d[2], c); DrawTriangle(d[0], d[2], d[1], c); }
    for (int k = 0; k < 4; k++) DrawLineEx(d[k], d[k + 1], 2, c);
}

static void seeker_arcs(float radius, float half_deg, float thick, Color c) {
    float cx = GetScreenWidth() * .5f, cy = GetScreenHeight() * .5f;
    for (int q = 0; q < 4; q++) {
        float mid = (45.0f + 90.0f * q) * DEG2RAD;
        for (int k = 0; k < 12; k++) {
            float a0 = mid + half_deg * DEG2RAD * (k / 6.0f - 1.0f), a1 = mid + half_deg * DEG2RAD * ((k + 1) / 6.0f - 1.0f);
            DrawLineEx((Vector2){ cx + cosf(a0) * radius, cy + sinf(a0) * radius }, (Vector2){ cx + cosf(a1) * radius, cy + sinf(a1) * radius }, thick, c);
        }
    }
}

static void hud_world(Camera3D cam, int jet, int player) {
    const JetState* j = &env.jets[jet];
    int W = GetScreenWidth(), H = GetScreenHeight();
    Vector2 s;
    Vector2 edges[VIPER_MAX_MISSILES+VIPER_MAX_JETS+1];
    int edge_count = 0;
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0)), vh = v3scale(j->rb.vel, 1.0f / fmaxf(v3len(j->rb.vel), 1));
    if (player && proj(cam, v3add(j->rb.pos, v3scale(env.player_aim.aim, 3000.0f)), &s)) DrawCircleLines((int)s.x, (int)s.y, 18, RAYWHITE), DrawCircleLines((int)s.x, (int)s.y, 19, (Color){ 255, 255, 255, 120 });
    int armed = g_state != ST_COUNTDOWN;               /* no seeker symbology while weapons are held */
    if (player && armed) {
        float radius = H * .5f * tanf(viper_showcase_cone(g_weapon_sel)) / tanf(cam.fovy * .5f * DEG2RAD);
        /* four corner arcs of the seeker cone: faint while searching, closing up as it acquires, red on lock */
        float lx = W * .5f + radius * .71f + 8.0f, ly = H * .5f + radius * .71f - 6.0f;
        if (g_seeker_state == 0) {
            seeker_arcs(radius, 12.0f, 1.0f, (Color){ 132, 244, 185, 115 });
            DrawText(g_weapon_sel == VWPN_AAM ? "RADAR SEARCH" : "IR SEARCH", (int)lx, (int)ly, 11, Fade(HG, .8f));
        } else if (g_seeker_state == 1) {
            float pulse = 1.0f + .04f * sinf((float)GetTime() * 10.0f);
            seeker_arcs(radius * pulse, 24.0f, 1.5f, HY);
            float inner = 12.0f + 22.0f * (1.0f - vclampf(g_seeker_dwell/.75f,0,1));
            DrawCircleLines((int)(W*.5f),(int)(H*.5f),inner,(Color){255,157,57,230});
            DrawText("ACQUIRING", (int)lx, (int)ly, 11, HY);
        } else {
            seeker_arcs(radius, 32.0f, 2.0f, HR);
            seeker_arcs(radius + 5.0f, 18.0f, 1.0f, HR);
            DrawText("LOCK", (int)lx, (int)ly, 13, HR);
        }
        if (g_match_t < g_hit_until) {
            int cx=W/2,cy=H/2; Color hit=g_hit_flash?HR:RAYWHITE;
            DrawLineEx((Vector2){(float)cx-14,(float)cy-14},(Vector2){(float)cx-4,(float)cy-4},2,hit);
            DrawLineEx((Vector2){(float)cx+14,(float)cy-14},(Vector2){(float)cx+4,(float)cy-4},2,hit);
            DrawLineEx((Vector2){(float)cx-14,(float)cy+14},(Vector2){(float)cx-4,(float)cy+4},2,hit);
            DrawLineEx((Vector2){(float)cx+14,(float)cy+14},(Vector2){(float)cx+4,(float)cy+4},2,hit);
        }
    }
    if (proj(cam, v3add(j->rb.pos, v3scale(nose, 3000.0f)), &s)) {
        DrawLineEx((Vector2){ s.x - 16, s.y }, (Vector2){ s.x - 5, s.y }, 2, HG); DrawLineEx((Vector2){ s.x + 5, s.y }, (Vector2){ s.x + 16, s.y }, 2, HG);
        DrawLineEx((Vector2){ s.x, s.y - 16 }, (Vector2){ s.x, s.y - 5 }, 2, HG); DrawLineEx((Vector2){ s.x, s.y + 5 }, (Vector2){ s.x, s.y + 16 }, 2, HG);
    }
    if (proj(cam, v3add(j->rb.pos, v3scale(vh, 3000.0f)), &s)) {
        DrawCircleLines((int)s.x, (int)s.y, 6, HG); DrawLine((int)s.x - 15, (int)s.y, (int)s.x - 6, (int)s.y, HG); DrawLine((int)s.x + 6, (int)s.y, (int)s.x + 15, (int)s.y, HG); DrawLine((int)s.x, (int)s.y - 6, (int)s.x, (int)s.y - 11, HG);
    }
    /* pitch ladder: world-anchored ticks every 10 deg along the current heading */
    float hdg = atan2f(j->rb.vel.y, j->rb.vel.x);
    for (int deg = -30; deg <= 30; deg += 10) {
        float pt = deg * DEG2RAD;
        Vec3 c = v3add(j->rb.pos, v3scale(v3(cosf(pt) * cosf(hdg), cosf(pt) * sinf(hdg), -sinf(pt)), 3000.0f));
        Vec3 side = v3(-sinf(hdg) * 260.0f, cosf(hdg) * 260.0f, 0);
        Vector2 a, b;
        if (proj(cam, v3add(c, side), &a) && proj(cam, v3sub(c, side), &b)) {
            Color lc = deg == 0 ? (Color){ 140, 255, 170, 170 } : (Color){ 140, 255, 170, 90 };
            if (deg == 0) DrawLineEx(a, b, 1.5f, lc);
            else { Vector2 m1 = Vector2Lerp(a, b, 0.35f), m2 = Vector2Lerp(a, b, 0.65f); DrawLineEx(a, m1, 1, lc); DrawLineEx(m2, b, 1, lc); DrawText(TextFormat("%d", deg), (int)b.x + 4, (int)b.y - 6, 12, lc); }
        }
    }
    /* target diamond, closure, lock, edge chevron, gun pipper */
    int opp = target_of(jet);
    if (opp >= 0) {
        const JetState* o = &env.jets[opp];
        float r = v3len(v3sub(o->rb.pos, j->rb.pos));
        Vec3 los = v3scale(v3sub(o->rb.pos, j->rb.pos), 1.0f / fmaxf(r, 1));
        float closure = -v3dot(v3sub(o->rb.vel, j->rb.vel), los);
        int slot = viper_fcc_slot_of(&env, jet, opp);
        float pk = slot >= 0 ? fmaxf(env.fcc[jet].trk[slot].pk_ir, env.fcc[jet].trk[slot].pk_aam) : 0.0f;
        int wez = player ? g_seeker_state == 2 : pk > 0.45f;
        Color dc = wez ? HR : HG;
        if (hud_target_visible(cam, o->rb.pos, &s)) {
            diamond(s, 16, dc, 0);
            if (wez) { diamond(s, 8, HR, 1); if (((int)(GetTime() * 8)) & 1) DrawCircleLines((int)s.x, (int)s.y, 26, HR); }
            DrawText(r > 2000 ? TextFormat("%.1f km", r / 1000) : TextFormat("%.0f m", r), (int)s.x + 22, (int)s.y - 16, 18, dc);
            DrawText(TextFormat("%+.0f kt", closure * 1.944f), (int)s.x + 22, (int)s.y + 2, 14, dc);
            if (wez) DrawText(player ? "SHOOT" : "LOCK", (int)s.x - 22, (int)s.y + 22, 18, HR);
            DrawText(g_callsign[opp], (int)s.x - MeasureText(g_callsign[opp], 12) / 2, (int)s.y - 34, 12, dc);
            if (player && armed && g_seeker_target == opp) {
                float max_range = viper_showcase_range(g_weapon_sel, j->rb.pos, o);
                float rtr = 0.55f * max_range;                       /* well inside: hard to outrun */
                int bx = (int)s.x + 89, by = (int)s.y - 27, bh = 54;
                DrawRectangleLines(bx - 2, by - 2, 9, bh + 4, (Color){ 12, 24, 31, 210 });
                DrawLine(bx, by, bx, by + bh, (Color){ 185, 213, 222, 200 });
                int tr = by + bh - (int)(bh * vclampf(r / max_range, 0, 1));
                int nr = by + bh - (int)(bh * vclampf(rtr / max_range, 0, 1));
                DrawLine(bx - 3, nr, bx + 4, nr, HY);
                DrawLine(bx - 4, tr, bx + 5, tr, g_seeker_state == 2 ? HR : HG);
                DrawText("Rtr", bx + 9, nr - 6, 9, HY);
                DrawText(TextFormat("%.0f", r / 1000.0f), bx + 9, tr - 6, 10, RAYWHITE);
                DrawText(TextFormat("MAX %.1f", max_range / 1000), bx - 9, by - 17, 10, HG);
            }
            if (r < 1800.0f) {                                         /* gun lead pipper */
                float tof = r / 1050.0f;
                Vec3 lead = v3add(o->rb.pos, v3scale(v3sub(o->rb.vel, j->rb.vel), tof));
                lead = v3add(lead, v3(0, 0, 0.5f * 9.8f * tof * tof));
                Vec3 aimp = v3add(j->rb.pos, v3scale(v3sub(lead, j->rb.pos), 1.0f));
                Vector2 ls;
                if (proj(cam, v3add(j->rb.pos, v3scale(nose, r)), &ls)) { (void)aimp; }
                if (proj(cam, lead, &ls)) { DrawCircleLines((int)ls.x, (int)ls.y, 10, HY); DrawCircle((int)ls.x, (int)ls.y, 2, HY); }
            }
        } else {
            edge_arrow(cam, o->rb.pos, dc, TextFormat("%.1f", r / 1000), edges, &edge_count);
        }
    }
    /* everyone else: wingman as a cyan diamond, further bandits as small red boxes */
    for (int k = 0; k < env.n_jets; k++) {
        const JetState* o = &env.jets[k];
        if (k == jet || k == opp || !o->alive) continue;
        int friend_ = o->team == j->team;
        Color c = friend_ ? (Color){ 70, 232, 255, 255 } : (Color){ 255, 108, 92, 235 };
        float r = v3len(v3sub(o->rb.pos, j->rb.pos));
        if (hud_target_visible(cam, o->rb.pos, &s)) {
            if (friend_) { diamond(s, 13, c, 0); DrawCircle((int)s.x, (int)s.y, 2, c); }
            else DrawRectangleLines((int)s.x - 10, (int)s.y - 10, 20, 20, c);
            int label_y = friend_ ? (int)s.y - 30 : (int)s.y + 15;          /* bandit labels hang below: the target's sit above */
            DrawText(g_callsign[k], (int)s.x - MeasureText(g_callsign[k], 12) / 2, label_y, 12, c);
            DrawText(r > 2000 ? TextFormat("%.1f km", r / 1000) : TextFormat("%.0f m", r), (int)s.x - 16, (int)s.y + (friend_ ? 16 : 29), 11, c);
        } else edge_arrow(cam, o->rb.pos, c, friend_ ? g_callsign[k] : NULL, edges, &edge_count);
    }
    /* inbound missiles */
    int inbound = 0, offscreen = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (!ms->active || ms->team == j->team || ms->target != jet) continue;
        inbound++;
        Vec3 mp = g_mrender_on ? g_mrender[m] : ms->pos;
        if (hud_target_visible(cam, mp, &s)) diamond(s, 10, HR, 1);
        else { edge_arrow(cam, mp, HR, offscreen ? NULL : "MSL", edges, &edge_count); offscreen++; }
    }
    if (inbound && ((int)(GetTime() * 4)) & 1) { const char* t = "MISSILE ALERT"; int w = MeasureText(t, 34); DrawRectangle(W / 2 - w / 2 - 12, 74, w + 24, 44, (Color){ 120, 0, 0, 150 }); DrawText(t, W / 2 - w / 2, 80, 34, HR); }
    /* G vignette */
    float gv = vclampf((j->nz - 7.0f) / 2.0f, 0.0f, 1.0f);
    if (gv > 0) {
        unsigned char a = (unsigned char)(170 * gv); Color dk = { 40, 0, 0, a }, cl = { 40, 0, 0, 0 };
        DrawRectangleGradientH(0, 0, W / 4, H, dk, cl); DrawRectangleGradientH(W - W / 4, 0, W / 4, H, cl, dk);
        DrawRectangleGradientV(0, 0, W, H / 4, dk, cl); DrawRectangleGradientV(0, H - H / 4, W, H / 4, cl, dk);
    }
}

static void hud_text(const char* text, int x, int y, int size, Color color) {
    DrawText(text, x + 1, y + 1, size, (Color){ 0, 0, 0, 205 });
    DrawText(text, x, y, size, color);
}

static void tape(int x, int y, int h, float val, float step, int major, const char* unit, int right) {
    float per_px = step / 14.0f;
    for (int k = -h / 2; k <= h / 2; k += 14) {
        float v = val + k * per_px; int yy = y + h / 2 - k;
        float tick = roundf(v / step) * step; if (fabsf(tick - v) > per_px * 7) continue;
        int big = ((int)roundf(tick / step)) % major == 0;
        if (abs(yy - (y + h / 2)) < 13) continue;
        int width = big ? 14 : 7, left = right ? x : x + 70 - width;
        DrawLine(left + 1, yy + 1, left + width + 1, yy + 1, (Color){ 0, 0, 0, 160 });
        DrawLine(left, yy, left + width, yy, (Color){ 140, 255, 170, 165 });
        if (big && abs(yy - (y + h / 2)) > 18)
            hud_text(TextFormat("%.0f", tick), right ? x + 18 : x + 4, yy - 6, 12, (Color){ 140, 255, 170, 195 });
    }
    DrawRectangleLines(x - 3, y + h / 2 - 11, 78, 24, (Color){ 0, 0, 0, 205 });
    DrawRectangleLines(x - 4, y + h / 2 - 12, 78, 24, HG);
    hud_text(TextFormat("%.0f", val), x + 6, y + h / 2 - 9, 18, HG);
    hud_text(unit, x + 10, y + h + 4, 12, HG);
}

static void missile_rack(int x, int y, const char* name, int stores, int capacity, int selected) {
    Color dim = { 140, 255, 170, 90 };
    hud_text(name, x, y - 5, 14, selected ? HY : HG);
    for (int slot = 0; slot < capacity; slot++) {
        int px = x + 100 + slot * 15;
        Color color = slot < stores ? HG : dim;
        DrawLine(px, y - 5, px, y + 8, color);
        DrawLine(px - 2, y + 5, px, y + 2, color);
        DrawLine(px + 2, y + 5, px, y + 2, color);
    }
}

static void hud_panel(int jet, int player) {
    const JetState* j = &env.jets[jet];
    int W = GetScreenWidth(), H = GetScreenHeight();
    tape(W / 2 - 360, H / 2 - 140, 280, j->V * 1.944f, 10, 5, "KT", 0);
    tape(W / 2 + 290, H / 2 - 140, 280, -j->rb.pos.z * 3.281f, 100, 5, "FT", 1);
    DrawText(TextFormat("G %.1f", j->nz), W / 2 - 360, H / 2 + 166, 20, j->nz > 8 ? HR : HG);
    DrawText(TextFormat("M %.2f   AoA %.0f", j->mach, j->alpha / DEG2RAD), W / 2 - 360, H / 2 + 190, 16, HG);
    if (player) {
        const ViperMouseAim* m = &env.player_aim;
        DrawText(TextFormat("THR %3.0f%%%s", 100 * fminf(m->throttle, 1), m->throttle > 1 ? " AB" : ""), W / 2 + 290, H / 2 + 166, 18, m->throttle > 1 ? HY : HG);
        int x = W - 225, y = H - 106;
        hud_text(TextFormat("VULCAN %d", j->gun_rounds), x, y, 14, HG);
        /* the bar starts clear of the widest count this loadout can show, whatever the font */
        int bar_x = x + MeasureText(TextFormat("VULCAN %d", g_rack_gun), 14) + 12, bar_w = x + 200 - bar_x;
        DrawRectangleLines(bar_x, y + 3, bar_w, 7, (Color){ 140, 255, 170, 100 });
        DrawRectangle(bar_x + 1, y + 4, (int)((bar_w - 2) * vclampf((float)j->gun_rounds / (float)g_rack_gun, 0, 1)), 5, HG);
        missile_rack(x, y + 25, "AIM-9X", j->n_aim9, g_rack_ir, g_weapon_sel == VWPN_IR);
        missile_rack(x, y + 45, "AMRAAM", j->n_amraam, g_rack_radar, g_weapon_sel == VWPN_AAM);
        hud_text(TextFormat("FLARES %d", j->cm_charges), x, y + 61, 14, HG);
        if (m->speedbrake) hud_text("AIRBRAKE", x + 97, y + 61, 14, HY);
        if (j->ab > 0.1f) hud_text("AB", x + 180, y + 61, 14, HY);
    }
    /* RWR */
    ViperHud hud; viper_get_hud(&env, jet, &hud);
    int cx = 100, cy = H - 110, rr = 72;
    DrawCircle(cx, cy, (float)rr, (Color){ 0, 0, 0, 90 }); DrawCircleLines(cx, cy, (float)rr, HG); DrawCircleLines(cx, cy, rr * 0.5f, (Color){ 140, 255, 170, 70 });
    for (int k = 0; k < hud.n_rwr; k++) {
        const ViperHudRwr* w = &hud.rwr[k];
        float rad = rr * (w->state >= 2 ? 0.45f : 0.82f);
        int x = cx + (int)(rad * sinf(w->bearing)), y = cy - (int)(rad * cosf(w->bearing));
        Color c = w->state >= 3 ? HR : (w->state == 2 ? HY : HG);
        DrawText(w->is_missile ? "M" : (w->is_sam ? "S" : "29"), x - 6, y - 8, 16, c);
    }
    if (j->wow == 0 && viper_gcas_predict(j, &env.world)) DrawText("PULL UP", W / 2 - 60, H / 2 + 110, 30, HR);
}

enum { GRAPH_N = 20, GRAPH_IN = 12, GRAPH_OUT = 10 };
static ViperNetWeights graph_weights;
typedef struct {
    float encoder[VNN_MAX_O], hidden[VNN_MAX_H], spike[VNN_MAX_H];
    float input[GRAPH_IN], output[GRAPH_OUT];
    uint32_t tick;
    float age;
} GraphDisplay;
static GraphDisplay graph_display[VIPER_MAX_JETS];
/* the ten decisions the graph shows, as probability ranges of the policy heads (also read by the debug inspector) */
enum { GD_WPN = 0, GD_REF = VIPER_N_WPN, GD_EL = GD_REF+VIPER_N_REF+VIPER_N_DAZ,
       GD_SPEED = GD_EL+VIPER_N_DEL+VIPER_N_GFRAC, GD_CM = GD_SPEED+VIPER_N_SPEED+VIPER_N_FLOOR };
typedef struct { const char* label; int first, last, alternate; } GraphDecision;
static const GraphDecision GRAPH_DECISIONS[GRAPH_OUT] = {
    {"LEAD",GD_REF+REF_LEAD,GD_REF+REF_LEAD,-1},{"NOTCH L",GD_REF+REF_NOTCH_L,GD_REF+REF_NOTCH_L,-1},
    {"NOTCH R",GD_REF+REF_NOTCH_R,GD_REF+REF_NOTCH_R,-1},{"CRANK",GD_REF+REF_CRANK_L,GD_REF+REF_CRANK_R,-1},
    {"PUMP",GD_REF+REF_PUMP,GD_REF+REF_PUMP,-1},{"CLIMB",GD_EL+VIPER_DEL_ZERO+1,GD_EL+VIPER_N_DEL-1,-1},
    {"DIVE",GD_EL,GD_EL+VIPER_DEL_ZERO-1,-1},{"FIRE",GD_WPN+1,GD_WPN+VIPER_N_WPN-1,-1},
    {"FLARE",GD_CM+VCM_FLARE,GD_CM+VCM_FLARE,GD_CM+VCM_BOTH},{"MAX AB",GD_SPEED+SPD_MAXAB,GD_SPEED+SPD_MAXAB,-1}
};
static void graph_reset(void) {
    memset(graph_display, 0, sizeof graph_display);
}
static void graph_reset_jet(int jet) {
    memset(&graph_display[jet], 0, sizeof graph_display[jet]);
}

static void graph_top(const float* values, int count, int* indices) {
    unsigned char used[VNN_MAX_H] = {0};
    for (int n = 0; n < GRAPH_N; ++n) {
        int best = -1;
        for (int k = 0; k < count; ++k)
            if (!used[k] && (best < 0 || values[k] > values[best])) best = k;
        indices[n] = best;
        if (best >= 0) used[best] = 1;
    }
}

static void graph_link(Vector2 from, Vector2 to, Color accent, float strength, float phase) {
    float level = vclampf(strength,0,.85f);
    DrawLineV(from,to,Fade(accent,level));
    if (level > .035f && phase >= 0 && phase <= 1)
        DrawCircleV(Vector2Lerp(from,to,phase),1.35f,Fade(accent,level*(1.f-.42f*phase)));
}

static void graph_panel(int jet, int x, int y) {
    const ViperNetTrace* t = &gp.trace[jet];
    GraphDisplay* d = &graph_display[jet];
    int red = env.jets[jet].team != 0;
    Color accent = red ? (Color){255,95,72,255} : (Color){86,177,255,255};
    Color bright = red ? (Color){255,234,222,255} : (Color){225,244,255,255};
    DrawRectangle(x,y,330,gp.brainy[jet] && nn ? 236 : 64,(Color){12,16,22,199});
    DrawLine(x,y,x+330,y,Fade(accent,.8f));
    if (!gp.brainy[jet] || !nn) {
        DrawText(TextFormat("%s // SCRIPTED",g_callsign[jet]),x+12,y+8,16,bright);
        int ref = gp.last[jet][A_REF];
        const char* state = ref >= 0 && ref < VIPER_N_REF ? REF_NAMES[ref] : "HOLD";
        DrawText(TextFormat("SENSE  >  %s  >  ACT", state),x+12,y+35,15,accent);
        return;
    }
    DrawText(TextFormat("%s // NEURAL BRAIN",g_callsign[jet]),x+12,y+8,16,bright);
    if (!t->hidden_count) {
        DrawText("WAITING FOR INFERENCE",x+12,y+38,15,accent);
        return;
    }
    if (d->tick != gp.brain.tick[jet]) {
        d->tick = gp.brain.tick[jet];
        d->age = 0;
    } else {
        d->age += GetFrameTime();
    }
    float phase = d->age * 15.f;
    static const char* inputs[GRAPH_IN] = {"EGO ENERGY","G / AOA","ALT / TERR","BANDIT RNG","BANDIT ASP","CLOSURE","DLZ PKILL","RWR THREAT","MSL WARN","AMMO","CM","LOCK"};
    static const int own_fields[GRAPH_IN][3] = {
        {O_ES,O_KEAS,-1},{O_NZ,O_ALPHA,-1},{O_MSL,O_AGL,O_TTT},
        {-1,-1,-1},{-1,-1,-1},{-1,-1,-1},{-1,-1,-1},{-1,-1,-1},{-1,-1,-1},
        {O_INV,O_INV+1,O_INV+4},{O_PREV_CM,-1,-1},{O_DWELL,O_SUPREQ,-1}
    };
    const GraphDecision* outputs = GRAPH_DECISIONS;
    float f = 1.f-expf(-14.f*GetFrameTime()), lag = 1.f-expf(-8.f*GetFrameTime());
    float input[GRAPH_IN] = {0};
    for (int k = 0; k < GRAPH_IN; ++k)
        for (int v = 0; v < 3 && own_fields[k][v] >= 0; ++v)
            input[k] = fmaxf(input[k],fabsf(t->obs[own_fields[k][v]]));
    input[2] = fmaxf(fabsf(t->obs[O_MSL]),fabsf(t->obs[O_AGL]) / 3.0f);
    if (t->obs[O_TTT] > 0.0f)
        input[2] = fmaxf(input[2],1.0f-vclampf(t->obs[O_TTT],0,1));
    int target = t->action[A_TGT];
    for (int i = 0; i < VIPER_N_SLOTS; ++i) {
        const float* entity = t->obs + V2_OWN_DIM + i*V2_ENT_DIM;
        if (entity[E_VALID] < .5f) continue;
        if (i == target) {
            input[3] = fabsf(entity[E_LOGR]);
            input[4] = fabsf(entity[E_ASPSIN]);
            input[5] = fabsf(entity[E_CLOSURE]);
            input[6] = fmaxf(entity[E_PK_IR],entity[E_PK_AAM]);
        }
        input[7] = fmaxf(input[7],fabsf(entity[E_RWR]));
        if (entity[E_TYPE+ETYPE_MISSILE_IN] > .5f)
            input[8] = fmaxf(input[8],entity[E_TTICONF]);
    }
    const float display_scale[] = {1.1f,2.f,1.f,1.f,1.f,2.f,1.f,1.f,1.f,1.f,1.f,1.f};
    for (int k = 0; k < GRAPH_IN; ++k) {
        float normalized = vclampf(input[k]*display_scale[k],0,1);
        d->input[k] += (normalized-d->input[k])*f;
    }
    for (int k = 0; k < t->encoder_count; ++k) d->encoder[k] += (fabsf(t->encoder[k])-d->encoder[k])*f;
    for (int k = 0; k < t->hidden_count; ++k) {
        d->hidden[k] += (fabsf(t->hidden[k])-d->hidden[k])*lag;
        d->spike[k] += (t->hidden_delta[k]-d->spike[k])*f;
    }
    const float* probability = t->probability+VIPER_N_TGT;
    float live_probability[GRAPH_OUT];
    for (int k = 0; k < GRAPH_OUT; ++k) {
        float value = 0;
        for (int p = outputs[k].first; p <= outputs[k].last; ++p) value += probability[p];
        if (outputs[k].alternate >= 0) value += probability[outputs[k].alternate];
        live_probability[k] = value;
        d->output[k] += (value-d->output[k])*lag;
    }
    int encoder[GRAPH_N], hidden[GRAPH_N];
    graph_top(d->encoder,t->encoder_count,encoder);
    graph_top(d->hidden,t->hidden_count,hidden);
    DrawText("INPUT",x+12,y+32,11,bright);
    DrawText("ENC",x+103,y+32,11,bright);
    DrawText("GRU",x+162,y+32,11,bright);
    DrawText("DECISION",x+219,y+32,11,bright);
    float attention_input = 0;
    for (int k = 0; k < GRAPH_IN; ++k) {
        if (d->input[k] < .03f) continue;
        if (own_fields[k][0] < 0) {
            // The sensor bus represents inputs entering cross-attention.
            // No fixed encoder weight exists for an entity-group feature.
            graph_link((Vector2){x+89.f,y+52.f+k*15},
                       (Vector2){x+98.f,y+134.f},accent,d->input[k]*.65f,phase);
            attention_input = fmaxf(attention_input,d->input[k]);
            continue;
        }
        float strengths[GRAPH_N] = {0};
        for (int n = 0; n < GRAPH_N && encoder[n] >= 0; ++n) {
            for (int v = 0; v < 3 && own_fields[k][v] >= 0; ++v)
                strengths[n] += graph_weights.own_to_encoder[encoder[n]][own_fields[k][v]];
        }
        float maximum = 0;
        for (int n = 0; n < GRAPH_N; ++n) maximum = fmaxf(maximum,strengths[n]);
        for (int edge = 0; edge < 3 && maximum > 0; ++edge) {
            int best = 0;
            for (int n = 1; n < GRAPH_N; ++n)
                if (strengths[n] > strengths[best]) best = n;
            if (strengths[best] <= 0) break;
            graph_link((Vector2){x+89.f,y+52.f+k*15},
                       (Vector2){x+113.f,y+51.f+best*9},accent,
                       .75f*d->input[k]*strengths[best]/maximum,phase);
            strengths[best] = 0;
        }
    }
    if (attention_input > .03f)
        DrawCircle(x+98,y+134,2,Fade(bright,attention_input));
    for (int n = 0; n < GRAPH_N; ++n) {
        int h = hidden[n];
        if (h >= 0) {
            int best = -1; float strength = 0;
            for (int k = 0; k < GRAPH_N && encoder[k] >= 0; ++k) {
                float s = graph_weights.encoder_to_hidden[h][encoder[k]]*d->encoder[encoder[k]];
                if (s > strength) { strength = s; best = k; }
            }
            if (best >= 0) graph_link((Vector2){x+113.f,y+51.f+best*9},
                                     (Vector2){x+171.f,y+51.f+n*9},accent,strength*(2.5f/VNN_TRACE_WEIGHT_SCALE),phase-.8f);
        }
    }
    for (int k = 0; k < GRAPH_OUT; ++k) {
        int best = -1; float strength = 0;
        for (int n = 0; n < GRAPH_N && hidden[n] >= 0; ++n) {
            int h = hidden[n];
            float s = 0;
            for (int p = outputs[k].first; p <= outputs[k].last; ++p)
                s += probability[p]*graph_weights.hidden_to_head[p][h];
            if (outputs[k].alternate >= 0) s += probability[outputs[k].alternate]*graph_weights.hidden_to_head[outputs[k].alternate][h];
            s *= d->hidden[h];
            if (s > strength) { strength = s; best = n; }
        }
        if (best >= 0) graph_link((Vector2){x+171.f,y+51.f+best*9},
                                 (Vector2){x+214.f,y+53.f+k*18},accent,strength*(3.f/VNN_TRACE_WEIGHT_SCALE),phase-1.6f);
    }
    for (int n = 0; n < GRAPH_N; ++n) {
        if (encoder[n] >= 0) DrawCircle(x+113,y+51+n*9,2.2f,ColorLerp(Fade(accent,.32f),bright,vclampf(d->encoder[encoder[n]],0,1)));
        if (hidden[n] >= 0) {
            int h = hidden[n];
            float spike = vclampf(d->spike[h]*2.f,0,1);
            DrawCircle(x+171,y+51+n*9,2.1f+spike,ColorLerp(Fade(accent,.35f),bright,vclampf(d->hidden[h]+spike,0,1)));
        }
    }
    for (int k = 0; k < GRAPH_IN; ++k) {
        DrawText(inputs[k],x+12,y+47+k*15,10,bright);
        DrawCircle(x+89,y+52+k*15,2,ColorLerp(Fade(accent,.25f),bright,vclampf(d->input[k],0,1)));
    }
    for (int k = 0; k < GRAPH_OUT; ++k) {
        int yy = y+48+k*18;
        DrawText(outputs[k].label,x+219,yy,11,bright);
        int percent = (int)roundf(live_probability[k]*100);
        DrawText(TextFormat("%d%%",percent),x+293,yy,11,bright);
        DrawRectangle(x+219,yy+12,96,2,Fade(accent,.19f));
        DrawRectangle(x+219,yy+12,(int)(96*d->output[k]),2,accent);
    }
}

/* ------------------------------------------------------------------ menus */
static int ui_last_hover = -1;
static int ui_feedback(Rectangle r, int hover) {
    int id = (int)r.x * 4099 + (int)r.y * 131 + (int)r.width;
    if (hover && id != ui_last_hover) { audio_ui_hover(); ui_last_hover = id; }
    if (hover && viewer_mouse_pressed()) { audio_ui_click(); return 1; }
    return 0;
}
static int button(Rectangle r, const char* label, const char* sub, int selected) {
    Vector2 m = viewer_mouse();
    int hover = CheckCollisionPointRec(m, r);
    dbg_ui(label, DBG_BUTTON, r, 20, 16, (int)r.width - 16);
    DrawRectangleRec(r, selected ? (Color){ 60, 120, 200, 200 } : hover ? (Color){ 40, 70, 110, 200 } : (Color){ 10, 20, 32, 190 });
    DrawRectangleLinesEx(r, 1, hover || selected ? (Color){ 150, 210, 255, 255 } : (Color){ 255, 255, 255, 50 });
    DrawText(label, (int)r.x + 16, (int)r.y + (sub ? 8 : (int)r.height / 2 - 10), 20, RAYWHITE);
    if (sub) DrawText(sub, (int)r.x + 16, (int)r.y + 32, 14, (Color){ 180, 200, 220, 255 });
    return ui_feedback(r, hover);
}

/* horizontal drag slider, 0..1; returns 1 when released after a change */
static int slider(Rectangle r, const char* label, float* value) {
    static int dragging;
    Vector2 m = viewer_mouse();
    int hover = CheckCollisionPointRec(m, r), id = (int)r.y + 1, released = 0;
    if (hover && viewer_mouse_pressed()) { dragging = id; audio_ui_click(); }
    if (dragging == id) {
        *value = vclampf((m.x - (r.x + 270)) / (r.width - 290), 0.0f, 1.0f);
        if (!viewer_mouse_down()) { dragging = 0; released = 1; }
    }
    dbg_ui(label, DBG_SLIDER, r, 17, 16, 254);
    DrawRectangleRec(r, (Color){ 10, 20, 32, 190 });
    DrawRectangleLinesEx(r, 1, hover || dragging == id ? (Color){ 150, 210, 255, 255 } : (Color){ 255, 255, 255, 50 });
    DrawText(TextFormat("%s  %d%%", label, (int)(*value * 100 + 0.5f)), (int)r.x + 16, (int)r.y + (int)r.height / 2 - 8, 17, RAYWHITE);
    int tx = (int)r.x + 270, tw = (int)r.width - 290, cy = (int)(r.y + r.height / 2);
    DrawRectangle(tx, cy - 1, tw, 2, (Color){ 255, 255, 255, 80 });
    DrawRectangle(tx, cy - 1, (int)(tw * *value), 3, RAYWHITE);
    DrawRectangle(tx + (int)(tw * *value) - 3, cy - 9, 7, 18, RAYWHITE);
    return released;
}

static int menu_action(Rectangle area, const char* label, int accent, float* slide) {
    int hover = CheckCollisionPointRec(viewer_mouse(), area);
    float target = hover ? 8.0f : 0.0f;
    if (slide) {
        *slide += (target - *slide) * (1.0f - expf(-18.0f * GetFrameTime()));
        target = *slide;
    }
    dbg_ui(label, DBG_BUTTON, area, 20, 22, (int)area.width - 44);
    Color color = accent ? (Color){ 255, 186, 78, 255 } : (Color){ 117, 227, 246, 255 };
    DrawRectangleRec(area, (Color){ 8, 14, 22, (unsigned char)(hover || accent ? 184 : 130) });
    DrawRectangleLinesEx(area, 1, (Color){ 140, 195, 225, 64 });
    if (hover || accent) {
        DrawRectangle((int)area.x - 3, (int)area.y + 4, 9, (int)area.height - 8, Fade(color, .15f));
        DrawRectangle((int)area.x, (int)area.y + 4, 3, (int)area.height - 8, color);
    }
    DrawText(label, (int)(area.x + 14 + target), (int)(area.y + (area.height - 20) * .5f), 20,
             RAYWHITE);
    if (hover || accent) DrawText(">", (int)(area.x + area.width - 22), (int)(area.y + 12), 18, color);
    return ui_feedback(area, hover);
}

static int editorial_button(Rectangle area, const char* label, int selected, int size) {
    int hover = CheckCollisionPointRec(viewer_mouse(), area);
    while (size > 9 && MeasureText(label,size) > area.width-20) --size;
    dbg_ui(label, DBG_BUTTON, area, size, 12, (int)area.width - 12);
    if (hover || selected) DrawRectangleRec(area, RAYWHITE);
    DrawText(label, (int)area.x + 12, (int)(area.y + (area.height - size) * .5f),
             size, hover || selected ? (Color){24,24,27,255} : RAYWHITE);
    return ui_feedback(area, hover);
}

#include "viewer_controls.inc"

static const char* mmss(float t) { return t > 0 ? TextFormat("%d:%02d", (int)t / 60, (int)t % 60) : "--:--"; }

/* monochrome record badge under each mode on the sortie briefing */
static void rank_badge(int x, int y, int mode, int selected) {
    const ModeRecord* r = &g_profile[mode];
    unsigned char a = selected ? 255 : 150;
    Color ink = { 240, 242, 245, a };
    if (r->rank == RANK_S) { DrawRectangle(x, y, 28, 28, ink); DrawText("S", x + 14 - MeasureText("S", 20) / 2, y + 4, 20, (Color){ 20, 20, 24, 255 }); }
    else {
        const char* letter = r->rank == RANK_NONE ? "-" : RANK_NAMES[r->rank];
        DrawRectangleLines(x, y, 28, 28, ink); DrawText(letter, x + 14 - MeasureText(letter, 20) / 2, y + 4, 20, ink);
    }
    DrawText(TextFormat("BEST %s", mmss(r->best_time)), x + 36, y + 1, 11, ink);
    DrawText(TextFormat("STREAK %d", r->streak), x + 36, y + 15, 11, ink);
}

/* OpenStreetMap's licence asks for a visible credit where its map is shown, and the other island datasets ask for theirs.
 * Drawn in the bottom-right corner of the main menu (the first screen, with the island behind it) and of the pause menu;
 * the full terms are in CREDITS.txt. */
static void map_credit(void) {
    if (!world_is_island()) return;
    static const char* lines[] = {
        "Map data \xC2\xA9 OpenStreetMap contributors, Overture Maps (ODbL)  /  openstreetmap.org/copyright",
        "Land cover \xC2\xA9 ESA WorldCover (CC BY 4.0)  /  Terrain \xC2\xA9 Copernicus DEM, DLR and Airbus" };
    int W = GetScreenWidth(), H = GetScreenHeight(), size = 11, wide = 0, face = g_display_face;
    g_display_face = 0;                                  /* the plainer face: the menu's display face is thin at this size */
    for (int k = 0; k < 2; ++k) { int w = MeasureText(lines[k], size); if (w > wide) wide = w; }
    DrawRectangle(W - wide - 24, H - 42, wide + 16, 34, (Color){ 4, 8, 14, 170 });    /* readable over bright sky */
    for (int k = 0; k < 2; ++k)
        DrawText(lines[k], W - 16 - MeasureText(lines[k], size), H - 38 + 15 * k, size, (Color){ 214, 224, 232, 225 });
    g_display_face = face;
}

static Rectangle g_launch_rect;
static void menu_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    int x = 48, title_y = H < 680 ? 22 : 52, y = title_y + 124;
    static int focus;
    static float active_y;
    static float briefing_open;
    if (g_menu_page == 0) {
        const char* entries[] = {"SORTIE", "SPECTATE", "CONTROLS", "SETTINGS", "QUIT"};
        briefing_open = 0;
        DrawText("VIPER", x, title_y, 44, RAYWHITE);
        DrawLine(x, title_y + 69, x + 206, title_y + 69, RAYWHITE);
        DrawText("A I R   S U P E R I O R I T Y", x, title_y + 81, 15, RAYWHITE);
        if (IsKeyPressed(KEY_UP)) focus = (focus + 4) % 5;
        if (IsKeyPressed(KEY_DOWN)) focus = (focus + 1) % 5;
        for (int k = 0; k < 5; ++k) {
            Rectangle row = {(float)x, (float)(y + k*50), 206, 36};
            if (CheckCollisionPointRec(viewer_mouse(), row) && Vector2LengthSqr(GetMouseDelta()) > 0) focus = k;
        }
        if (!active_y) active_y = (float)y;
        active_y += ((float)(y+focus*50)-active_y)*(1.0f-expf(-22.0f*GetFrameTime()));
        DrawRectangle(x, (int)active_y, 206, 36, RAYWHITE);
        for (int k = 0; k < 5; ++k) {
            Rectangle row = {(float)x, (float)(y + k*50), 206, 36};
            Color ink = fabsf(active_y-row.y) < 13 ? (Color){24,24,27,255} : RAYWHITE;
            DrawText(entries[k], x+12, (int)row.y+9, 18, ink);
            dbg_ui(entries[k], DBG_ROW, row, 18, 12, 206 - 12);
            if (ui_feedback(row, CheckCollisionPointRec(viewer_mouse(),row)) ||
                (focus == k && viewer_enter_pressed())) {
                if (k == 4) g_quit = 1;
                else if (k == 2) controls_open(CONTROLS_REFERENCE);
                else g_menu_page = k == 0 ? 1 : k == 1 ? 3 : 2;
                break;
            }
        }
        map_credit();
    } else if (g_menu_page == 1 || g_menu_page == 3) {
        int spectate = g_menu_page == 3;
        int width = W - 2*x;
        int panel_h = 222, final_y = H - panel_h - 30;
        briefing_open += (1.0f-briefing_open)*(1.0f-expf(-16.0f*GetFrameTime()));
        int top = final_y + (int)((1.0f-briefing_open)*52);
        DrawRectangle(x, top, width, panel_h, (Color){25,25,28,224});
        DrawText(spectate ? "SPECTATE BRIEFING" : "SORTIE BRIEFING", x+18, top+14, 20, RAYWHITE);
        DrawText("MODE", x+18, top+52, 15, LIGHTGRAY);
        if (!spectate) DrawText("RECORD", x+18, top+95, 15, LIGHTGRAY);
        DrawText("OPPONENT", x+18, top+138, 15, LIGHTGRAY);
        int cell = (width-140)/MODE_COUNT;
        if (cell > 168) cell = 168;
        const char* difficulty[] = {"ROOKIE", "VETERAN", "NEURAL ACE"};
        const char* matchup[] = {"BRAIN VS BRAIN", "BRAIN VS SCRIPTED"};
        for (int k = 0; k < MODE_COUNT; ++k) {
            Rectangle item = {(float)(x+112+k*cell), (float)(top+46), (float)(cell-4), 30};
            if (editorial_button(item, MODE_NAMES[k], g_mode == k, 15)) g_mode = k;
            if (!spectate) rank_badge(x+112+k*cell+4, top+88, k, g_mode == k);
        }
        if (g_mode == MODE_GAUNTLET) {
            DrawText(TextFormat("%s  >  %s  >  %s", ACES[0].name, ACES[1].name, ACES[2].name), x+124, top+137, 16, RAYWHITE);
            DrawText("THREE WAVES / ONE LIFE / REPAIR BETWEEN WAVES", x+124, top+164, 11, LIGHTGRAY);
        } else {
            for (int k = 0; k < 3; ++k) {
                Rectangle item = {(float)(x+112+k*cell), (float)(top+131), (float)(cell-4), 30};
                if (spectate) {
                    if (k < 2 && editorial_button(item, matchup[k], g_spec_red_script == k, 15)) g_spec_red_script = k;
                } else if (editorial_button(item, difficulty[k], g_diff == k, 15)) g_diff = k;
            }
            if (g_mode == MODE_FURBALL)
                DrawText(spectate ? "FOUR SHIPS: VIPER-1 + VIPER-2  VS  CRIMSON-1 + CRIMSON-2" : "WINGMAN VIPER-2: NEURAL  |  BANDITS: CRIMSON-1 + CRIMSON-2",
                         x+112, top+172, 11, LIGHTGRAY);
        }
        if (width >= 1090) {
            int map_x = x+width-235, map_y = top+17, ships = g_mode == MODE_FURBALL ? 2 : 1;
            DrawRectangleLines(map_x,map_y,217,89,(Color){151,211,255,115});
            DrawText("ENTRY GEOMETRY",map_x+9,map_y+8,11,RAYWHITE);
            DrawLine(map_x+39,map_y+46,map_x+177,map_y+46,(Color){151,211,255,108});
            for (int k = 0; k < ships; ++k) {
                int dy = k * 13;
                DrawLine(map_x+39,map_y+46+dy,map_x+65,map_y+33+dy,(Color){124,213,255,255});
                DrawLine(map_x+177,map_y+46+dy,map_x+151,map_y+59+dy,(Color){255,101,93,255});
                DrawCircle(map_x+39,map_y+46+dy,3,(Color){124,213,255,255});
                DrawCircle(map_x+177,map_y+46+dy,3,(Color){255,101,93,255});
            }
            const char* entry = g_mode == MODE_GAUNTLET ? "13 KM, THEN 12 KM PER WAVE" :
                TextFormat("%d KM  /  %.2f KM NOMINAL ALT",g_mode==MODE_BVR?32:13,
                           (4500.f+(float)((seed+1)%1000))*.001f);
            DrawText(entry,map_x+9,map_y+74,10,LIGHTGRAY);
        }
        g_launch_rect = (Rectangle){(float)(x+width-174),(float)(top+panel_h-42),156,32};
        if (editorial_button(g_launch_rect,
                             "LAUNCH [ENTER]", 1, 18) || viewer_enter_pressed()) {
            audio_ui_confirm();
            if (!spectate && !g_skip_brief && !g_brief_seen) controls_open(CONTROLS_PREFLIGHT);
            else viewer_reset_match(g_mode, spectate ? DIFF_ACE : g_diff, spectate, ST_COUNTDOWN);
        }
        DrawText("BACK [ESC]", x+18, top+panel_h-22, 14, LIGHTGRAY);
    } else {
        char b[64];
        #define ROW(n, wide) (Rectangle){ (float)x, (float)(y + (n) * 48), (float)(wide), 42 }
        snprintf(b, sizeof b, "MOUSE SENSITIVITY  %.2f", g_sens);
        if (button(ROW(0, 420), b, NULL, 0)) g_sens = g_sens >= 2.0f ? 0.4f : g_sens + 0.2f;
        if (button(ROW(1, 420), g_invert ? "INVERT Y  ON" : "INVERT Y  OFF", NULL, 0)) g_invert ^= 1;
        snprintf(b, sizeof b, "FIELD OF VIEW  %.0f", g_fov);
        if (button(ROW(2, 420), b, NULL, 0)) g_fov = g_fov >= 80 ? 50 : g_fov + 5;
        if (button(ROW(3, 420), g_tele ? "AI TELEMETRY  SHOWN" : "AI TELEMETRY  HIDDEN", NULL, 0)) { g_tele ^= 1; g_tele_user_override = 1; }
        snprintf(b, sizeof b, "LIGHTING  %s", PRESETS[preset_i].name);
        if (button(ROW(4, 420), b, NULL, 0)) preset_i = (preset_i + 1) % 3;
        if (button(ROW(5, 150), bloom_on ? "BLOOM  ON" : "BLOOM  OFF", NULL, 0)) bloom_on ^= 1;
        if (button((Rectangle){ (float)(x + 156), (float)(y + 5 * 48), 264, 42 }, g_fullscreen ? "FULLSCREEN  ON" : "FULLSCREEN  OFF", NULL, 0)) viewer_toggle_fullscreen();
        snprintf(b, sizeof b, "MASTER  %d%%", (int)(g_vol_master * 100 + 0.5f));
        if (button(ROW(6, 207), b, NULL, 0)) g_vol_master = g_vol_master >= 0.99f ? 0.0f : g_vol_master + 0.1f;
        snprintf(b, sizeof b, "SFX  %d%%", (int)(g_vol_sfx * 100 + 0.5f));
        if (button((Rectangle){ (float)(x + 213), (float)(y + 6 * 48), 207, 42 }, b, NULL, 0)) g_vol_sfx = g_vol_sfx >= 0.99f ? 0.0f : g_vol_sfx + 0.1f;
        if (slider(ROW(7, 420), "MUSIC / AMBIENCE", &g_vol_music)) profile_save();
        #undef ROW
        if (menu_action((Rectangle){ (float)x, (float)y + 392, 118, 42 }, "BACK", 0, NULL)) g_menu_page = 0;
        if (editorial_button((Rectangle){ (float)x + 130, (float)y + 398, 160, 30 }, g_radio_enabled ? "TACTICAL RADIO ON" : "TACTICAL RADIO OFF", g_radio_enabled, 12)) g_radio_enabled ^= 1;
        DrawRectangle(x + 298, y + 398, 122, 30, (Color){ 10, 20, 32, 205 });
        if (editorial_button((Rectangle){ (float)x + 298, (float)y + 398, 122, 30 }, "CONTROLS [F1]", 0, 12)) controls_open(CONTROLS_REFERENCE);
    }
}

static void pause_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    DrawRectangle(0, 0, W, H, (Color){ 0, 0, 0, 150 });
    DrawText("PAUSED", W / 2 - MeasureText("PAUSED", 48) / 2, H / 2 - 190, 48, RAYWHITE);
    int x = W / 2 - 160, y = H / 2 - 120;
    if (button((Rectangle){ (float)x, (float)y, 320, 48 }, "RESUME", NULL, 0)) { g_state = g_count > 0 ? ST_COUNTDOWN : ST_PLAYING; if (!g_spectate) viewer_cursor(0); }
    if (button((Rectangle){ (float)x, (float)(y + 58), 320, 48 }, "RESTART SORTIE", NULL, 0)) { seed--; viewer_reset_match(g_mode, g_diff, g_spectate, ST_COUNTDOWN); }
    if (button((Rectangle){ (float)x, (float)(y + 116), 320, 48 }, "SWITCH TO SPECTATE", NULL, 0)) viewer_reset_match(g_mode, g_diff, 1, ST_COUNTDOWN);
    if (button((Rectangle){ (float)x, (float)(y + 174), 320, 48 }, "MAIN MENU", NULL, 0)) viewer_reset_match(g_mode, DIFF_ACE, 1, ST_MENU);
    if (button((Rectangle){ (float)x, (float)(y + 232), 320, 48 }, "CONTROLS  [F1]", NULL, 0)) controls_open(CONTROLS_REFERENCE);
    if (button((Rectangle){ (float)x, (float)(y + 290), 320, 48 }, "QUIT", NULL, 0)) g_quit = 1;
    map_credit();
}

static void debrief_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    DrawRectangleGradientH(0, 0, W * 2 / 3, H, (Color){ 3, 9, 15, 224 }, (Color){ 3, 9, 15, 0 });
    Color c = !strcmp(g_result, "VICTORY") || !strcmp(g_result, "BLUE WINS") ? RAYWHITE : (!strcmp(g_result, "DRAW") ? RAYWHITE : (Color){231,67,61,255});
    int rows = 2 + (g_mode == MODE_GAUNTLET) + (g_spectate ? 0 : 3);
    int x=W/24,y=H/2-190,w=400,h=104+34*rows;
    DrawRectangleRec((Rectangle){(float)x,(float)y,(float)w,(float)h}, (Color){24,24,27,219});
    Color accent=c;
    DrawRectangle(x,y,w,3,accent);
    DrawText(g_result,x+18,y+15,40,c);
    DrawText(TextFormat("%s  /  %s",MODE_NAMES[g_mode],g_spectate?"SPECTATE":g_mode==MODE_GAUNTLET?"ACE LADDER":DIFF_NAMES[g_diff]),x+18,y+62,13,LIGHTGRAY);
    if (!g_spectate && g_rank >= 0) {
        DrawRectangleLines(x+w-76,y+16,58,58,RAYWHITE);
        DrawText(RANK_NAMES[g_rank],x+w-47-MeasureText(RANK_NAMES[g_rank],44)/2,y+23,44,RAYWHITE);
        if (g_new_best) DrawText("NEW BEST",x+w-47-MeasureText("NEW BEST",10)/2,y+78,10,(Color){255,205,110,255});
    }
    int row_y=y+94, label_x=x+18;
    #define DROW(label,value) do { const char* value_text=(value); DrawText(label,label_x,row_y,13,(Color){153,174,187,255}); g_mono=1; int value_width=MeasureText(value_text,15); DrawText(value_text,x+w-18-value_width,row_y,15,RAYWHITE); g_mono=0; DrawLine(x+16,row_y+24,x+w-16,row_y+24,(Color){150,185,201,46}); row_y+=34; } while(0)
    DROW("MATCH TIME",TextFormat("%d:%02d",(int)g_end_t/60,(int)g_end_t%60));
    DROW("OUTCOME",g_cause[0]?g_cause:"-");
    if (g_mode==MODE_GAUNTLET) DROW("LADDER",TextFormat("WAVE %d/3  %s",g_wave,ACES[g_wave-1].name));
    if(!g_spectate) {
        DROW("SHOTS / HITS",TextFormat("%d / %d",g_shots,g_hits));
        DROW("PEAK G",TextFormat("%.1f",g_peak_g));
        DROW("WIN STREAK",TextFormat("%d  (BEST %d)",g_profile[g_mode].streak,g_profile[g_mode].best_streak));
    }
    #undef DROW
    int button_y=y+h+18;
    if (editorial_button((Rectangle){(float)x,(float)(button_y+53),400,42},"REPLAY THEATER  [V]",0,18) ||
        IsKeyPressed(KEY_V)) {
        replay_open(0);
        return;
    }
    if (editorial_button((Rectangle){ (float)x, (float)button_y, 185, 46 }, "REMATCH  [R]", 1, 18) || IsKeyPressed(KEY_R)) {
        viewer_reset_match(g_mode, g_diff, g_spectate, ST_COUNTDOWN);
    } else if (editorial_button((Rectangle){ (float)x + 195, (float)button_y, 205, 46 }, "MAIN MENU  [M]", 0, 18) || IsKeyPressed(KEY_M)) {
        viewer_reset_match(g_mode, DIFF_ACE, 1, ST_MENU);
    }
}

/* wave / kill banners: wipe in under the heading tape, hold, fade */
static void banner_draw(void) {
    if (g_banner_t >= g_banner_life) return;
    int W = GetScreenWidth();
    float in = vclampf(g_banner_t / 0.3f, 0, 1), out = vclampf((g_banner_life - g_banner_t) / 0.5f, 0, 1);
    in = in * in * (3.0f - 2.0f * in);
    int y = 132, half = (int)((MeasureText(g_banner, 26) / 2 + 60) * in);
    DrawRectangle(W / 2 - half, y - 10, half * 2, 66, (Color){ 5, 10, 18, (unsigned char)(150 * out) });
    DrawRectangle(W / 2 - half, y - 10, half * 2, 2, Fade(g_banner_col, out));
    DrawRectangle(W / 2 - half, y + 54, half * 2, 2, Fade(g_banner_col, out));
    if (in < 0.85f) return;
    DrawText(g_banner, W / 2 - MeasureText(g_banner, 26) / 2, y, 26, Fade(g_banner_col, out));
    DrawText(g_banner_sub, W / 2 - MeasureText(g_banner_sub, 13) / 2, y + 34, 13, Fade(RAYWHITE, .85f * out));
}

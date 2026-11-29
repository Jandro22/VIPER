/* viewer_game.inc - included by viper_viewer.c: the 1v1 neural-AI dogfight showcase.
 *   states: MENU (live AI-vs-AI cinematic behind the menu) -> COUNTDOWN (3 s, weapons held) -> PLAYING <-> PAUSED -> DEBRIEF;
 *   modes: WVR dogfight (9 km neutral merge, Fox-2 + guns), BVR to merge (32 km, full loadout), Ace Gauntlet (mixed arena);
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
enum { ST_MENU = 0, ST_COUNTDOWN, ST_PLAYING, ST_PAUSED, ST_DEBRIEF, ST_KILLCAM };
enum { MODE_WVR = 0, MODE_BVR, MODE_GAUNTLET };
enum { DIFF_ROOKIE = 0, DIFF_VETERAN, DIFF_ACE };
static const char* MODE_NAMES[3] = { "WVR DOGFIGHT", "BVR TO MERGE", "ACE GAUNTLET" };
static const char* MODE_DESC[3] = { "Guns & Fox-2, 9 km neutral merge", "Full loadout, 32 km neutral", "Mountain canyon, mixed threats" };
static const char* DIFF_NAMES[3] = { "ROOKIE", "VETERAN", "VIPER NEURAL ACE" };
static const char* DIFF_DESC[3] = { "Scripted red", "Neural pilot, 0.6 s reaction latency", "Neural pilot unleashed" };

static int g_state = ST_MENU, g_weapon_sel_unused, g_mode = MODE_WVR, g_diff = DIFF_ACE, g_spectate = 0, g_spec_red_script = 0, g_menu_page = 0;
static int g_debug = 0, g_tele = 0, g_tele_user_override = 0, g_invert = 0, g_spec_cam = 0, g_zoom;
static int g_player_cam, g_rack_ir, g_rack_radar;
static int g_radio_enabled = 1, radio_state;
static float radio_until, radio_next;
static const char* radio_line;
static int g_seeker_state, g_seeker_target = -1;
static int g_seeker_weapon = -1;
static float g_seeker_dwell, g_hit_until;
static int g_hit_flash;
static unsigned int g_hit_serial;
static float g_sens = 1.0f, g_fov = 62.0f, g_count = 0.0f, g_match_t = 0.0f, g_end_t = -1.0f, g_cur_fov = 62.0f;
static const char* g_result = NULL;
static char g_cause[64];
static int g_shots, g_hits, g_quit;
static float g_peak_g, g_gun_fired_t = -99.0f;
static float g_closest_merge, aftermath_t, aftermath_smoke;
static int aftermath_valid;
static Vector3 aftermath_origin, aftermath_velocity;
static Quat aftermath_attitude;

/* ------------------------------------------------------------------ AI pilots */
typedef struct {
    ViperBrainPilot brain;
    uint8_t brainy[VIPER_MAX_JETS], latency[VIPER_MAX_JETS];
    int32_t hist[VIPER_MAX_JETS][4][VIPER_ACT_BRANCHES]; int hist_n[VIPER_MAX_JETS];
    int32_t last[VIPER_MAX_JETS][VIPER_ACT_BRANCHES];
    float yaw_prev[VIPER_MAX_JETS], turn_s[VIPER_MAX_JETS], brk[VIPER_MAX_JETS], cool[VIPER_MAX_JETS];
    int turn_sign[VIPER_MAX_JETS], gun_prev[VIPER_MAX_JETS], hold;
    float quiet_s;                                     /* seconds without a missile in the air or a gun burst */
} GamePilot;
static GamePilot gp;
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

static void game_hook(ViperEnv* e, int jet, int32_t* act, void* user) {
    (void)user;
    if (gp.brainy[jet]) viper_brain_hook(e, jet, act, &gp.brain); else viper_autopilot_action(e, jet, act);
    int L = gp.latency[jet];
    if (L > 0) {                                                       /* reaction latency: act on what it decided L ticks ago */
        int32_t now[VIPER_ACT_BRANCHES]; memcpy(now, act, sizeof(now));
        if (gp.hist_n[jet] < L) { memcpy(gp.hist[jet][gp.hist_n[jet]++], now, sizeof(now)); }
        else { memcpy(act, gp.hist[jet][0], sizeof(now)); memmove(gp.hist[jet][0], gp.hist[jet][1], sizeof(gp.hist[jet][0]) * (size_t)(L - 1)); memcpy(gp.hist[jet][L - 1], now, sizeof(now)); }
    }
    if (gp.brainy[jet]) stalemate_breaker(e, jet, act);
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
    j->n_amraam = (int16_t)amraam; j->n_aim9 = (int16_t)aim9; j->gun_rounds = 510; j->n_harm = 0; j->n_bomb = 0;
    j->throttle_cmd = 0.9f; j->power = 0.9f;
    viper_jet_refresh(j, &env.world); viper_flcs_prime(j);
    viper_fpec_reset(&env.fpec[i], j); viper_fcc_reset(&env, i);
}

static void duel_start(int mode, int diff, int spectate) {
    g_mode = mode; g_diff = diff; g_spectate = spectate;
    scen_idx = mode == MODE_BVR ? SCEN_BVR : (mode == MODE_WVR ? SCEN_WVR : SCEN_MIXED); level = mode == MODE_GAUNTLET ? 3 : 2;
    seed++;
    use_nn = 0; red_nn = 0;
    sim_reset();
    showcase_terrain_apply();
    if (mode != MODE_GAUNTLET) {
        int red = -1;
        for (int i = 1; i < env.n_jets; i++) if (env.jets[i].team == 1 && red < 0) red = i; else if (i != 0) env.jets[i].alive = 0;
        float sep = mode == MODE_WVR ? 13000.0f : 32000.0f;
        float x0 = env.jets[0].rb.pos.x, y0 = env.jets[0].rb.pos.y, hdg = (float)(seed % 360) * DEG2RAD;
        float top = 0.0f;                                              /* clear the highest ground on the way */
        for (float t = -0.4f; t <= 1.4f; t += 0.02f) top = fmaxf(top, viper_ground_height(&env.world, x0 + cosf(hdg) * sep * t, y0 + sinf(hdg) * sep * t));
        float alt = fmaxf(4500.0f + (float)(seed % 1000), top + 1800.0f);
        /* bracket entry: both jets point 35-45 deg off the line of sight, to opposite sides, so neither starts in the
         * other's lock cone; the 3 s hold keeps seekers cold, and both must turn in to earn the first lock */
        float off = (35.0f + (float)(seed % 11)) * DEG2RAD * ((seed & 1) ? 1.0f : -1.0f);
        int am = mode == MODE_BVR ? 4 : 0;
        place_jet(0, x0, y0, alt, hdg + off, am, WVR_AIM9);
        if (red >= 0) place_jet(red, x0 + cosf(hdg) * sep, y0 + sinf(hdg) * sep, alt, hdg + PI_F + off, am, WVR_AIM9);
        for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive) {
            int o = i == 0 ? red : 0;
            if (o >= 0) { env.agent[i].intent.mode = MODE_ENGAGE_AIR; env.agent[i].intent.roe = 1; env.agent[i].intent.wp = env.jets[o].rb.pos; env.agent[i].intent.des_alt = alt; env.agent[i].intent.des_speed = 221; }
        }
    }
    snapshot_prev();
    memset(&gp, 0, sizeof(gp));
    viper_brain_pilot_init(&gp.brain, nn);
    for (int i = 0; i < VIPER_MAX_JETS; i++) {
        int blue = env.jets[i].team == 0;
        gp.brainy[i] = nn && (blue ? spectate : (spectate ? !g_spec_red_script : diff != DIFF_ROOKIE));
        gp.latency[i] = (!blue && !spectate && diff == DIFF_VETERAN) ? 3 : 0;
    }
    gp.hold = 1;
    env.live_accum = 0; env.live_phase = 0; env.max_ticks = 100000000u;
    env.player_jet = spectate ? 255 : 0;
    viper_mouseaim_reset(&env.player_aim, &env.jets[0]); env.player_aim.enabled = !spectate;
    viper_set_ai_hook(&env, game_hook, &gp); viper_set_red_hook(&env, game_hook, &gp);
    fx_reset(); clear_trails();
    g_count = 3.0f; g_match_t = 0.0f; g_end_t = -1.0f; g_result = NULL; g_cause[0] = 0; g_shots = g_hits = 0; g_peak_g = 1.0f;
    g_state = ST_COUNTDOWN;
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
    terrain_dirty = 1;
    aftermath_valid = 0; aftermath_t = aftermath_smoke = 0;
    g_closest_merge = INFINITY; g_gun_fired_t = -99.0f;
    radio_state = 0; radio_until = radio_next = 0; radio_line = NULL;
    g_seeker_state = 0; g_seeker_target = -1; g_seeker_weapon = -1; g_seeker_dwell = 0;
    g_hit_until = 0; g_hit_flash = 0;
    g_hit_serial = 0;
    g_zoom = 0;
    g_player_cam = 0;
    if (!g_tele_user_override) g_tele = !!spectate;
    duel_start(mode, diff, spectate);
    g_rack_ir = env.jets[0].n_aim9;
    g_rack_radar = env.jets[0].n_amraam;
    fx_reset(); clear_trails(); missile_interp_reset(); memset(blasts, 0, sizeof(blasts)); audio_reset();
    cam_dir = norm3(ned2r(env.jets[0].rb.vel)); cam_upv = (Vector3){ 0, 1, 0 };
    g_state = state;
    if (state == ST_MENU) g_menu_page = 0;
    if (!spectate && state != ST_MENU) DisableCursor(); else EnableCursor();
}

/* ------------------------------------------------------------------ simulation step with event detection */
static int enemies_alive(void) {
    int n = 0;
    for (int i = 0; i < env.n_jets; i++) n += env.jets[i].alive && env.jets[i].team == 1;
    if (g_mode == MODE_GAUNTLET) {
        for (int s = 0; s < VIPER_MAX_SAMS; s++) n += env.sams[s].alive;
        for (int g = 0; g < VIPER_MAX_GROUND; g++) n += env.ground[g].alive && env.ground[g].type != GU_FRIENDLY_TROOPS;
    }
    return n;
}

static void game_sim(float dt) {
    if (dt <= 0.0f) return;
    aftermath_valid = 0;
    uint8_t ja[VIPER_MAX_JETS], sa[VIPER_MAX_SAMS], ga[VIPER_MAX_GROUND]; float hp[VIPER_MAX_JETS];
    int msl_before = env.jets[0].n_amraam + env.jets[0].n_aim9 + env.jets[0].n_harm, gun_before = env.jets[0].gun_rounds;
    for (int i = 0; i < VIPER_MAX_JETS; i++) { ja[i] = env.jets[i].alive; hp[i] = env.jets[i].health; }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) sa[i] = env.sams[i].alive;
    for (int i = 0; i < VIPER_MAX_GROUND; i++) ga[i] = env.ground[i].alive;
    int any_msl = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) any_msl |= env.missiles[m].active && env.missiles[m].type != MSL_BOMB;
    int guns = 0;
    for (int i = 0; i < env.n_jets; i++) { guns |= env.jets[i].gun_rounds < gp.gun_prev[i]; gp.gun_prev[i] = env.jets[i].gun_rounds; }
    gp.quiet_s = (any_msl || guns) ? 0.0f : gp.quiet_s + dt;
    snapshot_prev();
    viper_step_live(&env, dt);
    missile_interp_after_step();
    snapshot_prev();
    if (!g_spectate) {
        int opp = opponent_of(0);
        if (opp >= 0 && env.jets[0].alive)
            g_closest_merge = fminf(g_closest_merge, v3len(v3sub(env.jets[opp].rb.pos, env.jets[0].rb.pos)));
        int msl_after = env.jets[0].n_amraam + env.jets[0].n_aim9 + env.jets[0].n_harm;
        if (msl_after < msl_before) g_shots += msl_before - msl_after;
        if (env.jets[0].gun_rounds < gun_before) { if (g_match_t - g_gun_fired_t > 0.5f) g_shots++; g_gun_fired_t = g_match_t; }
        if (env.jets[0].alive && env.jets[0].nz > g_peak_g) g_peak_g = env.jets[0].nz;
    }
    for (int i = 0; i < VIPER_MAX_JETS; i++) {
        if (!ja[i]) continue;
        int died = !env.jets[i].alive, hit = env.jets[i].health < hp[i] - 0.02f;
        if (died && (!aftermath_valid || i == 0)) {
            aftermath_valid = 1;
            aftermath_origin = ned2r(env.jets[i].rb.pos);
            aftermath_velocity = ned2r(env.jets[i].rb.vel);
            aftermath_attitude = env.jets[i].rb.q;
        }
        if (died || hit) add_blast(env.jets[i].rb.pos);
        if (hit && env.jets[i].team != env.jets[0].team)
            fx_record_hit(env.jets[i].rb.pos, env.jets[i].health < .5f);
        if (env.jets[i].team == 1 && (died || hit)) {
            g_hits += hit || died;
            if (died && !g_cause[0]) {
                int msl = -1;
                for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (env.missiles[m].team == 0 && v3len(v3sub(env.missiles[m].pos, env.jets[i].rb.pos)) < 600.0f) msl = env.missiles[m].type;
                if (env.jets[i].crash_reason != CRASH_SHOT) snprintf(g_cause, sizeof g_cause, "BANDIT CRASHED (%s)", env.jets[i].crash_reason == CRASH_HULL ? "terrain" : "departure");
                else if (msl == MSL_AIM9X) snprintf(g_cause, sizeof g_cause, "AIM-9X SPLASH");
                else if (msl == MSL_AMRAAM) snprintf(g_cause, sizeof g_cause, "AIM-120 SPLASH");
                else snprintf(g_cause, sizeof g_cause, g_match_t - g_gun_fired_t < 3.0f ? "GUNS KILL" : "BANDIT DOWN");
            }
        }
        if (env.jets[i].team == 0 && i == 0 && died && !g_cause[0])
            snprintf(g_cause, sizeof g_cause, env.jets[0].crash_reason == CRASH_SHOT ? "SHOT DOWN BY BANDIT" : "FLEW INTO TERRAIN");
    }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) if (sa[i] && !env.sams[i].alive) add_blast(env.sams[i].pos);
    for (int i = 0; i < VIPER_MAX_GROUND; i++) if (ga[i] && !env.ground[i].alive) add_blast(env.ground[i].pos);
    static float tclock; tclock += dt;
    if (tclock > 0.2f) { tclock = 0; for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive) trail_push(&jtrail[i], ned2r(env.jets[i].rb.pos)); }
}

static void game_check_end(void) {
    if (g_result) return;
    int me = env.jets[0].alive, them = enemies_alive();
    float limit = g_mode == MODE_GAUNTLET ? 900.0f : 360.0f;
    if (!me && !them) g_result = "DRAW";
    else if (!me) g_result = g_spectate ? "RED WINS" : "DEFEAT";
    else if (!them) g_result = g_spectate ? "BLUE WINS" : "VICTORY";
    else if (g_match_t > limit) { g_result = "DRAW"; snprintf(g_cause, sizeof g_cause, "TIME LIMIT"); }
    if (g_result) g_end_t = g_match_t;
}

static void tactical_radio_update(void) {
    int bandit = opponent_of(0), state = 0;
    const char* call = NULL;
    if (g_result && !strcmp(g_result, "VICTORY")) {
        state = 7; call = "SPLASH ONE";
    } else if (bandit >= 0 && gp.brainy[bandit] && !gp.hold) {
        const int32_t* action = gp.last[bandit];
        switch (action[A_REF]) {
        case REF_NOTCH_L: state = 1; call = "BANDIT BREAKING LEFT"; break;
        case REF_NOTCH_R: state = 2; call = "BANDIT BREAKING RIGHT"; break;
        case REF_CRANK_L: state = 3; call = "BANDIT TURNING LEFT"; break;
        case REF_CRANK_R: state = 4; call = "BANDIT TURNING RIGHT"; break;
        default: break;
        }
        if (action[A_WPN] == VWPN_GUN) { state = 5; call = "BANDIT COMMITTING TO GUNS"; }
        if (action[A_WPN] == VWPN_AAM) { state = 6; call = "BANDIT SELECTING RADAR MISSILE"; }
    }
    if (state != radio_state && call && (g_match_t >= radio_next || state == 7)) {
        radio_line = call;
        radio_until = g_match_t + 3.0f;
        radio_next = g_match_t + 5.0f;
    }
    radio_state = state;
}

/* ------------------------------------------------------------------ camera rig */
static float cam_roll, recenter_t, orbit_y = 0.6f, orbit_p = 0.25f, orbit_d = 90.0f;
static int prev_pitch_ovr, prev_free;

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
    static Vector2 md_f; float k = 1.0f - expf(-dt / 0.020f);                  /* ~20 ms smoothing against DPI jitter */
    md_f.x += (raw.x - md_f.x) * k; md_f.y += (raw.y - md_f.y) * k;
    Vector2 md = md_f;
    int free_look = IsKeyDown(KEY_C), padlock = IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0));
    if (!free_look && !padlock) {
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
    int was_locked = g_seeker_state == 2 && g_seeker_target == j->target && g_seeker_weapon == g_weapon_sel;
    g_seeker_state = 0;
    const int target = j->target;
    if (target >= 0 && target < env.n_jets && env.jets[target].alive) {
        JetState* bandit = &env.jets[target];
        Vec3 delta = v3sub(bandit->rb.pos, j->rb.pos);
        float range = v3len(delta);
        Vec3 los = v3scale(delta, 1.0f / fmaxf(range, 1.0f));
        float nose_angle = acosf(vclampf(v3dot(nose, los), -1.0f, 1.0f));
        Vec3 target_to_player = v3scale(los, -1.0f);
        float aspect = v3dot(v3scale(bandit->rb.vel, 1.0f / fmaxf(bandit->V, 1.0f)), target_to_player);
        float max_range;
        float acquisition_angle;
        float tracking_angle = 15.0f;
        int valid_range;
        int has_weapon;
        if (g_weapon_sel == VWPN_IR) {
            max_range = aspect < -0.5f ? 4500.0f : aspect > 0.5f ? 2200.0f : 2800.0f;
            if (bandit->ab > 0.65f) max_range *= 1.12f;
            acquisition_angle = 15.0f;
            tracking_angle = 35.0f;
            valid_range = range <= max_range;
            has_weapon = j->n_aim9 > 0;
        } else {
            max_range = 22000.0f;
            acquisition_angle = 35.0f;
            tracking_angle = 35.0f;
            valid_range = range <= max_range;
            has_weapon = j->n_amraam > 0;
        }
        int same_target = target == g_seeker_target && g_seeker_weapon == g_weapon_sel;
        float gimbal = was_locked && same_target ? tracking_angle : acquisition_angle;
        int inside = has_weapon && valid_range && nose_angle <= gimbal * DEG2RAD;
        if (inside) {
            if (!same_target) { g_seeker_target = target; g_seeker_weapon = g_weapon_sel; g_seeker_dwell = 0.0f; }
            g_seeker_dwell += dt;
            g_seeker_state = g_seeker_dwell >= 0.75f ? 2 : 1;
        } else {
            g_seeker_dwell = 0.0f;
            g_seeker_target = target;
        }
        (void)max_range;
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
        else if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) fire = VWPN_GUN;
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
static Vector2 edge_arrow(Camera3D cam, Vec3 p, Color c, const char* label, const Vector2* avoid) {
    Vector3 f = norm3(Vector3Subtract(cam.target, cam.position)), r = norm3(Vector3CrossProduct(f, cam.up)), u = Vector3CrossProduct(r, f);
    Vector3 d = Vector3Subtract(ned2r(p), cam.position);
    float x = Vector3DotProduct(d, r), y = Vector3DotProduct(d, u);
    float a = atan2f(-y, x); int W = GetScreenWidth(), H = GetScreenHeight();
    Vector2 c0 = { W * 0.5f + cosf(a) * W * 0.42f, H * 0.5f + sinf(a) * H * 0.40f };
    if (avoid && Vector2Distance(c0, *avoid) < 45.0f)
        c0.y = avoid->y + (avoid->y < H - 65.0f ? 26.0f : -26.0f);
    Vector2 t = { c0.x + cosf(a) * 16, c0.y + sinf(a) * 16 }, b1 = { c0.x + cosf(a + 2.4f) * 12, c0.y + sinf(a + 2.4f) * 12 }, b2 = { c0.x + cosf(a - 2.4f) * 12, c0.y + sinf(a - 2.4f) * 12 };
    DrawTriangle(t, b2, b1, c);
    if (label) DrawText(label, (int)vclampf(c0.x - 20.0f, 6.0f, (float)(W - 60)), (int)c0.y + 14, 16, c);
    return c0;
}
static void diamond(Vector2 s, float r, Color c, int solid) {
    Vector2 d[5] = { { s.x, s.y - r }, { s.x + r, s.y }, { s.x, s.y + r }, { s.x - r, s.y }, { s.x, s.y - r } };
    if (solid) { DrawTriangle(d[0], d[3], d[2], c); DrawTriangle(d[0], d[2], d[1], c); }
    for (int k = 0; k < 4; k++) DrawLineEx(d[k], d[k + 1], 2, c);
}

static void hud_world(Camera3D cam, int jet, int player) {
    const JetState* j = &env.jets[jet];
    int W = GetScreenWidth(), H = GetScreenHeight();
    Vector2 s;
    Vector2 bandit_edge;
    int bandit_offscreen = 0;
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0)), vh = v3scale(j->rb.vel, 1.0f / fmaxf(v3len(j->rb.vel), 1));
    if (player && proj(cam, v3add(j->rb.pos, v3scale(env.player_aim.aim, 3000.0f)), &s)) DrawCircleLines((int)s.x, (int)s.y, 18, RAYWHITE), DrawCircleLines((int)s.x, (int)s.y, 19, (Color){ 255, 255, 255, 120 });
    if (player) {
        float cone_angle=(g_weapon_sel==VWPN_AAM || g_seeker_state==2)?35.0f:15.0f;
        float radius = H * .5f * tanf(cone_angle * DEG2RAD) / tanf(cam.fovy * .5f * DEG2RAD);
        if (g_seeker_state == 0) {
            for (int k = 0; k < 72; k += 2) {
                float a0 = k * 5.0f * DEG2RAD, a1 = (k + 1) * 5.0f * DEG2RAD;
                DrawLineEx((Vector2){W*.5f+cosf(a0)*radius,H*.5f+sinf(a0)*radius},
                           (Vector2){W*.5f+cosf(a1)*radius,H*.5f+sinf(a1)*radius},1.0f,(Color){132,244,185,155});
            }
            DrawText(g_weapon_sel == VWPN_AAM ? "RADAR SEARCH" : "IR SEARCH", (int)(W*.5f+radius+7), H/2-8, 11, HG);
        } else if (g_seeker_state == 1) {
            float pulse = 1.0f + .055f * sinf((float)GetTime() * 10.0f);
            DrawCircleLines((int)(W*.5f),(int)(H*.5f),radius*pulse,HY);
            float inner = 12.0f + 22.0f * (1.0f - vclampf(g_seeker_dwell/.75f,0,1));
            DrawCircleLines((int)(W*.5f),(int)(H*.5f),inner,(Color){255,157,57,230});
            DrawText("ACQUIRING", (int)(W*.5f+radius+7),H/2-8,11,HY);
        } else {
            DrawCircleLines((int)(W*.5f),(int)(H*.5f),radius,HR);
            DrawCircleLines((int)(W*.5f),(int)(H*.5f),radius+2,HR);
            DrawText("LOCK", (int)(W*.5f+radius+7),H/2-8,11,HR);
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
    int opp = j->target >= 0 && j->target < VIPER_MAX_JETS && env.jets[j->target].alive ? j->target : opponent_of(jet);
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
            if (player && g_seeker_target == opp) {
                int radar = g_weapon_sel == VWPN_AAM;
                float aspect_deg = acosf(vclampf(v3dot(v3scale(o->rb.vel, 1.0f / fmaxf(o->V, 1)), v3scale(los, -1)), -1, 1)) * RAD2DEG;
                float max_range = radar ? 22000.0f : aspect_deg > 120 ? 4500.0f : aspect_deg < 60 ? 2200.0f : 2800.0f;
                float rtr = radar ? 0.45f * max_range : 0.35f * max_range;
                if (viper_dlz_loaded()) {
                    float lut = viper_dlz_r50(radar ? 0 : 1, j->mach, -j->rb.pos.z, aspect_deg,
                                             o->rb.pos.z - j->rb.pos.z, DLZ_DEF_NONE);
                    if (lut > 0) max_range = lut;
                    rtr = 0.45f * max_range;
                }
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
            bandit_edge = edge_arrow(cam, o->rb.pos, dc, TextFormat("%.1f", r / 1000), NULL);
            bandit_offscreen = 1;
        }
    }
    /* inbound missiles */
    int inbound = 0, offscreen = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (!ms->active || ms->team == j->team || ms->target != jet) continue;
        inbound++;
        Vec3 mp = g_mrender_on ? g_mrender[m] : ms->pos;
        if (hud_target_visible(cam, mp, &s)) diamond(s, 10, HR, 1);
        else { edge_arrow(cam, mp, HR, offscreen ? NULL : "MSL", bandit_offscreen ? &bandit_edge : NULL); offscreen++; }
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
        DrawRectangleLines(x + 98, y + 3, 102, 7, (Color){ 140, 255, 170, 100 });
        DrawRectangle(x + 99, y + 4, (int)(100 * vclampf(j->gun_rounds / 510.0f, 0, 1)), 5, HG);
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

static void telemetry_panel(int jet, int x, int y, const char* title) {
    const JetState* j = &env.jets[jet];
    const int32_t* a = gp.last[jet];
    static const char* WN[6] = { "HOLD", "AIM-120", "AIM-9X", "HARM", "BOMB", "GUN" };
    static const char* CMN[4] = { "-", "CHAFF", "FLARE", "BOTH" };
    DrawRectangle(x, y, 300, 196, (Color){ 6, 14, 22, 200 });
    DrawRectangleLinesEx((Rectangle){ (float)x, (float)y, 300, 196 }, 1, (Color){ 90, 200, 230, 140 });
    DrawRectangle(x, y, 300, 26, (Color){ 20, 60, 80, 160 });
    DrawText(title, x + 10, y + 5, 16, j->team ? HR : (Color){ 110, 190, 255, 255 });
    int ty = y + 34;
    g_mono = 1;
    #define TL(...) do { DrawText(TextFormat(__VA_ARGS__), x + 12, ty, 14, (Color){ 215, 235, 240, 255 }); ty += 19; } while (0)
    TL("pilot     %s%s", gp.brainy[jet] ? "viper_pilot.bin" : "scripted", gp.latency[jet] ? " (+0.6 s)" : "");
    TL("reference %s", a[A_REF] >= 0 && a[A_REF] < VIPER_N_REF ? REF_NAMES[a[A_REF]] : "?");
    TL("target    slot %d", a[A_TGT]);
    TL("weapon    %s", a[A_WPN] >= 0 && a[A_WPN] < 6 ? WN[a[A_WPN]] : "?");
    TL("speed     %s   CM %s", a[A_SPEED] >= 0 && a[A_SPEED] < VIPER_N_SPEED ? SPD_NAMES[a[A_SPEED]] : "?", a[A_CM] >= 0 && a[A_CM] < 4 ? CMN[a[A_CM]] : "?");
    TL("G %.1f   M %.2f   alt %.0f m", j->nz, j->mach, -j->rb.pos.z);
    TL("%s", gp.brk[jet] > 0 ? "STALEMATE BREAK (vertical)" : (gp.hold ? "WEAPONS HOLD" : "engaged"));
    #undef TL
    g_mono = 0;
}

/* ------------------------------------------------------------------ menus */
static int ui_last_hover = -1;
static int ui_feedback(Rectangle r, int hover) {
    int id = (int)r.x * 4099 + (int)r.y * 131 + (int)r.width;
    if (hover && id != ui_last_hover) { audio_ui_hover(); ui_last_hover = id; }
    if (hover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) { audio_ui_click(); return 1; }
    return 0;
}
static int button(Rectangle r, const char* label, const char* sub, int selected) {
    Vector2 m = GetMousePosition();
    int hover = CheckCollisionPointRec(m, r);
    DrawRectangleRec(r, selected ? (Color){ 60, 120, 200, 200 } : hover ? (Color){ 40, 70, 110, 200 } : (Color){ 10, 20, 32, 190 });
    DrawRectangleLinesEx(r, 1, hover || selected ? (Color){ 150, 210, 255, 255 } : (Color){ 255, 255, 255, 50 });
    DrawText(label, (int)r.x + 16, (int)r.y + (sub ? 8 : (int)r.height / 2 - 10), 20, RAYWHITE);
    if (sub) DrawText(sub, (int)r.x + 16, (int)r.y + 32, 14, (Color){ 180, 200, 220, 255 });
    return ui_feedback(r, hover);
}

static void controls_reference(int x, int y, int font_size) {
    DrawText("Mouse aim | W/S pitch | A/D roll | Q/E rudder\n"
             "Wheel / Shift / Ctrl throttle | B airbrake | G gear\n"
             "LMB cannon | Space missile | 1 AIM-9X | 2 AMRAAM\n"
             "X / MMB target | F flares | RMB padlock | C free look\n"
             "Z zoom | V camera | T telemetry | Esc pause\n"
             "Spectate: Tab cycles cameras", x, y, font_size, LIGHTGRAY);
}

static int menu_action(Rectangle area, const char* label, int accent, float* slide) {
    int hover = CheckCollisionPointRec(GetMousePosition(), area);
    float target = hover ? 8.0f : 0.0f;
    if (slide) {
        *slide += (target - *slide) * (1.0f - expf(-18.0f * GetFrameTime()));
        target = *slide;
    }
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

static int menu_row(Rectangle area, const char* label, int accent, float* slide) {
    int hover = CheckCollisionPointRec(GetMousePosition(), area);
    float target = hover ? 8.0f : 0.0f;
    if (slide) {
        *slide += (target - *slide) * (1.0f - expf(-18.0f * GetFrameTime()));
        target = *slide;
    }
    Color color = accent ? (Color){ 255, 186, 78, 255 } : (Color){ 117, 227, 246, 255 };
    DrawRectangleRec(area, (Color){ 8, 14, 22, (unsigned char)(hover || accent ? 128 : 42) });
    DrawLine((int)area.x, (int)(area.y + area.height), (int)(area.x + area.width),
             (int)(area.y + area.height), (Color){ 140, 195, 225, 64 });
    if (hover || accent) {
        DrawRectangle((int)area.x - 3, (int)area.y + 4, 9, (int)area.height - 8, Fade(color, .15f));
        DrawRectangle((int)area.x, (int)area.y + 4, 3, (int)area.height - 8, color);
    }
    DrawText(label, (int)(area.x + 14 + target), (int)(area.y + (area.height - 20) * .5f), 20, RAYWHITE);
    if (hover || accent) DrawText(">", (int)(area.x + area.width - 22), (int)(area.y + 12), 18, color);
    return ui_feedback(area, hover);
}

static int menu_pill(Rectangle area, const char* label, int selected, int size) {
    int hover = CheckCollisionPointRec(GetMousePosition(), area);
    Color color = selected ? (Color){ 255, 186, 78, 255 } : (Color){ 207, 240, 249, 255 };
    DrawRectangleRec(area, Fade(color, selected ? .16f : hover ? .12f : .05f));
    DrawRectangleLinesEx(area, 1, Fade(color, selected || hover ? .88f : .25f));
    DrawText(label, (int)(area.x + (area.width - MeasureText(label, size)) * .5f),
             (int)(area.y + (area.height - size) * .5f), size, color);
    return ui_feedback(area, hover);
}

static void glass_card(Rectangle area, unsigned char alpha) {
    DrawRectangleRec(area, (Color){ 8, 14, 22, alpha });
    DrawRectangleLinesEx(area, 1, (Color){ 140, 195, 225, 64 });
    int x=(int)area.x, y=(int)area.y, w=(int)area.width, h=(int)area.height;
    Color tick={140,220,238,200};
    DrawLine(x,y,x+6,y,tick); DrawLine(x,y,x,y+6,tick);
    DrawLine(x+w-6,y,x+w,y,tick); DrawLine(x+w,y,x+w,y+6,tick);
    DrawLine(x,y+h-6,x,y+h,tick); DrawLine(x,y+h,x+6,y+h,tick);
    DrawLine(x+w-6,y+h,x+w,y+h,tick); DrawLine(x+w,y+h-6,x+w,y+h,tick);
}

static void menu_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    int x = 36, title_y = H < 680 ? 18 : 34, y = title_y + 126;
    int span = 360;
    DrawRectangleGradientH(0, 0, (int)(W * .32f), H, (Color){ 3, 9, 15, 238 }, (Color){ 3, 9, 15, 0 });
    DrawText("VIPER", x, title_y, 56, RAYWHITE);
    DrawRectangleGradientH(x + 2, title_y + 64, span, 1, (Color){ 121, 225, 245, 230 }, (Color){ 121, 225, 245, 24 });
    DrawText("// NEURAL AIR SUPERIORITY SHOWCASE", x + 2, title_y + 75, 13, (Color){ 151, 225, 239, 255 });
    DrawText("VIPER_PILOT.BIN  /  6-DOF  /  5 HZ GRU", x + 2, title_y + 96, 11, LIGHTGRAY);
    if (g_menu_page == 0) {
        static float slide[4];
        if (menu_row((Rectangle){ (float)x, (float)y, (float)span, 44 }, "PLAY 1V1 DUEL", 1, &slide[0])) { viewer_reset_match(g_mode,g_diff,0,ST_COUNTDOWN); return; }
        if (menu_row((Rectangle){ (float)x, (float)y + 54, (float)span, 44 }, "SPECTATE AI", 0, &slide[1])) { viewer_reset_match(g_mode, DIFF_ACE, 1, ST_COUNTDOWN); return; }
        if (menu_row((Rectangle){ (float)x, (float)y + 108, (float)span, 44 }, "SETTINGS", 0, &slide[2])) g_menu_page = 2;
        if (menu_row((Rectangle){ (float)x, (float)y + 162, (float)span, 44 }, "QUIT", 0, &slide[3])) g_quit = 1;
        int card_x=x, card_y=y+216;
        int card_w=span;
        Rectangle card={(float)card_x,(float)card_y,(float)card_w,270};
        glass_card(card, 142);
        DrawText("SORTIE CONFIG",card_x+16,card_y+13,15,(Color){155,223,238,255});
        DrawText("MODE",card_x+16,card_y+43,11,LIGHTGRAY);
        const int gap=5, inner=card_w-32, seg=(inner-2*gap)/3;
        for(int k=0;k<3;k++) {
            Rectangle item={(float)(card_x+16+k*(seg+gap)),(float)(card_y+59),(float)seg,31};
            if(menu_pill(item,MODE_NAMES[k],g_mode==k,14)) g_mode=k;
        }
        DrawText("DIFFICULTY",card_x+16,card_y+103,11,LIGHTGRAY);
        const char* diffs[3]={"ROOKIE","VETERAN","NEURAL ACE"};
        for(int k=0;k<3;k++) {
            Rectangle item={(float)(card_x+16+k*(seg+gap)),(float)(card_y+119),(float)seg,31};
            if(menu_pill(item,diffs[k],g_diff==k,14)) g_diff=k;
        }
        DrawText("MATCHUP",card_x+16,card_y+163,11,LIGHTGRAY);
        int half=(inner-gap)/2;
        if(menu_pill((Rectangle){(float)(card_x+16),(float)(card_y+179),(float)half,31},
                     "BRAIN VS BRAIN",!g_spec_red_script,14)) g_spec_red_script=0;
        if(menu_pill((Rectangle){(float)(card_x+16+half+gap),(float)(card_y+179),(float)half,31},
                     "BRAIN VS SCRIPTED",g_spec_red_script,14)) g_spec_red_script=1;
        DrawText(TextFormat("%s  /  %s",MODE_NAMES[g_mode],DIFF_NAMES[g_diff]),
                 card_x+16,card_y+226,11,(Color){193,210,219,255});
        DrawText(g_spec_red_script?"MATCHUP: BRAIN VS SCRIPTED":"MATCHUP: BRAIN VS BRAIN",
                 card_x+16,card_y+244,10,(Color){158,184,197,255});
    } else if (g_menu_page == 1) {
        float pill = (span - 16) / 3.0f;
        DrawText("MODE", x, y, 14, LIGHTGRAY);
        for (int k = 0; k < 3; k++)
            if (menu_pill((Rectangle){ x + k * (pill + 8), (float)y + 23, pill, 34 }, MODE_NAMES[k], g_mode == k, 12)) g_mode = k;
        DrawText(MODE_DESC[g_mode], x, y + 66, 14, LIGHTGRAY);
        DrawText("DIFFICULTY", x, y + 104, 14, LIGHTGRAY);
        for (int k = 0; k < 3; k++)
            if (menu_pill((Rectangle){ x + k * (pill + 8), (float)y + 127, pill, 34 }, k == DIFF_ACE ? "NEURAL ACE" : DIFF_NAMES[k], g_diff == k, 12)) g_diff = k;
        DrawText(DIFF_DESC[g_diff], x, y + 170, 14, LIGHTGRAY);
        if (menu_action((Rectangle){ (float)x, (float)y + 212, 142, 46 }, "LAUNCH", 1, NULL)) viewer_reset_match(g_mode, g_diff, 0, ST_COUNTDOWN);
        if (menu_action((Rectangle){ (float)x + 155, (float)y + 212, 105, 46 }, "BACK", 0, NULL)) g_menu_page = 0;
    } else {
        char b[64];
        snprintf(b, sizeof b, "MOUSE SENSITIVITY  %.2f", g_sens);
        if (button((Rectangle){ (float)x, (float)y, 420, 46 }, b, NULL, 0)) g_sens = g_sens >= 2.0f ? 0.4f : g_sens + 0.2f;
        if (button((Rectangle){ (float)x, (float)(y + 54), 420, 46 }, g_invert ? "INVERT Y  ON" : "INVERT Y  OFF", NULL, 0)) g_invert ^= 1;
        snprintf(b, sizeof b, "FIELD OF VIEW  %.0f", g_fov);
        if (button((Rectangle){ (float)x, (float)(y + 108), 420, 46 }, b, NULL, 0)) g_fov = g_fov >= 80 ? 50 : g_fov + 5;
        if (button((Rectangle){ (float)x, (float)(y + 162), 420, 46 }, g_tele ? "AI TELEMETRY  SHOWN" : "AI TELEMETRY  HIDDEN", NULL, 0)) { g_tele ^= 1; g_tele_user_override = 1; }
        snprintf(b, sizeof b, "LIGHTING  %s", PRESETS[preset_i].name);
        if (button((Rectangle){ (float)x, (float)(y + 216), 420, 46 }, b, NULL, 0)) preset_i = (preset_i + 1) % 3;
        if (button((Rectangle){ (float)x, (float)(y + 270), 205, 46 }, bloom_on ? "BLOOM  ON" : "BLOOM  OFF", NULL, 0)) bloom_on ^= 1;
        snprintf(b, sizeof b, "MASTER %d%%", (int)(g_vol_master * 100 + 0.5f));
        if (button((Rectangle){ (float)(x + 215), (float)(y + 270), 100, 46 }, b, NULL, 0)) g_vol_master = g_vol_master >= 0.99f ? 0.0f : g_vol_master + 0.1f;
        snprintf(b, sizeof b, "SFX %d%%", (int)(g_vol_sfx * 100 + 0.5f));
        if (button((Rectangle){ (float)(x + 320), (float)(y + 270), 100, 46 }, b, NULL, 0)) g_vol_sfx = g_vol_sfx >= 0.99f ? 0.0f : g_vol_sfx + 0.1f;
        if (menu_pill((Rectangle){ (float)x + 130, (float)y + 434, 144, 30 }, g_radio_enabled ? "TACTICAL RADIO ON" : "TACTICAL RADIO OFF", g_radio_enabled, 12)) g_radio_enabled ^= 1;
        controls_reference(x, y + 329, 13);
        if (menu_action((Rectangle){ (float)x, (float)y + 426, 118, 46 }, "BACK", 0, NULL)) g_menu_page = 0;
    }
}

static void pause_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    DrawRectangle(0, 0, W, H, (Color){ 0, 0, 0, 150 });
    DrawText("PAUSED", W / 2 - MeasureText("PAUSED", 48) / 2, H / 2 - 190, 48, RAYWHITE);
    int x = W / 2 - 160, y = H / 2 - 120;
    if (W >= 1100) controls_reference(x + 347, y + 12, 15);
    else controls_reference(x - 50, y + 282, 12);
    if (button((Rectangle){ (float)x, (float)y, 320, 48 }, "RESUME", NULL, 0)) { g_state = g_count > 0 ? ST_COUNTDOWN : ST_PLAYING; if (!g_spectate) DisableCursor(); }
    if (button((Rectangle){ (float)x, (float)(y + 58), 320, 48 }, "RESTART DUEL", NULL, 0)) { seed--; viewer_reset_match(g_mode, g_diff, g_spectate, ST_COUNTDOWN); }
    if (button((Rectangle){ (float)x, (float)(y + 116), 320, 48 }, "SWITCH TO SPECTATE", NULL, 0)) viewer_reset_match(g_mode, g_diff, 1, ST_COUNTDOWN);
    if (button((Rectangle){ (float)x, (float)(y + 174), 320, 48 }, "MAIN MENU", NULL, 0)) viewer_reset_match(g_mode, DIFF_ACE, 1, ST_MENU);
    if (button((Rectangle){ (float)x, (float)(y + 232), 320, 48 }, "QUIT", NULL, 0)) g_quit = 1;
}

static void debrief_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    DrawRectangleGradientH(0, 0, W * 2 / 3, H, (Color){ 3, 9, 15, 224 }, (Color){ 3, 9, 15, 0 });
    Color c = !strcmp(g_result, "VICTORY") || !strcmp(g_result, "BLUE WINS") ? HY : (!strcmp(g_result, "DRAW") ? RAYWHITE : HR);
    int x=W/24,y=H/2-170,w=400,h=g_spectate?266:306;
    glass_card((Rectangle){(float)x,(float)y,(float)w,(float)h}, 199);
    Color accent=!strcmp(g_result,"VICTORY")||!strcmp(g_result,"BLUE WINS")?(Color){70,213,236,255}:!strcmp(g_result,"DRAW")?HY:HR;
    DrawRectangle(x,y,w,3,accent);
    DrawText(g_result,x+18,y+15,40,c);
    DrawText(TextFormat("%s  /  %s",MODE_NAMES[g_mode],g_spectate?"SPECTATE":DIFF_NAMES[g_diff]),x+18,y+62,13,LIGHTGRAY);
    int row_y=y+94, label_x=x+18;
    #define DROW(label,value) do { const char* value_text=(value); DrawText(label,label_x,row_y,13,(Color){153,174,187,255}); g_mono=1; int value_width=MeasureText(value_text,15); DrawText(value_text,x+w-18-value_width,row_y,15,RAYWHITE); g_mono=0; DrawLine(x+16,row_y+24,x+w-16,row_y+24,(Color){150,185,201,46}); row_y+=34; } while(0)
    DROW("MATCH TIME",TextFormat("%d:%02d",(int)g_end_t/60,(int)g_end_t%60));
    DROW("OUTCOME",g_cause[0]?g_cause:"-");
    if(!g_spectate) {
        DROW("SHOTS / HITS",TextFormat("%d / %d",g_shots,g_hits));
        DROW("PEAK G",TextFormat("%.1f",g_peak_g));
        DROW("CLOSEST MERGE",isfinite(g_closest_merge)?TextFormat("%.0f M",g_closest_merge):"-");
    }
    #undef DROW
    int button_y=y+h+18;
    if (menu_action((Rectangle){ (float)x, (float)button_y, 185, 46 }, "REMATCH  [R]", 1, NULL) || IsKeyPressed(KEY_R)) {
        viewer_reset_match(g_mode, g_diff, g_spectate, ST_COUNTDOWN);
    } else if (menu_action((Rectangle){ (float)x + 195, (float)button_y, 205, 46 }, "MAIN MENU  [M]", 0, NULL) || IsKeyPressed(KEY_M)) {
        viewer_reset_match(g_mode, DIFF_ACE, 1, ST_MENU);
    }
}

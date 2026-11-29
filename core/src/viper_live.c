/* viper_live.c - live (game) stepping, presets, and the flat getter/setter ABI used by renderers / Godot.
 * viper_step_live() advances the same simulation as viper_env_step() but with a variable-dt accumulator:
 * 100 Hz physics ticks, 20 Hz missiles, 10 Hz AI / sensors / defenses / traffic. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_live.h"

void viper_preset_realistic(ViperPhysicsPreset* p) { p->max_g = 9.0f; p->thrust_mult = 1.0f; p->drag_mult = 1.0f; p->ammo_mult = 1.0f; p->density_mult = 1.0f; }
void viper_preset_arcade(ViperPhysicsPreset* p) { p->max_g = 12.0f; p->thrust_mult = 1.35f; p->drag_mult = 0.75f; p->ammo_mult = 3.0f; p->density_mult = 1.0f; }

void viper_live_init(ViperEnv* e, uint32_t seed, int n_agents, int scenario, int curriculum, int arcade) {
    viper_env_init(e, seed, n_agents, scenario, curriculum);
    viper_env_set_preset(e, &e->world.preset);
    ViperPhysicsPreset p;
    if (arcade) viper_preset_arcade(&p); else viper_preset_realistic(&p);
    viper_env_set_preset(e, &p);
    for (int i = 0; i < e->n_jets; i++) {
        e->jets[i].gun_rounds = (int16_t)(e->jets[i].gun_rounds * p.ammo_mult);
        e->jets[i].n_amraam = (int16_t)(e->jets[i].n_amraam * (p.ammo_mult > 1.5f ? 2 : 1));
    }
    e->tick = 0; e->live_accum = 0.0f; e->live_phase = 0; e->player_jet = 255; e->max_ticks = 1000000u;
    viper_cmd_neutral(&e->player_cmd);
}

void viper_set_ai_hook(ViperEnv* e, ViperAiHook hook, void* user) { e->ai_hook = hook; e->ai_user = user; }
void viper_set_red_hook(ViperEnv* e, ViperAiHook hook, void* user) { e->red_hook = hook; e->red_user = user; }

/* ---------------------------------------------------------------- the trained brain as a pilot */
void viper_brain_pilot_init(ViperBrainPilot* p, const ViperNN* nn) {
    memset(p, 0, sizeof(*p)); p->nn = nn; p->script_modes = VIPER_PILOT_SCRIPT_DEFAULT;
}

/* ViperAiHook: one decision of the exported brain for one jet, from that jet's own sensor view.  The jet's memory is
 * cleared whenever the episode clock has gone back (a new episode).  Missions in script_modes (and a missing brain) are
 * flown by the scripted tactician. */
void viper_brain_hook_traced(ViperEnv* e, int jet, int32_t* act, ViperBrainPilot* p, ViperNetTrace* trace) {
    if (trace) trace->encoder_count = trace->hidden_count = 0;
    if (jet < 0 || jet >= VIPER_MAX_JETS) return;
    if (!p->nn || ((p->script_modes >> e->agent[jet].intent.mode) & 1u)) {
        p->seen[jet] = 0; viper_autopilot_action(e, jet, act); return;
    }
    if (!p->seen[jet] || e->tick < p->tick[jet]) memset(p->h[jet], 0, sizeof(p->h[jet]));
    p->seen[jet] = 1; p->tick[jet] = e->tick;
    float obs[VIPER_OBS_DIM]; unsigned char mask[VIPER_MASK_DIM];
    viper_env_write_obs_agent(e, jet, 0, obs, mask);
    viper_nn_step_traced(p->nn, obs, mask, p->h[jet], 0, act, trace);
}

void viper_brain_hook(ViperEnv* e, int jet, int32_t* act, void* user) {
    viper_brain_hook_traced(e, jet, act, (ViperBrainPilot*)user, NULL);
}

void viper_set_player(ViperEnv* e, int jet, const ViperCmd* cmd, int weapon, int cm) {
    e->player_jet = (jet >= 0 && jet < e->n_jets) ? (uint8_t)jet : 255;
    if (cmd) e->player_cmd = *cmd;
    if (weapon) e->player_weapon = (uint8_t)weapon;     /* one-shot, consumed at the next AI frame boundary */
    if (cm) e->player_cm = (uint8_t)cm;
}

void viper_set_intent(ViperEnv* e, int jet, int mode, int roe, float aggr, float wx, float wy, float wz, float alt, float speed) {
    if (jet < 0 || jet >= e->n_jets) return;
    CommanderIntent* in = &e->agent[jet].intent;
    in->mode = (uint8_t)mode; in->roe = (uint8_t)roe; in->aggr = vclampf(aggr, 0, 1);
    in->wp = v3(wx, wy, wz); in->des_alt = alt; in->des_speed = speed;
}

static void decide(ViperEnv* e) {
    for (int i = 0; i < e->n_jets; i++) {
        JetState* j = &e->jets[i];
        if (!j->alive || i == e->player_jet) continue;
        int32_t act[VIPER_ACT_BRANCHES];
        ViperAiHook hook = j->team == 0 ? e->ai_hook : e->red_hook;
        if (hook) { memset(act, 0, sizeof(act)); hook(e, i, act, j->team == 0 ? e->ai_user : e->red_user); viper_env_apply_action(e, i, act, 0); }
        else { viper_autopilot_action(e, i, act); viper_env_apply_action(e, i, act, 0); }
    }
}

/* the human-flown jet: raw stick (applied every physics tick), nearest-bandit auto lock and one-shot weapon / CM requests */
static void player_frame(ViperEnv* e) {
    if (e->player_jet >= e->n_jets || !e->jets[e->player_jet].alive) return;
    int i = e->player_jet;
    JetState* j = &e->jets[i];
    if (j->target < 0 || !((e->trk_own[i] | e->trk_team[j->team & 1]) >> j->target & 1)) {
        j->target = ENT_NONE; float br = 1e30f;
        for (int c = 0; c < ENT_GROUND0; c++) {
            Vec3 p, v; float rc; int kd;
            if (c == i || !((e->trk_own[i] | e->trk_team[j->team & 1]) >> c & 1)) continue;
            if (!viper_entity(e, c, j->team, &p, &v, &rc, &kd) || !(kd == EK_ENEMY_JET || kd == EK_SAM)) continue;
            float r = v3len(v3sub(p, j->rb.pos));
            if (r < br) { br = r; j->target = (int8_t)c; }
        }
    }
    if (e->player_cm == 1 && j->cm_charges > 0 && j->cm_timer <= 0.0f) { j->cm_charges--; j->cm_timer = 4.0f; }
    if (e->player_cm == 2) j->radar_on ^= 1;
    if (e->player_weapon) viper_weapon_fire(e, i, e->player_weapon);
    e->player_weapon = 0; e->player_cm = 0;
}

void viper_step_live(ViperEnv* e, float dt) {
    if (dt > 0.25f) dt = 0.25f;                    /* avoid a spiral of death after a hitch */
    e->live_accum += dt;
    const int brain = (e->substeps ? e->substeps : 20) / VIPER_SUBSTEPS;
    while (e->live_accum >= VIPER_PHYS_DT) {
        if (e->live_phase == 0) {
            if (brain <= 1 || e->tick % (uint32_t)brain == 0) decide(e);
            player_frame(e);
            viper_env_tick_begin(e);
        }
        viper_env_substep(e, e->live_phase);
        e->live_accum -= VIPER_PHYS_DT;
        if (++e->live_phase >= VIPER_SUBSTEPS) { e->live_phase = 0; viper_env_tick_end(e); }
    }
}

/* ---------------------------------------------------------------- getters */
static void fill_jet(const JetState* j, ViperJetView* v) {
    v->pos[0] = j->rb.pos.x; v->pos[1] = j->rb.pos.y; v->pos[2] = j->rb.pos.z;
    v->vel[0] = j->rb.vel.x; v->vel[1] = j->rb.vel.y; v->vel[2] = j->rb.vel.z;
    v->quat[0] = j->rb.q.w; v->quat[1] = j->rb.q.x; v->quat[2] = j->rb.q.y; v->quat[3] = j->rb.q.z;
    v->omega[0] = j->rb.omega.x; v->omega[1] = j->rb.omega.y; v->omega[2] = j->rb.omega.z;
    v->gear = j->gear_pos; v->elevator = j->de; v->aileron = j->da; v->rudder = j->dr;
    v->speedbrake = j->speedbrake; v->afterburner = j->ab; v->throttle = j->power;
    v->mass = j->mass; v->fuel = j->fuel_kg; v->nz = j->nz; v->alpha = j->alpha; v->mach = j->mach; v->agl = j->agl;
    v->health = j->health; v->alive = j->alive; v->wow = j->wow; v->team = j->team; v->crashed = j->crashed;
    v->gun = j->gun_rounds; v->amraam = j->n_amraam; v->aim9 = j->n_aim9; v->harm = j->n_harm; v->bomb = j->n_bomb;
    v->target = j->target; v->radar_on = j->radar_on; v->cm_charges = j->cm_charges;
}

int viper_get_jet(const ViperEnv* e, int i, ViperJetView* v) {
    if (i < 0 || i >= e->n_jets) return 0;
    fill_jet(&e->jets[i], v); return 1;
}

int viper_get_entity(const ViperEnv* e, int kind, int i, ViperEntityView* v) {
    memset(v, 0, sizeof(*v));
    switch (kind) {
    case VIPER_ENT_MISSILE:
        if (i < 0 || i >= VIPER_MAX_MISSILES || !e->missiles[i].active) return 0;
        v->pos[0] = e->missiles[i].pos.x; v->pos[1] = e->missiles[i].pos.y; v->pos[2] = e->missiles[i].pos.z;
        v->vel[0] = e->missiles[i].vel.x; v->vel[1] = e->missiles[i].vel.y; v->vel[2] = e->missiles[i].vel.z;
        v->type = e->missiles[i].type; v->team = e->missiles[i].team; v->state = 0; return 1;
    case VIPER_ENT_SAM:
        if (i < 0 || i >= VIPER_MAX_SAMS || !e->sams[i].alive) return 0;
        v->pos[0] = e->sams[i].pos.x; v->pos[1] = e->sams[i].pos.y; v->pos[2] = e->sams[i].pos.z;
        v->type = 0; v->team = 1; v->state = e->sams[i].state; return 1;
    case VIPER_ENT_GROUND:
        if (i < 0 || i >= VIPER_MAX_GROUND || !e->ground[i].alive) return 0;
        v->pos[0] = e->ground[i].pos.x; v->pos[1] = e->ground[i].pos.y; v->pos[2] = e->ground[i].pos.z;
        v->type = e->ground[i].type; v->team = (e->ground[i].type == GU_FRIENDLY_TROOPS) ? 0 : 1; return 1;
    case VIPER_ENT_TRAFFIC:
        if (i < 0 || i >= VIPER_MAX_TRAFFIC || !e->traffic[i].active) return 0;
        v->pos[0] = e->traffic[i].rb.pos.x; v->pos[1] = e->traffic[i].rb.pos.y; v->pos[2] = e->traffic[i].rb.pos.z;
        v->vel[0] = e->traffic[i].rb.vel.x; v->vel[1] = e->traffic[i].rb.vel.y; v->vel[2] = e->traffic[i].rb.vel.z;
        v->team = 0; return 1;
    }
    return 0;
}

float viper_heightmap_sample(const ViperEnv* e, float x, float y) { return viper_ground_height(&e->world, x, y); }

/* CCIP: integrate a released bomb (same drag/gravity as the weapon model) until ground impact */
static int ccip(const ViperEnv* e, const JetState* j, float out[3]) {
    Vec3 p = j->rb.pos, v = j->rb.vel;
    const float dt = 0.1f;
    for (int k = 0; k < 600; k++) {
        float rho; viper_atmosphere(-p.z, &rho, 0, 0, 0);
        float dec = 0.00002f * v3len(v) * (rho / 1.225f);
        Vec3 a = v3sub(v3(0, 0, VIPER_G0), v3scale(v, dec));
        v = v3add(v, v3scale(a, dt)); p = v3add(p, v3scale(v, dt));
        if (-p.z <= viper_ground_height(&e->world, p.x, p.y)) { out[0] = p.x; out[1] = p.y; out[2] = p.z; return 1; }
    }
    return 0;
}

int viper_get_hud(const ViperEnv* e, int i, ViperHud* h) {
    if (i < 0 || i >= e->n_jets) return 0;
    const JetState* j = &e->jets[i];
    memset(h, 0, sizeof(*h));
    uint64_t seen = e->trk_own[i] | e->trk_team[j->team & 1];
    for (int c = 0; c < 64 && h->n_tracks < VIPER_HUD_TRACKS; c++) {
        Vec3 p, v; float rc; int kd;
        if (c == i || !((seen >> c) & 1) || !viper_entity(e, c, j->team, &p, &v, &rc, &kd)) continue;
        ViperHudTrack* t = &h->tracks[h->n_tracks++];
        t->code = (int16_t)c; t->kind = (int8_t)kd;
        t->pos[0] = p.x; t->pos[1] = p.y; t->pos[2] = p.z; t->vel[0] = v.x; t->vel[1] = v.y; t->vel[2] = v.z;
        t->range = v3len(v3sub(p, j->rb.pos));
        Vec3 b = qrot_inv(j->rb.q, v3sub(p, j->rb.pos));
        t->az = atan2f(b.y, b.x); t->el = atan2f(-b.z, sqrtf(b.x * b.x + b.y * b.y));
    }
    for (int c = 0; c < 64 && h->n_rwr < VIPER_HUD_RWR; c++) {
        if (!e->rwr[i][c]) continue;
        Vec3 p, v; float rc; int kd;
        if (!viper_entity(e, c, j->team, &p, &v, &rc, &kd)) continue;
        ViperHudRwr* r = &h->rwr[h->n_rwr++];
        Vec3 b = qrot_inv(j->rb.q, v3sub(p, j->rb.pos));
        r->code = (int16_t)c; r->state = e->rwr[i][c]; r->bearing = atan2f(b.y, b.x); r->range = v3len(v3sub(p, j->rb.pos));
        r->is_sam = (c >= ENT_SAM0 && c < ENT_GROUND0); r->is_missile = (c >= ENT_MISSILE0);
    }
    h->ccip_valid = (uint8_t)ccip(e, j, h->ccip);
    float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
    h->ils_loc = vclampf(cr / 150.0f, -1, 1);
    h->ils_gs = (al < 300.0f) ? vclampf((atan2f(hh, 300.0f - al) / 0.017453293f - 3.0f) / 1.5f, -1, 1) : 0.0f;
    h->runway_range = sqrtf(al * al + cr * cr);
    h->atc = e->agent[i].atc;
    h->intent_mode = e->agent[i].intent.mode; h->intent_roe = e->agent[i].intent.roe;
    return 1;
}

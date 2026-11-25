/* viper_env.c - main step/reset orchestration, observation writing, reward shaping.
 * Zero heap allocation anywhere in step/reset. Observations are ego-centric (body frame) and
 * scaled to [-1, 1]. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"

#define DEG2RAD 0.017453293f
#define PI_F    3.14159265f

/* ------------------------------------------------------------------ helpers */
static float lg_range(float r) { return vclampf(log10f(1.0f + r) / 2.5f - 1.0f, -1.0f, 1.0f); }   /* 0..~316 km */
static float smooth_abs(float x) { return sqrtf(x * x + 0.01f) - 0.1f; }

static float specific_energy(const JetState* j) { return -j->rb.pos.z + j->V * j->V / (2.0f * VIPER_G0); }

static int is_enemy_kind(int k) { return k == EK_ENEMY_JET || k == EK_SAM || k == EK_HOSTILE_GND; }

/* ------------------------------------------------------------------ reset / init */
void viper_env_set_preset(ViperEnv* e, const ViperPhysicsPreset* p) {
    e->world.preset = *p;
    if (!isfinite(e->world.preset.density_mult) || e->world.preset.density_mult < 0.75f || e->world.preset.density_mult > 1.25f)
        e->world.preset.density_mult = 1.0f;
}

void viper_env_reset(ViperEnv* e) {
    if (e->next_episode_seed) {
        e->rng_state = e->next_episode_seed;
        if (e->next_episode_level <= 10) e->curriculum_level = e->next_episode_level;
        e->next_episode_seed = 0;
    }
    if (!e->rng_state) e->rng_state = 0xC0FFEEu;
    e->episode_seed = e->rng_state & 0x00FFFFFFu;
    if (!e->episode_seed) e->episode_seed = 1;
    e->rng_state = e->episode_seed;
    e->episode_level = e->curriculum_level;
    e->episode_success = 0;
    viper_scenario_generate(e);
    e->tick = 0; e->time_s = 0.0f;
    e->log.ep_return = 0.0f; e->log.ep_len = 0;
    memset(e->trk_own, 0, sizeof(e->trk_own)); memset(e->trk_team, 0, sizeof(e->trk_team));
    memset(e->rwr, 0, sizeof(e->rwr));
    memset(e->trk_hist, 0, sizeof(e->trk_hist));
    e->intent_shifts = (e->scenario_mode == SCEN_MIXED);
    e->next_shift_s = 20.0f + (float)(viper_rnd(e) % 30);
    for (int i = e->n_agents; i < e->n_jets; i++) {          /* exploiter / opponent profiles */
        AgentState* a = &e->agent[i];
        if (e->jets[i].team != 1) continue;
        if (e->red_profile == 1) { a->intent.aggr = 0.3f; a->intent.des_speed = 280.0f; }
        else if (e->red_profile == 2) { a->intent.aggr = 0.15f; a->intent.roe = 0; }
        else if (e->red_profile == 3) { a->intent.aggr = 1.0f; }
    }
    viper_sensors_update(e);
    for (int i = 0; i < e->n_jets; i++) {
        AgentState* a = &e->agent[i];
        a->E_prev = specific_energy(&e->jets[i]);
        a->phi_prev = 0.0f;
        a->ap_i = 0.4f;
        for (int s = 0; s < 16; s++) a->ent[s] = ENT_NONE;
    }
}

void viper_env_init(ViperEnv* e, uint32_t seed, int n_agents, int scenario, int curriculum) {
    float* o = e->observations; float* fo = e->final_observations; float* fp = e->final_privileged;
    int32_t* ac = e->actions; float* r = e->rewards;
    unsigned char* t = e->terminals; unsigned char* tr = e->truncations; const float* hm = e->heightmap;
    memset(e, 0, sizeof(*e));
    e->observations = o; e->final_observations = fo; e->final_privileged = fp;
    e->actions = ac; e->rewards = r; e->terminals = t; e->truncations = tr;
    e->heightmap = hm; e->external_heightmap = hm;
    if (n_agents < 1) n_agents = 1;
    if (n_agents > 4) n_agents = 4;
    e->player_jet = 255;
    e->dr_scale = 1.0f;
    {   /* shared terrain pool: built once per process (host); the CUDA build mirrors it to the device in viper_cuda_env_setup */
#ifndef __CUDA_ARCH__
        static int pool_ready = 0;
        if (!pool_ready) { viper_terrain_pool_init(); pool_ready = 1; }
#endif
    }
    e->n_agents = (uint8_t)n_agents;
    e->scenario_mode = (uint8_t)scenario; e->curriculum_level = (uint8_t)curriculum;
    e->rng_state = seed ? seed : 0xC0FFEEu;
    viper_world_default(&e->world);
    e->world.heightmap = hm;
    viper_env_reset(e);
    /* stagger episode phase so parallel envs do not all reset on the same tick */
    e->tick = viper_rnd(e) % (e->max_ticks / 2 + 1);
}

/* ------------------------------------------------------------------ observation */
typedef struct { float score; int code; int kind; Vec3 p, v; } Cand;

static void write_obs(ViperEnv* e, int i, float* o) {
    const JetState* j = &e->jets[i];
    AgentState* a = &e->agent[i];
    memset(o, 0, sizeof(float) * VIPER_OBS_DIM);
    if (!j->alive && j->crash_reason == 0) return;
    float h = -j->rb.pos.z;
    float vh = -j->rb.vel.z;
    float E = specific_energy(j);
    float Edot = (E - a->E_prev) / VIPER_AI_DT; a->E_prev = E;
    float* p = o;
    p[0] = vclampf(h / 10000.0f, -1, 1);
    p[1] = vclampf(j->agl / 5000.0f, -1, 1);
    p[2] = vclampf(j->mach / 2.0f, -1, 1);
    p[3] = vclampf(j->V / 600.0f, -1, 1);
    p[4] = sinf(j->pitch); p[5] = cosf(j->pitch); p[6] = sinf(j->roll); p[7] = cosf(j->roll);
    p[8] = vclampf(j->alpha / 0.6f, -1, 1);
    p[9] = vclampf(j->beta / 0.35f, -1, 1);
    p[10] = vclampf(j->rb.omega.x / 4.0f, -1, 1);
    p[11] = vclampf(j->rb.omega.y / 2.0f, -1, 1);
    p[12] = vclampf(j->rb.omega.z / 1.5f, -1, 1);
    p[13] = vclampf(j->nz / 9.0f, -1, 1);
    p[14] = vclampf(Edot / 100.0f, -1, 1);
    p[15] = vclampf(j->fuel_kg / F16_FUEL_INIT * 2.0f - 1.0f, -1, 1);
    p[16] = vclampf(j->gun_rounds / 511.0f * 2.0f - 1.0f, -1, 1);
    p[17] = j->gear_pos * 2.0f - 1.0f;
    p[18] = j->wow ? 1.0f : -1.0f;
    p[19] = j->radar_on ? 1.0f : -1.0f;
    p[20] = j->power * 2.0f - 1.0f;
    p[21] = j->ab * 2.0f - 1.0f;
    p[22] = vclampf(vh / 150.0f, -1, 1);
    /* combat missions: high-resolution vertical speed (1 m/s = 0.1) instead of groundspeed; traffic modes unchanged */
    p[23] = (a->intent.mode == MODE_TAKEOFF_TRANSIT || a->intent.mode == MODE_LAND) ? vclampf(j->gs / 600.0f, -1, 1) : vclampf(vh / 10.0f, -1, 1);
    p[24] = sinf(j->yaw); p[25] = cosf(j->yaw);
    p[26] = vclampf(j->n_amraam / 4.0f, 0, 1);
    p[27] = vclampf(j->n_aim9 / 2.0f, 0, 1);
    p[28] = vclampf(j->n_harm / 3.0f, 0, 1);
    p[29] = vclampf(j->n_bomb / 4.0f, 0, 1);
    p[30] = vclampf(j->health * 2.0f - 1.0f, -1, 1);

    /* airfield / traffic sub-block */
    float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
    Vec3 to_thr = v3sub(e->runway.threshold, j->rb.pos);
    Vec3 tb = qrot_inv(j->rb.q, to_thr);
    float rr = v3len(to_thr);
    float gsdev = 0.0f;
    if (al < 300.0f) gsdev = vclampf((atan2f(hh, 300.0f - al) / DEG2RAD - 3.0f) / 5.0f, -1, 1);
    p[31] = lg_range(rr);
    p[32] = rr > 1.0f ? sinf(atan2f(tb.y, tb.x)) : 0.0f;
    p[33] = rr > 1.0f ? cosf(atan2f(tb.y, tb.x)) : 1.0f;
    p[34] = gsdev;
    p[35] = vclampf(cr / 200.0f, -1, 1);
    p[36] = sinf(j->yaw - e->runway.heading);
    if (a->atc < 7) p[37 + a->atc] = 1.0f;
    /* CAS only: the landing glideslope/localizer slots are unused, so carry high-resolution bomb-release cues instead
       (log-compressed range cannot resolve the ~200 m release window): p[34] = (ground range - ballistic range)/350,
       p[35] = lateral offset of the target in body frame /500 m. Other modes are unchanged. */
    if (a->intent.mode == MODE_CAS) {
        float dx = a->intent.wp.x - j->rb.pos.x, dy = a->intent.wp.y - j->rb.pos.y;
        float dg = sqrtf(dx * dx + dy * dy);
        float rb = 0.946f * j->gs * sqrtf(2.0f * fmaxf(j->agl, 0.0f) / VIPER_G0) + 130.0f;
        p[34] = vclampf((dg - rb) / 350.0f, -1.0f, 1.0f);
        Vec3 wbody = qrot_inv(j->rb.q, v3sub(a->intent.wp, j->rb.pos));
        p[35] = vclampf(wbody.y / 500.0f, -1.0f, 1.0f);
    }

    /* High-resolution ILS cues preserve the broad global features above while
       giving the actor meter/degree-scale feedback in the flare window. */
    float glide_angle_deg = atan2f(hh, fmaxf(300.0f - al, 50.0f)) / DEG2RAD;
    float glide_error_deg = glide_angle_deg - 3.0f;
    float heading_error = atan2f(sinf(j->yaw - e->runway.heading),
                                 cosf(j->yaw - e->runway.heading));
    p[44] = tanhf(j->agl / 50.0f);              /* radar altitude */
    p[45] = tanhf(vh / 10.0f);                  /* vertical speed, positive up */
    p[46] = tanhf(cr / 50.0f);                  /* localizer */
    p[47] = tanhf(glide_error_deg / 3.0f);      /* glideslope error */
    p[48] = tanhf(heading_error / 0.2f);       /* runway heading error */
    if (a->intent.mode == MODE_SEAD) {
        /* SEAD has no use for the ILS cues: p[46..48] carry forward terrain clearance instead (cycle 7; SEAD only - the frozen CAS/WVR/BVR policies read these slots, a CAS policy fell from 96.7 to 0 % when they were overwritten). Clearance above the highest of three
           samples on the ground track at 0.5/1x the probe range (+1.5, +4, +8 km), tanh(clearance / 600 m): +1 = clear, 0 = at terrain height, < 0 = a ridge higher than us. */
        float gx = j->rb.vel.x, gy = j->rb.vel.y, gsp = sqrtf(gx * gx + gy * gy);
        float ux = gsp > 20.0f ? gx / gsp : cosf(j->yaw), uy = gsp > 20.0f ? gy / gsp : sinf(j->yaw);
        static const float PROBE[3] = { 1500.0f, 4000.0f, 8000.0f };
        for (int k = 0; k < 3; k++) {
            float cmin = 1e9f;
            for (int m = 1; m <= 2; m++) {
                float d = PROBE[k] * (float)m * 0.5f;
                float c = h - viper_ground_height(&e->world, j->rb.pos.x + ux * d, j->rb.pos.y + uy * d);
                if (c < cmin) cmin = c;
            }
            p[46 + k] = tanhf(cmin / 600.0f);
        }
        p[34] = a->cycle ? 1.0f : 0.0f;       /* SEAD has no glideslope: mission-computer attack (0) / egress (1) cue (cycle 9) */
        p[35] = (float)a->evade_dir;          /* ... and no localizer: commanded missile-break direction (-1 / 0 / +1) */
    }

    /* commander intent */
    float* q = o + VIPER_OWN_DIM;
    const CommanderIntent* in = &a->intent;
    if (in->mode < MODE_N) q[in->mode] = 1.0f;
    Vec3 wpv = v3sub(in->wp, j->rb.pos);
    if (in->mode == MODE_LAND) wpv = v3sub(v3(300.0f, 0, 0), j->rb.pos);
    Vec3 wb = qrot_inv(j->rb.q, wpv);
    float wr = v3len(wpv);
    q[7] = lg_range(wr);
    q[8] = atan2f(wb.y, wb.x) / PI_F;
    q[9] = atan2f(-wb.z, sqrtf(wb.x * wb.x + wb.y * wb.y)) / (0.5f * PI_F);
    /* combat missions: altitude error vs commanded altitude (high resolution, 100 m = 0.2) */
    q[10] = (in->mode == MODE_TAKEOFF_TRANSIT || in->mode == MODE_LAND) ? vclampf(in->des_alt / 10000.0f, -1, 1)
                                                                         : vclampf((in->des_alt - h) / 500.0f, -1, 1);
    q[11] = vclampf((in->des_speed - j->V) / 60.0f, -1.0f, 1.0f);   /* airspeed error vs commanded speed (high resolution: 10 m/s = 0.17) */
    q[12] = in->roe ? 1.0f : -1.0f;
    q[13] = in->aggr * 2.0f - 1.0f;
    q[14] = in->override_ok ? 1.0f : -1.0f;
    q[15] = (float)(e->tick * (e->substeps ? e->substeps : 10)) / (float)(e->max_ticks * 10) * 2.0f - 1.0f;

    /* entity slots: K nearest / highest priority */
    Cand best[VIPER_SLOTS]; int nb = 0;
    uint64_t seen = e->trk_own[i] | e->trk_team[j->team & 1];
    for (int c = 0; c < 64; c++) {
        if (c == i) continue;
        Vec3 ep, ev; float rcs; int kind;
        if (!viper_entity(e, c, j->team, &ep, &ev, &rcs, &kind)) continue;
        int vis = (int)((seen >> c) & 1);
        if (kind == EK_ALLY_JET) vis = 1;
        if (kind == EK_SAM && j->team == 0) vis = 1;   /* pre-briefed / HTS site coordinates: a silent or masked site stays on the display (its RWR flag reads 0) */
        if (kind == EK_MISSILE && e->rwr[i][c] == 3) vis = 1;
        if (kind == EK_MISSILE && e->missiles[c - ENT_MISSILE0].team == j->team) vis = 1;
        if (kind == EK_FRIENDLY_GND && !vis) vis = (v3len(v3sub(ep, j->rb.pos)) < 12000.0f);
        if (!vis) continue;
        float r = v3len(v3sub(ep, j->rb.pos));
        float w = 1.0f;
        if (kind == EK_MISSILE) w = (e->rwr[i][c] == 3) ? 10.0f : 1.5f;
        else if (kind == EK_ENEMY_JET || kind == EK_SAM) w = 2.0f;
        Cand cd; cd.score = r / w; cd.code = c; cd.kind = kind; cd.p = ep; cd.v = ev;
        if (nb < VIPER_SLOTS) { best[nb++] = cd; }
        else {
            int worst = 0;
            for (int k = 1; k < nb; k++) if (best[k].score > best[worst].score) worst = k;
            if (cd.score < best[worst].score) best[worst] = cd;
        }
    }
    for (int s = 0; s < 16; s++) a->ent[s] = ENT_NONE;
    for (int s = 0; s < nb; s++) {
        /* insertion by score (ascending) so slot order is stable/priority-sorted */
        int k = s;
        while (k > 0 && best[k].score < best[k - 1].score) { Cand t = best[k]; best[k] = best[k - 1]; best[k - 1] = t; k--; }
    }
    float* sl = o + VIPER_OWN_DIM + VIPER_INTENT_DIM;
    for (int s = 0; s < nb; s++) {
        const Cand* cd = &best[s];
        float* f = sl + s * VIPER_SLOT_DIM;
        Vec3 rel = v3sub(cd->p, j->rb.pos);
        float r = v3len(rel) + 1e-3f;
        Vec3 ub = qrot_inv(j->rb.q, v3scale(rel, 1.0f / r));
        Vec3 vrel = v3sub(cd->v, j->rb.vel);
        float closure = -v3dot(rel, vrel) / r;
        float spd = v3len(cd->v);
        float aspect = 0.0f;
        if (spd > 5.0f) aspect = acosf(vclampf(-v3dot(v3scale(cd->v, 1.0f / spd), v3scale(rel, 1.0f / r)) * -1.0f, -1, 1)) / PI_F;
        a->ent[s] = (int8_t)cd->code;
        f[0] = 1.0f;
        f[1] = ((float)cd->kind - 4.0f) / 3.0f;
        f[2] = ub.x; f[3] = ub.y; f[4] = ub.z;
        f[5] = lg_range(r);
        f[6] = vclampf(closure / 1000.0f, -1, 1);
        f[7] = aspect * 2.0f - 1.0f;
        f[8] = e->rwr[i][cd->code] / 3.0f;
        int inwez = 0;
        if (cd->kind == EK_ENEMY_JET) {
            float off = acosf(vclampf(ub.x, -1, 1));
            inwez = (j->n_amraam > 0 && r < 40000.0f && off < 0.8f) || (j->n_aim9 > 0 && r < 8000.0f && off < 0.9f) ||
                    (j->gun_rounds >= 10 && r < 900.0f && off < 0.05f);
        } else if (cd->kind == EK_SAM) inwez = (j->n_harm > 0 && r < 90000.0f);
        else if (cd->kind == EK_HOSTILE_GND) inwez = (j->n_bomb > 0 && r < 15000.0f);
        f[9] = inwez ? 1.0f : 0.0f;
        f[10] = (j->target == cd->code) ? 1.0f : 0.0f;
        f[11] = vclampf(-rel.z / 10000.0f, -1, 1);
        f[12] = (cd->kind == EK_ALLY_JET || cd->kind == EK_FRIENDLY_GND) ? 1.0f :
                (cd->kind == EK_TRAFFIC ? 0.0f : (cd->kind == EK_MISSILE ? (e->missiles[cd->code - ENT_MISSILE0].team == j->team ? 1.0f : -1.0f) : -1.0f));
        f[13] = vclampf(spd / 600.0f, -1, 1);
        if (cd->kind == EK_SAM) f[13] = viper_harm_in_flight(e, j->team, cd->code - ENT_SAM0) ? 1.0f : 0.0f;   /* a site never moves: the speed slot says 'friendly HARM on the way' */
    }
}

void viper_env_write_obs_agent(ViperEnv* e, int i, float* out) { write_obs(e, i, out); }

void viper_env_write_obs(ViperEnv* e) {
    for (int i = 0; i < e->n_agents; i++) write_obs(e, i, e->observations + (size_t)i * VIPER_OBS_DIM);
}

void viper_env_privileged(const ViperEnv* e, int agent, float* out) {
    memset(out, 0, sizeof(float) * VIPER_PRIV_DIM);
    const JetState* j = &e->jets[agent];
    int n = 0;
    float used[2] = { -1, -1 };
    (void)used;
    int pick[2] = { -1, -1 }; float pr[2] = { 1e30f, 1e30f };
    for (int k = 0; k < e->n_jets; k++) {
        const JetState* o = &e->jets[k];
        if (!o->alive || o->team == j->team) continue;
        float r = v3len(v3sub(o->rb.pos, j->rb.pos));
        if (r < pr[0]) { pr[1] = pr[0]; pick[1] = pick[0]; pr[0] = r; pick[0] = k; }
        else if (r < pr[1]) { pr[1] = r; pick[1] = k; }
    }
    for (int s = 0; s < 2; s++) {
        if (pick[s] < 0) { n += 4; continue; }
        const JetState* o = &e->jets[pick[s]];
        out[n++] = vclampf(o->rb.vel.x / 600.0f, -1, 1); out[n++] = vclampf(o->rb.vel.y / 600.0f, -1, 1);
        out[n++] = vclampf(o->rb.vel.z / 600.0f, -1, 1); out[n++] = o->health * 2.0f - 1.0f;
    }
    float burn = 0.0f, inb = 1.0f;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (!ms->active || ms->team == j->team) continue;
        float r = v3len(v3sub(ms->pos, j->rb.pos));
        if (ms->target == agent && r / 50000.0f < inb) { inb = r / 50000.0f; burn = fmaxf(0.0f, 8.0f - ms->age) / 8.0f; }
    }
    out[8] = burn; out[9] = inb * 2.0f - 1.0f;
    /* air-combat critic: replace the (rarely useful) 2nd-enemy block with ground-truth threat-missile kinematics -
       time-to-impact, closing speed, missile speed (energy), and whether a hostile radar holds a lock on us */
    if (e->scenario_cur == SCEN_BVR || e->scenario_cur == SCEN_WVR) {
        float tti = 1.0f, clos = 0.0f, mv = 0.0f, lock = -1.0f, bestr = 1e30f;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
            const MissileState* ms = &e->missiles[m];
            if (!ms->active || ms->team == j->team || ms->target != agent) continue;
            Vec3 rel = v3sub(ms->pos, j->rb.pos); float r = v3len(rel) + 1.0f;
            if (r >= bestr) continue;
            bestr = r;
            Vec3 vr = v3sub(ms->vel, j->rb.vel);
            float cl = -v3dot(rel, vr) / r;
            clos = cl; mv = v3len(ms->vel);
            tti = (cl > 20.0f) ? r / cl : 60.0f;
        }
        for (int k = 0; k < e->n_jets; k++) if (e->jets[k].team != j->team && e->jets[k].alive && e->rwr[agent][k] == 2) lock = 1.0f;
        out[4] = vclampf(tti / 60.0f, 0.0f, 1.0f); out[5] = vclampf(clos / 1500.0f, -1.0f, 1.0f);
        out[6] = vclampf(mv / 1500.0f, 0.0f, 1.0f); out[7] = lock;
    }
    for (int s = 0; s < VIPER_MAX_SAMS && 10 + s < VIPER_PRIV_DIM; s++)
        out[10 + s] = e->sams[s].alive ? e->sams[s].state / 3.0f : -1.0f;
}

void viper_env_auxiliary(const ViperEnv* e, int agent, float* out) {
    memset(out, 0, sizeof(float) * VIPER_AUX_DIM);
    if (agent < 0 || agent >= e->n_jets) return;
    const JetState* j = &e->jets[agent];
    int best = -1; float br = 1e30f;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        const SamState* sm = &e->sams[s];
        if (!sm->alive) continue;
        float r = v3len(v3sub(sm->pos, j->rb.pos));
        if (r < br) { best = s; br = r; }
    }
    if (best >= 0) {
        Vec3 rel = qrot_inv(j->rb.q, v3sub(e->sams[best].pos, j->rb.pos));
        out[0] = vclampf(rel.x / 80000.0f, -1.0f, 1.0f);
        out[1] = vclampf(rel.y / 80000.0f, -1.0f, 1.0f);
        out[2] = vclampf(rel.z / 80000.0f, -1.0f, 1.0f);
        out[3] = 1.0f;
    } else out[3] = -1.0f;
    float tti = 60.0f; int found = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (!ms->active || ms->team == j->team || ms->target != agent) continue;
        Vec3 rel = v3sub(ms->pos, j->rb.pos), vr = v3sub(ms->vel, j->rb.vel);
        float r = v3len(rel) + 1.0f, cl = -v3dot(rel, vr) / r;
        float t = cl > 1.0f ? r / cl : 60.0f;
        if (!found || t < tti) { tti = t; found = 1; }
    }
    out[4] = vclampf(tti / 60.0f, 0.0f, 1.0f);
    out[5] = found ? 1.0f : -1.0f;
}

/* ------------------------------------------------------------------ rewards */
static float combat_potential(const ViperEnv* e, int i) {
    const JetState* j = &e->jets[i];
    int sc = e->scenario_cur;
    if (sc == SCEN_BVR || sc == SCEN_WVR) {
        float br = 1e9f; const JetState* t = 0;
        for (int k = 0; k < e->n_jets; k++) {
            const JetState* o = &e->jets[k];
            if (!o->alive || o->team == j->team) continue;
            float r = v3len(v3sub(o->rb.pos, j->rb.pos));
            if (r < br) { br = r; t = o; }
        }
        if (!t) return 1.0f;
        Vec3 rel = v3sub(t->rb.pos, j->rb.pos);
        Vec3 fwd = qrot(j->rb.q, v3(1, 0, 0));
        float off = acosf(vclampf(v3dot(fwd, rel) / (br + 1e-3f), -1, 1));
        Vec3 tf = qrot(t->rb.q, v3(1, 0, 0));
        float ata = acosf(vclampf(v3dot(tf, rel) / (br + 1e-3f), -1, 1));   /* 0 = we are behind the target */
        float ang = 0.5f * (1.0f - off / PI_F) + 0.5f * (ata / PI_F);
        float rng = expf(-br / 15000.0f);
        return ang * (0.3f + 0.7f * rng);
    }
    if (sc == SCEN_SEAD || sc == SCEN_CAS) {
        float d = 1e9f;
        if (sc == SCEN_SEAD) { for (int s = 0; s < VIPER_MAX_SAMS; s++) if (e->sams[s].alive) d = fminf(d, v3len(v3sub(e->sams[s].pos, j->rb.pos))); }
        else { for (int g = 0; g < VIPER_MAX_GROUND; g++) if (e->ground[g].alive && e->ground[g].type != GU_FRIENDLY_TROOPS) d = fminf(d, v3len(v3sub(e->ground[g].pos, j->rb.pos))); }
        if (d > 1e8f) return 1.0f;
        float phi = 1.0f - fminf(d / 60000.0f, 1.0f);
        if (sc == SCEN_CAS && j->n_bomb > 0) {
            /* dense CCIP-window shaping: be at the ballistic release distance from the nearest hostile, heading at it */
            float hd = 1e9f, dx = 0, dy = 0;
            for (int g = 0; g < VIPER_MAX_GROUND; g++) {
                if (!e->ground[g].alive || e->ground[g].type == GU_FRIENDLY_TROOPS) continue;
                float ax = e->ground[g].pos.x - j->rb.pos.x, ay = e->ground[g].pos.y - j->rb.pos.y;
                float dd = sqrtf(ax * ax + ay * ay);
                if (dd < hd) { hd = dd; dx = ax; dy = ay; }
            }
            float ccip = 0.946f * j->gs * sqrtf(2.0f * fmaxf(j->agl, 1.0f) / VIPER_G0) + 130.0f;
            float ahead = (dx * cosf(j->yaw) + dy * sinf(j->yaw)) > 0.0f ? 1.0f : 0.0f;
            float lat = fabsf(-dx * sinf(j->yaw) + dy * cosf(j->yaw));
            phi += 0.5f * ahead * expf(-fabsf(hd - ccip) / 1500.0f) * expf(-lat / 400.0f);
        }
        return phi;
    }
    return 0.0f;
}

static int count_enemy_jets(const ViperEnv* e, int team) {
    int n = 0;
    for (int k = 0; k < e->n_jets; k++) if (e->jets[k].alive && e->jets[k].team != team) n++;
    return n;
}

/* ------------------------------------------------------------------ commander intent shifts */
static float intent_potential(const ViperEnv* e, int i) {
    const JetState* j = &e->jets[i];
    const CommanderIntent* in = &e->agent[i].intent;
    float dx = in->wp.x - j->rb.pos.x, dy = in->wp.y - j->rb.pos.y, d = sqrtf(dx * dx + dy * dy);
    if (in->mode == MODE_RTB) return -d / 40000.0f;
    if (in->mode == MODE_ESCORT) return -d / 12000.0f;
    return combat_potential(e, i);
}

static void apply_intent_shift(ViperEnv* e, int i) {
    JetState* j = &e->jets[i];
    AgentState* a = &e->agent[i];
    CommanderIntent* in = &a->intent;
    uint32_t r = viper_rnd(e) % 4;
    if (r == 0) in->roe ^= 1;                                           /* WEAPONS_TIGHT <-> WEAPONS_FREE */
    else if (r == 1) in->aggr = viper_rndf(e, 0.1f, 1.0f);
    else {
        static const uint8_t air[3] = { MODE_ENGAGE_AIR, MODE_ESCORT, MODE_RTB };
        static const uint8_t sead[3] = { MODE_SEAD, MODE_ESCORT, MODE_RTB };
        static const uint8_t cas[3] = { MODE_CAS, MODE_ESCORT, MODE_RTB };
        const uint8_t* tbl = (e->scenario_cur == SCEN_SEAD) ? sead : (e->scenario_cur == SCEN_CAS ? cas : air);
        uint8_t m = tbl[viper_rnd(e) % 3];
        in->mode = m;
        if (m == MODE_RTB) { in->wp = v3(-8000.0f, 0.0f, -600.0f); in->des_alt = 600.0f; in->des_speed = 160.0f; }
        else if (m == MODE_ESCORT) {
            float hd = j->yaw;
            in->wp = v3(j->rb.pos.x + 9000.0f * cosf(hd), j->rb.pos.y + 9000.0f * sinf(hd), j->rb.pos.z);
            in->des_alt = -j->rb.pos.z; in->des_speed = 230.0f;
        }
    }
    a->phi_intent_prev = intent_potential(e, i);
    a->phi_prev = combat_potential(e, i);
}

/* ------------------------------------------------------------------ step */
void viper_env_step(ViperEnv* e) {
    const int n = e->n_agents;
    memset(e->rewards, 0, sizeof(float) * (size_t)n);
    memset(e->terminals, 0, (size_t)n);
    memset(e->truncations, 0, (size_t)n);
    memset(e->ev, 0, sizeof(e->ev));

    ViperCmd cmd[VIPER_MAX_JETS]; int wpn[VIPER_MAX_JETS], cm[VIPER_MAX_JETS];
    for (int i = 0; i < e->n_jets; i++) {
        JetState* j = &e->jets[i];
        wpn[i] = 0; cm[i] = 0;
        if (!j->alive) { viper_cmd_neutral(&cmd[i]); continue; }
        if (i < n && !e->agent[i].done) viper_action_to_cmd(j, e->actions + i * VIPER_ACT_BRANCHES, &cmd[i], &wpn[i], &cm[i]);
        else if (e->red_external && i >= n && j->team == 1) viper_action_to_cmd(j, e->red_actions + i * VIPER_ACT_BRANCHES, &cmd[i], &wpn[i], &cm[i]);
        else viper_autopilot_cmd(e, i, &cmd[i], &wpn[i], &cm[i]);
    }

    /* weapons, countermeasures, radar, target cycling */
    for (int i = 0; i < e->n_jets; i++) {
        JetState* j = &e->jets[i];
        AgentState* a = &e->agent[i];
        if (!j->alive) continue;
        if (cm[i] == 1 && j->cm_charges > 0 && j->cm_timer <= 0.0f) { j->cm_charges--; j->cm_timer = 4.0f; }
        if (cm[i] == 2 && a->radar_toggle_prev != 2) j->radar_on ^= 1;
        if (cm[i] == 3 && a->radar_toggle_prev != 3) {
            int start = -1;
            for (int s = 0; s < 16; s++) if (a->ent[s] == j->target) { start = s; break; }
            for (int s = 1; s <= 16; s++) {
                int code = a->ent[(start + s) & 15];
                Vec3 p, v; float rc; int kd;
                if (code >= 0 && code < ENT_TRAFFIC0 && viper_entity(e, code, j->team, &p, &v, &rc, &kd) && is_enemy_kind(kd)) {
                    j->target = (int8_t)code; break;
                }
            }
        }
        a->radar_toggle_prev = (uint8_t)cm[i];
        /* launch consent: a missile needs the same weapon commanded continuously for VIPER_LAUNCH_DWELL (master-arm / uncage dwell), so a
           policy that mashes random buttons cannot ripple its rack; guns and bomb release (a narrow CCIP window) are exempt */
        if (wpn[i] != WPN_NONE && wpn[i] == (int)j->sel_w) j->sel_t += VIPER_PHYS_DT * (float)(e->substeps ? e->substeps : VIPER_SUBSTEPS);
        else { j->sel_w = (uint8_t)wpn[i]; j->sel_t = 0.0f; }
        if (wpn[i] && (wpn[i] == WPN_GUN || (wpn[i] == WPN_HARM_BOMB && j->n_harm <= 0) || j->sel_t >= VIPER_LAUNCH_DWELL - 1e-3f)) viper_weapon_fire(e, i, wpn[i]);
    }

    /* physics: 10 sub-steps of 100 Hz; missiles at 50 ms */
    const int sub = e->substeps ? e->substeps : VIPER_SUBSTEPS;
    const float dtd = VIPER_PHYS_DT * (float)sub;                    /* seconds per decision (0.1 s at 10 Hz, 0.2 s at 5 Hz) */
    for (int k = 0; k < sub; k++) {
        for (int i = 0; i < e->n_jets; i++)
            if (e->jets[i].alive) viper_jet_step(&e->jets[i], &cmd[i], &e->world, VIPER_PHYS_DT);
        if ((k % 5) == 4) viper_weapons_step(e, 0.05f);
    }
    viper_traffic_step(e, dtd);
    viper_defenses_step(e, dtd);
    for (int i = 0; i < e->n_jets; i++) {
        if (e->jets[i].cm_timer > 0.0f) e->jets[i].cm_timer -= dtd;
        if (e->jets[i].wpn_cd > 0.0f) e->jets[i].wpn_cd -= dtd;
    }

    /* jet-jet collisions */
    for (int a = 0; a < e->n_jets; a++)
        for (int b = a + 1; b < e->n_jets; b++) {
            JetState *ja = &e->jets[a], *jb = &e->jets[b];
            if (ja->alive && jb->alive && v3len(v3sub(ja->rb.pos, jb->rb.pos)) < 25.0f) {
                ja->alive = jb->alive = 0; ja->crashed = jb->crashed = 1; ja->crash_reason = jb->crash_reason = CRASH_HULL;
            }
        }

    viper_sensors_update(e);
    e->tick++; e->time_s += dtd;

    /* auto-lock default target + ATC + rewards */
    int all_done = 1, truncate = (e->tick * (uint32_t)sub >= e->max_ticks * 10u);
    int enemies_alive = 0;
    for (int i = 0; i < n; i++) {
        JetState* j = &e->jets[i];
        AgentState* a = &e->agent[i];
        if (j->alive) {
            int valid = 0;
            if (j->target >= 0) { Vec3 p, v; float rc; int kd; valid = viper_entity(e, j->target, j->team, &p, &v, &rc, &kd) && is_enemy_kind(kd) && ((e->trk_team[j->team & 1] | e->trk_own[i]) >> j->target & 1); }
            if (!valid) {
                j->target = ENT_NONE; float br = 1e30f;
                for (int c = 0; c < ENT_GROUND0; c++) {
                    Vec3 p, v; float rc; int kd;
                    if (c == i || !((e->trk_own[i] | e->trk_team[j->team & 1]) >> c & 1)) continue;
                    if (!viper_entity(e, c, j->team, &p, &v, &rc, &kd) || !is_enemy_kind(kd)) continue;
                    float r = v3len(v3sub(p, j->rb.pos));
                    if (r < br) { br = r; j->target = (int8_t)c; }
                }
            }
            if (e->scenario_cur == SCEN_TRAFFIC_OPS) viper_atc_update(e, i);
            if (a->intent.mode == MODE_SEAD && e->dr_eff > 0.0f) { viper_sead_phase_update(e, i); viper_sead_evade_update(e, i); }
        }
        if (a->done) continue;
        all_done = 0;
    }

    enemies_alive = count_enemy_jets(e, 0);
    int sams_alive = 0, cas_targets_alive = 0;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) sams_alive += e->sams[s].alive;
    for (int g = 0; g < VIPER_MAX_GROUND; g++)
        if (e->ground[g].alive && e->ground[g].type == GU_HOSTILE_ARMOR) cas_targets_alive++;

    if (e->intent_shifts && e->scenario_cur != SCEN_TRAFFIC_OPS && e->time_s >= e->next_shift_s) {
        e->next_shift_s = e->time_s + viper_rndf(e, 25.0f, 60.0f);
        for (int i = 0; i < n; i++) if (e->jets[i].alive && !e->agent[i].done) apply_intent_shift(e, i);
    }

    all_done = 1;
    for (int i = 0; i < n; i++) {
        JetState* j = &e->jets[i];
        AgentState* a = &e->agent[i];
        float r = 0.0f;
        if (a->done) continue;
        r += e->ev[i];
        float phi = 0.0f; int success = 0, dead = !j->alive;
        float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
        switch (e->scenario_cur) {
        case SCEN_TRAFFIC_OPS: {
            int sep = viper_separation_check(e, i);
            if (sep == 2 && j->alive) { j->alive = 0; j->crashed = 1; j->crash_reason = CRASH_TRAFFIC; dead = 1; }
            else if (sep == 1) { r -= 0.05f; a->sep_violation = 1; }
            if (a->atc == ATC_HOLD_SHORT && j->gs > 5.0f) r -= 0.05f;             /* moving without clearance */
            if (a->intent.mode == MODE_TAKEOFF_TRANSIT) {
                phi = -v3len(v3sub(a->intent.wp, j->rb.pos)) / 12000.0f;
                if (j->wow) r -= 0.002f * fminf(fabsf(cr) / 10.0f, 1.0f);
                if (a->atc == ATC_FREE_AIRSPACE) success = 1;
            } else {
                float dx = al - 300.0f;
                float dist = sqrtf(dx * dx + cr * cr);
                float h_ref = fmaxf(300.0f - al, 0.0f) * tanf(3.0f * DEG2RAD);
                float glide_err = hh - h_ref;
                float heading_err = atan2f(sinf(j->yaw - e->runway.heading),
                                           cosf(j->yaw - e->runway.heading));
                float vh = -j->rb.vel.z;
                float sink_ref = -vclampf(j->gs * tanf(3.0f * DEG2RAD), 1.0f, 8.0f);
                if (hh < 18.0f) sink_ref = -fmaxf(0.35f, 0.17f * hh);
                /* Potential shaping supplies dense localizer, glideslope,
                   runway-heading and safe-flare sink feedback. */
                phi = -dist / 8000.0f
                      -0.20f * smooth_abs(cr / 50.0f)
                      -0.20f * smooth_abs(glide_err / 50.0f)
                      -0.10f * smooth_abs(heading_err / 0.2f)
                      -0.10f * smooth_abs((vh - sink_ref) / 5.0f);
                if (j->wow && al > 0.0f && al < 2700.0f && fabsf(cr) < 22.5f && j->gs < 3.0f) success = 1;
                if (j->wow && (al < -50.0f || al > 2700.0f || fabsf(cr) > 22.5f)) { r -= 0.5f; dead = 1; j->alive = 0; }  /* off-runway */
                r -= 0.0005f;                                    /* small time penalty: delaying touchdown never pays */
                if (!j->wow && al > 1500.0f && a->atc != ATC_GO_AROUND) {   /* floated past the touchdown zone: missed approach */
                    r -= 0.5f; dead = 1; j->alive = 0;
                }
            }
            if (j->alive && phi != 0.0f) r += 5.0f * (phi - a->phi_prev);
        } break;
        case SCEN_BVR: case SCEN_WVR: {
            /* missile defence: while a launch warning is up reward beaming (aspect ~90 deg) so the jet notches instead of
               flying straight; discourage mid-air collisions (every enemy inside 400 m) */
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
                const MissileState* ms = &e->missiles[m];
                if (!ms->active || ms->team == j->team || ms->target != i) continue;
                Vec3 los = v3sub(ms->pos, j->rb.pos); float rl = v3len(los) + 1.0f;
                Vec3 vd = v3scale(j->rb.vel, 1.0f / (j->V + 1.0f));
                float ca = v3dot(v3scale(los, 1.0f / rl), vd);
                r += 0.01f * sqrtf(fmaxf(0.0f, 1.0f - ca * ca)) * (rl < 20000.0f ? 1.0f : 0.0f);
                break;
            }
            for (int k = 0; k < e->n_jets; k++) {
                if (k == i || !e->jets[k].alive || e->jets[k].team == j->team) continue;
                if (v3len(v3sub(e->jets[k].rb.pos, j->rb.pos)) < 400.0f) { r -= 0.03f; break; }
            }
            /* energy discipline: a sustained max-G break bleeds the jet to a tumbling stall, so low airspeed costs reward */
            if (j->alive && !j->wow && j->V < 200.0f) r -= 0.004f * (200.0f - j->V) / 100.0f;
            phi = combat_potential(e, i);
            r += 0.4f * (phi - a->phi_prev);
            if (enemies_alive == 0) success = 1;
            break; }
        case SCEN_SEAD: {
            phi = combat_potential(e, i);
            /* SAM missiles currently guiding on this jet (bit per missile slot) */
            uint32_t sam_in = 0u;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
                const MissileState* ms = &e->missiles[m];
                if (ms->active && ms->type == MSL_SAM && ms->target == i) sam_in |= 1u << m;
            }
            float dphi = phi - a->phi_prev;
            /* approach shaping must never pay for flying into an active SAM engagement or a hillside: no positive progress credit while a SAM missile is
               inbound, or while below 300 m AGL and descending (it can still be lost by turning away) */
            if (dphi > 0.0f && (sam_in != 0u || (j->agl < 300.0f && j->rb.vel.z > 0.5f))) dphi = 0.0f;
            r += 0.2f * dphi;
            if (j->alive && !j->wow && j->agl < 250.0f) {                     /* smooth terrain danger zone, stronger when sinking */
                float sd = 1.0f - j->agl / 250.0f;
                r -= 0.03f * sd * sd * (1.0f + 2.0f * vclampf(j->rb.vel.z / 50.0f, 0.0f, 1.0f));
            }
            /* defeating an inbound SAM missile: a missile that was guiding on us last tick is gone/lost, and we were not hit (bounded: 3 x 0.2 per episode) */
            if (j->alive && a->health_prev > 0.0f && j->health >= a->health_prev - 1e-6f) {
                uint32_t gone = a->sam_in_prev & ~sam_in;
                while (gone && a->sam_def_credits < 2) { r += 0.05f; a->sam_def_credits++; gone &= gone - 1u; }
            }
            a->sam_in_prev = sam_in; a->health_prev = j->health;
            if (j->alive) r -= 0.0002f;                                       /* urgency: loitering costs on top of the global time penalty */
            if (sams_alive == 0) success = 1;
            } break;
        case SCEN_CAS:
            phi = combat_potential(e, i);
            r += 0.2f * (phi - a->phi_prev);
            if (cas_targets_alive == 0) success = 1;
            break;
        }
        a->phi_prev = phi;
        if (e->scenario_cur != SCEN_TRAFFIC_OPS && j->alive) r -= 0.0003f;   /* small time penalty: loitering never pays */
        if (e->intent_shifts && e->scenario_cur != SCEN_TRAFFIC_OPS && j->alive) {
            /* intent compliance: dense progress toward the commander's current tasking (bounded autonomy:
               no penalty while a missile warning is active - the pilot may break off and resume) */
            int mode = a->intent.mode;
            if (mode == MODE_RTB || mode == MODE_ESCORT) {
                float pi = intent_potential(e, i);
                r += 0.3f * (pi - a->phi_intent_prev);
                a->phi_intent_prev = pi;
                float dx = a->intent.wp.x - j->rb.pos.x, dy = a->intent.wp.y - j->rb.pos.y;
                if (mode == MODE_RTB && dx * dx + dy * dy < 4000.0f * 4000.0f) success = 1;   /* returned to base */
            }
            int ammo = j->n_amraam + j->n_aim9 + j->n_harm + j->n_bomb + j->gun_rounds / 10;
            if (a->ammo_prev > 0 && ammo < a->ammo_prev && a->intent.roe == 0) r -= 0.1f;   /* weapons-tight violation */
            a->ammo_prev = (int16_t)ammo;
        }
        if (e->scenario_cur != SCEN_TRAFFIC_OPS && j->alive && j->agl < 150.0f && j->V > 80.0f) r -= 0.01f;   /* low-altitude hazard */
        if (dead) {
            r -= 1.0f;
            /* controlled flight into terrain is worse than being shot down, so a policy cannot trade timeouts for ground impacts (SEAD) */
            if (e->scenario_cur == SCEN_SEAD && (j->crash_reason == CRASH_HULL || j->crash_reason == CRASH_SINK || j->crash_reason == CRASH_LATERAL)) r -= 0.4f;
            e->terminals[i] = 1; a->done = 1; e->log.n_crash++;
        }
        else if (success) { r += e->scenario_cur == SCEN_SEAD ? 1.2f : 1.0f; e->terminals[i] = 1; a->done = 1; e->log.n_success++; e->episode_success = 1; }
        /* mission timeout with sites still standing is a failed mission, not a free draw */
        if (truncate && !a->done && e->scenario_cur == SCEN_SEAD && j->alive && sams_alive > 0) r -= 0.75f;
        /* -1.5: room for the CFIT penalty (-1.4); SEAD +2.5: a SAM kill (+1.0) and the mission win (+1.2) land on the same tick */
        e->rewards[i] = vclampf(r, -1.5f, e->scenario_cur == SCEN_SEAD ? 2.5f : 1.0f);
        a->ep_return += e->rewards[i];
        if (!a->done) all_done = 0;
    }
    e->log.ep_return += (n > 0) ? e->rewards[0] : 0.0f;
    e->log.ep_len = e->tick;

    if (all_done || truncate) {
        /* Preserve the actual final state before auto-reset replaces observations.
           The trainer consumes this only for truncations; terminal episodes do not bootstrap. */
        if (e->final_observations)
            for (int i = 0; i < n; i++)
                write_obs(e, i, e->final_observations + (size_t)i * VIPER_OBS_DIM);
        if (e->final_privileged)
            for (int i = 0; i < n; i++)
                viper_env_privileged(e, i, e->final_privileged + (size_t)i * VIPER_PRIV_DIM);
        for (int i = 0; i < n; i++) {
            if (!e->agent[i].done) {
                if (truncate) e->truncations[i] = 1; else e->terminals[i] = 1;
            }
        }
        e->log.n_episodes++;
        e->log.last_crash = e->jets[0].crash_reason; e->log.last_mode = e->agent[0].intent.mode;
        e->log.last_x = e->jets[0].rb.pos.x; e->log.last_agl = e->jets[0].agl;
        float ret = e->log.ep_return; uint32_t ne = e->log.n_episodes, ns = e->log.n_success, nc = e->log.n_crash;
        uint8_t lc = e->log.last_crash, lm = e->log.last_mode; float lx = e->log.last_x, la = e->log.last_agl;
        (void)ret;
        e->last_episode_seed = e->episode_seed;
        e->last_episode_level = e->episode_level;
        e->last_episode_success = e->episode_success;
        e->last_episode_return = e->log.ep_return;
        viper_env_reset(e);
        e->log.n_episodes = ne; e->log.n_success = ns; e->log.n_crash = nc;
        e->log.last_crash = lc; e->log.last_mode = lm; e->log.last_x = lx; e->log.last_agl = la;
    }
    for (int i = 0; i < n; i++) write_obs(e, i, e->observations + (size_t)i * VIPER_OBS_DIM);
}

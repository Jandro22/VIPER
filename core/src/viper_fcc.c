/* viper_fcc.c - Layer 1 fire control computer.  Everything the policy learns about the world passes through the track table
 * built here: stable track-ID -> slot mapping (never re-sorted by range), onboard-plausible measurements with optional error
 * hooks, cues, reference directions, the fire-control state machine and the hard masks.  No heap, CUDA-safe. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fpec.h"
#include "viper_fcc.h"
#include "viper_dlz_lut.h"

#define CD2R 0.017453293f
#define CPI  3.14159265f

static Vec3 cnorm(Vec3 a, Vec3 fb) { float n = v3len(a); return n > 1e-5f ? v3scale(a, 1.0f / n) : fb; }
static float cwrap(float a) { while (a > CPI) a -= 2.0f * CPI; while (a < -CPI) a += 2.0f * CPI; return a; }
static Vec3 chead(float h, float gam) { return v3(cosf(h) * cosf(gam), sinf(h) * cosf(gam), -sinf(gam)); }
static float ctrack(const JetState* j) { return (j->rb.vel.x * j->rb.vel.x + j->rb.vel.y * j->rb.vel.y > 25.0f) ? atan2f(j->rb.vel.y, j->rb.vel.x) : j->yaw; }
static float noise_u(uint32_t* s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x ? x : 0x9E3779B9u; return (float)(x >> 8) * (1.0f / 16777216.0f); }
/* u1 is capped at 1: above it the log turns positive and the square root returns NaN (about once per million draws) */
static float noise_n(uint32_t* s) { float u1 = fminf(noise_u(s) + 1e-6f, 1.0f), u2 = noise_u(s); return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * CPI * u2); }

static int hostile_type(int t) { return t == ETYPE_HOSTILE_AIR || t == ETYPE_SAM || t == ETYPE_GROUND || t == ETYPE_MISSILE_IN; }

void viper_fcc_reset(ViperEnv* e, int i) {
    FccState* f = &e->fcc[i];
    memset(f, 0, sizeof(*f));
    for (int s = 0; s < VIPER_N_SLOTS; s++) f->trk[s].code = -1;
    f->req_code = -1; f->support_msl = -1; f->release_in = -1.0f; f->ttt = 30.0f;
    f->noise_rng = (e->episode_seed * 2246822519u) ^ ((uint32_t)(i + 1) * 3266489917u);
    if (!f->noise_rng) f->noise_rng = 1u;
    if (e->noise.wind_err > 0.0f) { f->wind_err_x = e->noise.wind_err * noise_n(&f->noise_rng); f->wind_err_y = e->noise.wind_err * noise_n(&f->noise_rng); }
    if (e->noise.mass_err > 0.0f) f->mass_err = e->noise.mass_err * noise_n(&f->noise_rng);
}

int viper_fcc_slot_of(const ViperEnv* e, int i, int code) {
    for (int s = 0; s < VIPER_N_SLOTS; s++) if (e->fcc[i].trk[s].code == code) return s;
    return -1;
}

/* ---------------------------------------------------------------- bomb impact point (same integration as viper_weapons.c) */
int viper_fcc_ccip(const ViperEnv* e, const JetState* j, float* x, float* y) {
    return viper_fcc_ccrp(e, j, -viper_ground_height(&e->world, j->rb.pos.x, j->rb.pos.y), x, y);
}

/* continuously computed release point: where a bomb released now crosses the target's elevation (NED z) */
int viper_fcc_ccrp(const ViperEnv* e, const JetState* j, float tgt_z, float* x, float* y) {
    (void)e;
    Vec3 p = v3add(j->rb.pos, v3(0.0f, 0.0f, 1.0f)), v = j->rb.vel;
    for (int k = 0; k < 1200; k++) {
        float above = tgt_z - p.z;
        float h = (above > 400.0f && v.z * 0.2f < 0.5f * above) ? 0.2f : 0.05f;    /* coarse far above, exact near the target height */
        int n = h > 0.1f ? 4 : 1;
        float rho; viper_atmosphere(-p.z, &rho, 0, 0, 0);
        for (int q = 0; q < n; q++) {
            float spd = v3len(v);
            float dec = 0.00002f * spd * (rho / 1.225f);
            Vec3 a = v3sub(v3(0.0f, 0.0f, VIPER_G0), v3scale(v, dec));
            v = v3add(v, v3scale(a, 0.05f));
            p = v3add(p, v3scale(v, 0.05f));
        }
        if (p.z >= tgt_z && v.z > 0.0f) { *x = p.x; *y = p.y; return 1; }
    }
    return 0;
}

/* along/cross-track miss (m) of the present impact point relative to a ground target; along > 0 = the bomb would go long */
static void ccip_miss(const FccState* f, const JetState* j, Vec3 tgt, float* along, float* cross) {
    float h = ctrack(j), c = cosf(h), s = sinf(h);
    float ex = f->ccip_x - tgt.x, ey = f->ccip_y - tgt.y;
    *along = ex * c + ey * s;
    *cross = -ex * s + ey * c;
}

/* ---------------------------------------------------------------- weapon legality */
static int own_msl_on(const ViperEnv* e, int i, int type, int code, float max_age) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (ms->active && ms->type == type && ms->owner == i && ms->target == code && ms->age < max_age) return 1;
    }
    return 0;
}

static float track_pk(const ViperEnv* e, int i, const FccTrack* t, int wpn, int cls) {
    const JetState* j = &e->jets[i];
    Vec3 rel = v3sub(t->pos, j->rb.pos);
    float r = v3len(rel) + 1.0f;
    float spd = v3len(t->vel);
    float asp = 90.0f;
    if (spd > 20.0f) asp = acosf(vclampf(-v3dot(rel, t->vel) / (r * spd), -1.0f, 1.0f)) / CD2R;
    float alt = -j->rb.pos.z, dalt = -t->pos.z - alt;
    return viper_dlz_pk(wpn, j->mach, alt, asp, dalt, cls, r);
}

int viper_fcc_wpn_ok(const ViperEnv* e, int i, int code, int wpn) {
    const JetState* j = &e->jets[i];
    if (wpn == VWPN_NONE) return 1;
    if (e->agent[i].intent.roe == 0 || code < 0) return 0;
    int s = viper_fcc_slot_of(e, i, code);
    if (s < 0) return 0;
    const FccTrack* t = &e->fcc[i].trk[s];
    if (t->age > FCC_TMAX_AGE && !t->briefed) return 0;
    Vec3 rel = v3sub(t->pos, j->rb.pos);
    float r = v3len(rel) + 1.0f;
    float off = acosf(vclampf(v3dot(qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f)), rel) / r, -1.0f, 1.0f));
    uint64_t bit = code < 64 ? (1ull << code) : 0ull;
    switch (wpn) {
    case VWPN_AAM:
        if (j->n_amraam <= 0 || t->type != ETYPE_HOSTILE_AIR || !t->range_valid) return 0;
        if (!(((e->trk_team[j->team & 1] | e->trk_own[i]) & bit) != 0) || off >= 0.785f) return 0;
        if (own_msl_on(e, i, MSL_AMRAAM, code, 12.0f)) return 0;
        return track_pk(e, i, t, 0, DLZ_DEF_NONE) > 0.05f;
    case VWPN_IR:
        if (j->n_aim9 <= 0 || t->type != ETYPE_HOSTILE_AIR || !t->range_valid || r > FCC_IR_RANGE || off >= 0.52f) return 0;
        if (!(((e->trk_team[j->team & 1] | e->trk_own[i]) & bit) != 0) || own_msl_on(e, i, MSL_AIM9X, code, 25.0f)) return 0;
        return track_pk(e, i, t, 1, DLZ_DEF_NONE) > 0.05f;
    case VWPN_HARM:
        if (j->n_harm <= 0 || t->type != ETYPE_SAM || code < ENT_SAM0 || code >= ENT_GROUND0 || r > FCC_HARM_RANGE) return 0;
        return viper_harm_eligible(e, i, code - ENT_SAM0) && !viper_harm_in_flight(e, j->team, code - ENT_SAM0);
    case VWPN_BOMB: {
        if (j->n_bomb <= 0 || !(t->type == ETYPE_GROUND || (t->type == ETYPE_WAYPOINT && t->assigned))) return 0;
        float dx = rel.x, dy = rel.y;
        return dx * dx + dy * dy < FCC_BOMB_RANGE * FCC_BOMB_RANGE;
    }
    case VWPN_GUN:
        return j->gun_rounds >= 10 && t->type == ETYPE_HOSTILE_AIR && t->range_valid && r < FCC_GUN_RANGE && off < 0.14f;
    default: return 0;
    }
}

/* ---------------------------------------------------------------- terrain-aware notch heading */
static float path_clear(const ViperWorld* w, Vec3 p, float V, float hdg, float gam) {
    Vec3 d = chead(hdg, gam);
    float worst = 1e9f;
    for (int k = 1; k <= 5; k++) {
        float t = 1.8f * (float)k;
        Vec3 q = v3add(p, v3scale(d, V * t));
        float c = -q.z - viper_ground_height(w, q.x, q.y);
        if (c < worst) worst = c;
    }
    return worst;
}

static Vec3 notch_dir(const ViperEnv* e, const JetState* j, float bearing, float side, uint8_t* clear) {
    static const float OFF[5] = { 0.0f, 10.0f, -10.0f, 20.0f, -20.0f };
    float V = fmaxf(j->V, 120.0f);
    float base = bearing + side * 0.5f * CPI;
    float g0 = j->agl > 1500.0f ? -8.0f * CD2R : 0.0f;              /* beaming slightly nose-low puts the jet into the clutter */
    for (int gk = 0; gk < 3; gk++) {
        float gam = gk == 0 ? g0 : (gk == 1 ? 0.0f : 8.0f * CD2R);
        for (int o = 0; o < 5; o++) {
            float h = base + OFF[o] * CD2R;
            if (path_clear(&e->world, j->rb.pos, V, h, gam) > 150.0f) { *clear = 1; return chead(h, gam); }
        }
    }
    *clear = 0;
    return chead(base, 12.0f * CD2R);
}

/* ---------------------------------------------------------------- candidates */
typedef struct {
    int code, type, source, range_valid, emitter, briefed, assigned, rwr;
    float quality, prio;
    Vec3 pos, vel;
} FccCand;

static int observe(ViperEnv* e, int i, int code, FccCand* c) {
    const JetState* j = &e->jets[i];
    const AgentState* a = &e->agent[i];
    memset(c, 0, sizeof(*c));
    c->code = code; c->quality = 1.0f; c->range_valid = 1; c->source = SRC_DATALINK;
    if (code == ENT_WAYPOINT) {
        int mode = a->intent.mode;
        if (mode == MODE_LAND) return 0;
        c->type = ETYPE_WAYPOINT; c->pos = a->intent.wp; c->briefed = 1; c->assigned = mode == MODE_CAS || mode == MODE_SEAD;
        if (mode == MODE_CAS) c->pos.z = -viper_ground_height(&e->world, c->pos.x, c->pos.y);
        else c->pos.z = -fmaxf(a->intent.des_alt, -c->pos.z);
        c->prio = c->assigned ? 90.0f : 75.0f;
        return 1;
    }
    if (code == ENT_RUNWAY) {
        if (j->team != 0) return 0;
        c->type = ETYPE_RUNWAY; c->pos = e->runway.threshold; c->briefed = 1;
        c->assigned = a->intent.mode == MODE_LAND || a->intent.mode == MODE_RTB;
        c->prio = c->assigned ? 85.0f : 30.0f;
        return 1;
    }
    Vec3 p, v; float rcs; int kind;
    if (!viper_entity(e, code, j->team, &p, &v, &rcs, &kind)) return 0;
    c->pos = p; c->vel = v;
    Vec3 rel = v3sub(p, j->rb.pos);
    float r = v3len(rel) + 1.0f;
    uint64_t bit = 1ull << code;
    int own = (e->trk_own[i] & bit) != 0, team = (e->trk_team[j->team & 1] & bit) != 0, rw = e->rwr[i][code];
    c->rwr = rw;
    switch (kind) {
    case EK_ALLY_JET: case EK_TRAFFIC:
        c->type = ETYPE_FRIEND_AIR; c->prio = 12.0f - r / 5000.0f; return 1;
    case EK_ENEMY_JET:
        c->type = ETYPE_HOSTILE_AIR;
        if (own) { c->source = SRC_RADAR; c->quality = 1.0f; }
        else if (team) { c->source = SRC_DATALINK; c->quality = 0.7f; }
        else if (rw > 0) { c->source = SRC_RWR; c->quality = 0.35f; c->range_valid = 0; c->vel = v3(0, 0, 0);
                           c->pos = v3add(j->rb.pos, v3scale(rel, 30000.0f / r)); }      /* bearing only: range is a placeholder */
        else return 0;
        if (rw > 0) c->emitter = rw >= 2 ? 2 : 1;
        c->prio = 55.0f - r / 5000.0f + (rw >= 2 ? 20.0f : 0.0f);
        return 1;
    case EK_SAM: {
        if (j->team != 0) return 0;
        int s = code - ENT_SAM0;
        const SamState* sm = &e->sams[s];
        c->type = ETYPE_SAM; c->briefed = 1; c->assigned = a->intent.mode == MODE_SEAD;
        if (sm->state != SAM_RADAR_OFF) {                              /* ESM hears an emitting radar */
            c->source = SRC_RWR; c->quality = 1.0f;
            c->emitter = (sm->target == i) ? (sm->state == SAM_LAUNCH ? 3 : (sm->state == SAM_TRACK ? 2 : 1)) : 1;
        } else { c->source = SRC_MEMORY; c->quality = 0.6f; }
        c->prio = (sm->state != SAM_RADAR_OFF ? 62.0f : 42.0f) - r / 5000.0f + (c->emitter >= 2 ? 20.0f : 0.0f);
        return 1;
    }
    case EK_HOSTILE_GND:
        if (j->team != 0) return 0;
        c->type = ETYPE_GROUND; c->briefed = 1; c->assigned = a->intent.mode == MODE_CAS;
        c->source = own ? SRC_RADAR : SRC_MEMORY; c->quality = own ? 1.0f : 0.7f;
        c->prio = 36.0f - r / 5000.0f;
        return 1;
    case EK_MISSILE: {
        const MissileState* ms = &e->missiles[code - ENT_MISSILE0];
        if (ms->type == MSL_BOMB) return 0;
        if (ms->team == j->team) {
            if (ms->owner != i) return 0;
            c->type = ETYPE_MISSILE_OWN; c->prio = 20.0f; return 1;
        }
        if (ms->target != i) return 0;
        c->type = ETYPE_MISSILE_IN;
        if (own) { c->source = SRC_RADAR; c->quality = 0.9f; }
        else if (r < 25000.0f || rw == 3) { c->source = SRC_MWS; c->quality = 0.6f; }   /* range / TTI here are estimates */
        else return 0;
        c->emitter = rw == 3 ? 3 : 0;
        c->prio = 120.0f - r / 2000.0f;
        return 1;
    }
    default: return 0;                                                   /* friendly ground units are not tracks */
    }
}

static void write_track(ViperEnv* e, int i, FccTrack* t, const FccCand* c, int fresh) {
    FccState* f = &e->fcc[i];
    const JetState* j = &e->jets[i];
    Vec3 pos = c->pos, vel = c->vel;
    float r = v3len(v3sub(pos, j->rb.pos));
    float err = 0.0f;
    if (!c->briefed) {
        if (e->noise.pos_per_km > 0.0f) {
            float s = e->noise.pos_per_km * r * 0.001f * (2.0f - c->quality);
            pos = v3add(pos, v3(s * noise_n(&f->noise_rng), s * noise_n(&f->noise_rng), 0.5f * s * noise_n(&f->noise_rng)));
            err = s;
        }
        if (e->noise.vel_noise > 0.0f) {
            float s = e->noise.vel_noise * (2.0f - c->quality);
            vel = v3add(vel, v3(s * noise_n(&f->noise_rng), s * noise_n(&f->noise_rng), 0.5f * s * noise_n(&f->noise_rng)));
        }
    }
    if (fresh) { t->hist_pos[0] = t->hist_pos[1] = pos; t->hist_vel[0] = t->hist_vel[1] = vel; }
    Vec3 mp = pos, mv = vel;
    int lat = e->noise.latency > 2 ? 2 : e->noise.latency;
    if (lat > 0 && !c->briefed) { mp = t->hist_pos[lat - 1]; mv = t->hist_vel[lat - 1]; }
    t->hist_pos[1] = t->hist_pos[0]; t->hist_vel[1] = t->hist_vel[0]; t->hist_pos[0] = pos; t->hist_vel[0] = vel;
    t->code = (int16_t)c->code; t->type = (uint8_t)c->type; t->source = (uint8_t)c->source;
    t->range_valid = (uint8_t)c->range_valid; t->emitter = (uint8_t)c->emitter; t->briefed = (uint8_t)c->briefed;
    t->assigned = (uint8_t)c->assigned; t->rwr = (uint8_t)c->rwr; t->quality = c->quality; t->age = 0.0f; t->pos_err = err;
    t->pos = mp; t->vel = mv; t->prio = c->prio;
}

static void update_tracks(ViperEnv* e, int i, float dt) {
    FccState* f = &e->fcc[i];
    const JetState* j = &e->jets[i];
    uint8_t seen[VIPER_N_CODES];
    memset(seen, 0, sizeof(seen));
    f->evicted = 0;
    /* 1. refresh or age the tracks already in the table (stable slots) */
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        FccTrack* t = &f->trk[s];
        if (t->code < 0) continue;
        int code = t->code;
        FccCand c;
        int vis = observe(e, i, code, &c);
        if (vis && code < 64 && c.source == SRC_RADAR && e->noise.gimbal_drop > 0.0f) {
            Vec3 b = qrot_inv(j->rb.q, v3sub(c.pos, j->rb.pos));
            float off = atan2f(sqrtf(b.y * b.y + b.z * b.z), b.x);
            if (off > 50.0f * CD2R && noise_u(&f->noise_rng) < e->noise.gimbal_drop) vis = 0;
        }
        /* a reused missile slot is a different object */
        if (vis && code >= ENT_MISSILE0 && code < 64 && t->type != c.type) vis = 0;
        if (vis) { write_track(e, i, t, &c, 0); seen[code] = 1; continue; }
        Vec3 p, v; float rcs; int kind;
        int alive = code >= 64 ? 0 : viper_entity(e, code, j->team, &p, &v, &rcs, &kind);
        if (!alive || code >= ENT_MISSILE0 || t->age + dt > FCC_TMAX_AGE) { t->code = -1; continue; }
        t->age += dt;                                                    /* memory: coast the last estimate */
        t->source = SRC_MEMORY; t->quality *= expf(-dt / 6.0f); t->rwr = 0; t->emitter = 0;
        t->pos = v3add(t->pos, v3scale(t->vel, dt));
        t->pos_err += 40.0f * dt;
        t->prio = 30.0f - 3.0f * t->age;
        seen[code] = 1;
    }
    /* 2. new candidates take free slots, or evict the lowest-priority track */
    for (int code = 0; code < VIPER_N_CODES; code++) {
        if (code == i || seen[code]) continue;
        FccCand c;
        if (!observe(e, i, code, &c)) continue;
        int free_ = -1, low = -1; float lp = 1e9f;
        for (int s = 0; s < VIPER_N_SLOTS; s++) {
            const FccTrack* t = &f->trk[s];
            if (t->code < 0) { free_ = s; break; }
            float pr = t->prio + ((t->code == f->req_code || t->code == j->target) ? 60.0f : 0.0f);
            if (pr < lp) { lp = pr; low = s; }
        }
        if (free_ < 0) {
            if (low < 0 || c.prio <= lp + 5.0f) continue;
            free_ = low; f->evicted = 1;
        }
        memset(&f->trk[free_], 0, sizeof(FccTrack));
        write_track(e, i, &f->trk[free_], &c, 1);
    }
}

/* ---------------------------------------------------------------- cues */
static void entity_cues(ViperEnv* e, int i, FccTrack* t) {
    FccState* f = &e->fcc[i];
    const JetState* j = &e->jets[i];
    Vec3 rel = v3sub(t->pos, j->rb.pos);
    float r = v3len(rel) + 1.0f;
    Vec3 u = v3scale(rel, 1.0f / r);
    float closure = -v3dot(u, v3sub(t->vel, j->rb.vel));
    float brg = atan2f(rel.y, rel.x);
    Vec3 aim = t->pos; aim.z -= (t->type == ETYPE_SAM || t->type == ETYPE_GROUND) ? 12.0f : 0.0f;
    t->terrain_masked = (uint8_t)(t->type != ETYPE_RUNWAY && t->type != ETYPE_WAYPOINT && !viper_los_clear(&e->world, j->rb.pos, aim));
    t->pk_aam = t->pk_ir = t->pk_harm = 0.0f; t->rn[0] = t->rn[1] = t->rn[2] = t->rn[3] = 2.0f;
    t->ccip_along = t->ccip_cross = 0.0f; t->in_window = 0; t->frin_n = 0.0f; t->frin_tti = 0.0f;
    t->sam_ratio = 2.0f; t->sam_inside = 0; t->sam_time = 1.0f; t->tti = 60.0f; t->tti_conf = 0.0f;
    t->notch_l_clear = t->notch_r_clear = 0; t->notch_l = t->notch_r = v3(0, 0, 0);
    t->crank_l = chead(brg - 50.0f * CD2R, 0.0f); t->crank_r = chead(brg + 50.0f * CD2R, 0.0f);
    if (t->type == ETYPE_HOSTILE_AIR && t->range_valid) {
        t->pk_aam = track_pk(e, i, t, 0, DLZ_DEF_NOTCH_CM);
        t->pk_ir = track_pk(e, i, t, 1, DLZ_DEF_NOTCH_CM);
        float spd = v3len(t->vel);
        float asp = spd > 20.0f ? acosf(vclampf(-v3dot(rel, t->vel) / (r * spd), -1.0f, 1.0f)) / CD2R : 90.0f;
        for (int c = 0; c < DLZ_NCLS; c++) {
            float r50 = viper_dlz_r50(0, j->mach, -j->rb.pos.z, asp, -t->pos.z + j->rb.pos.z, c);
            t->rn[c] = r50 > 100.0f ? vclampf(r / r50, 0.0f, 2.0f) : 2.0f;
        }
    }
    if (t->type == ETYPE_SAM) {
        int s = t->code - ENT_SAM0;
        const float lethal = viper_sam_launch_range(e);
        t->sam_ratio = vclampf(r / lethal, 0.0f, 2.0f);
        t->sam_inside = (uint8_t)(r < lethal);
        float gap = r - lethal;
        float tt = (closure * gap > 0.0f) ? fabsf(gap) / fmaxf(fabsf(closure), 10.0f) : 120.0f;
        t->sam_time = vclampf(tt / 120.0f, 0.0f, 1.0f);
        if (s >= 0 && s < VIPER_MAX_SAMS && r < FCC_HARM_RANGE && viper_harm_eligible(e, i, s)) t->pk_harm = t->terrain_masked ? 0.55f : 0.9f;
    }
    if ((t->type == ETYPE_GROUND || t->type == ETYPE_WAYPOINT) && f->ccip_valid) {
        float al, cr; ccip_miss(f, j, t->pos, &al, &cr);
        t->ccip_along = al; t->ccip_cross = cr;
        float off = f->fire_state == FS_ARMED && f->req_code == t->code ? ((float)f->ripple_k - 0.5f * (float)(f->ripple_n - 1)) * FCC_RIPPLE_M
                                                                        : -0.5f * (float)(j->n_bomb > 0 ? j->n_bomb - 1 : 0) * FCC_RIPPLE_M;
        t->in_window = (uint8_t)(fabsf(al - off) < 60.0f && fabsf(cr) < 60.0f);
    }
    if (t->code < 64) {
        float best = 1e9f; int n = 0;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
            const MissileState* ms = &e->missiles[m];
            if (!ms->active || ms->team != j->team || ms->target != t->code || ms->type == MSL_BOMB) continue;
            Vec3 mr = v3sub(t->pos, ms->pos);
            float d = v3len(mr) + 1.0f;
            float cl = v3dot(v3scale(mr, 1.0f / d), v3sub(ms->vel, t->vel));
            float tt = d / fmaxf(cl, 50.0f);
            n++; if (tt < best) best = tt;
        }
        t->frin_n = vclampf((float)n / 3.0f, 0.0f, 1.0f);
        t->frin_tti = n ? 1.0f / fmaxf(best, 1.0f) : 0.0f;
    }
    if (t->type == ETYPE_MISSILE_IN) {
        float tt = closure > 20.0f ? r / closure : 60.0f;
        if (e->noise.pos_per_km > 0.0f && t->source == SRC_MWS) tt *= 1.0f + 0.2f * noise_n(&f->noise_rng);
        t->tti = vclampf(tt, 0.2f, 60.0f);
        t->tti_conf = t->quality;
    }
    if (t->type == ETYPE_MISSILE_IN || t->type == ETYPE_SAM || t->type == ETYPE_HOSTILE_AIR) {
        if (t->type == ETYPE_MISSILE_IN || (t->type == ETYPE_SAM && r < 80000.0f) || (t->type == ETYPE_HOSTILE_AIR && r < 80000.0f)) {
            t->notch_l = notch_dir(e, j, brg, -1.0f, &t->notch_l_clear);
            t->notch_r = notch_dir(e, j, brg, 1.0f, &t->notch_r_clear);
        }
    }
}

static void ownship_cues(ViperEnv* e, int i, float dt) {
    FccState* f = &e->fcc[i];
    const JetState* j = &e->jets[i];
    const AgentState* a = &e->agent[i];
    float es = -j->rb.pos.z + j->V * j->V / (2.0f * VIPER_G0);
    f->ps = f->es_valid ? (es - f->es_prev) / fmaxf(dt, 1e-3f) : 0.0f;
    f->es_prev = es; f->es_valid = 1;
    /* 5 azimuths x 4 ranges terrain clearance fan, relative to ownship altitude */
    float trk = ctrack(j), alt = -j->rb.pos.z;
    static const float AZ[5] = { -60.0f, -30.0f, 0.0f, 30.0f, 60.0f };
    static const float RG[4] = { 1500.0f, 4000.0f, 8000.0f, 15000.0f };
    for (int a_ = 0; a_ < 5; a_++) {
        float h = trk + AZ[a_] * CD2R, c = cosf(h), s = sinf(h), prev = 0.0f, worst = 1e9f;
        for (int r = 0; r < 4; r++) {
            float c1 = alt - viper_ground_height(&e->world, j->rb.pos.x + c * RG[r], j->rb.pos.y + s * RG[r]);
            float cm = alt - viper_ground_height(&e->world, j->rb.pos.x + c * 0.5f * (prev + RG[r]), j->rb.pos.y + s * 0.5f * (prev + RG[r]));
            worst = fminf(c1, cm);
            f->fan[a_ * 4 + r] = worst;
            prev = RG[r];
        }
    }
    f->ttt = 30.0f;
    if (!j->wow) {
        for (int k = 1; k <= 30; k++) {
            Vec3 p = v3add(j->rb.pos, v3scale(j->rb.vel, (float)k));
            if (-p.z <= viper_ground_height(&e->world, p.x, p.y)) { f->ttt = (float)k; break; }
        }
    }
    f->ccip_valid = 0;
    if (j->n_bomb > 0 && !j->wow) {                               /* solved to the briefed strike point's elevation */
        float tz = -viper_ground_height(&e->world, a->intent.wp.x, a->intent.wp.y);
        f->ccip_valid = (uint8_t)viper_fcc_ccrp(e, j, tz, &f->ccip_x, &f->ccip_y);
    }
    float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
    int want = a->intent.mode == MODE_LAND || a->intent.mode == MODE_RTB;
    f->ils_valid = (uint8_t)(j->team == 0 && want && al > -25000.0f && al < 2700.0f && fabsf(cr) < 6000.0f && hh < 2500.0f &&
                             cosf(j->yaw - e->runway.heading) > 0.0f);
    float gsdev = atan2f(hh, fmaxf(300.0f - al, 50.0f)) / CD2R - 3.0f;
    f->ils_loc = tanhf(cr / 50.0f); f->ils_gs = tanhf(gsdev / 3.0f);
    f->ils_vref_err = (j->V - viper_vref(j, &e->world)) / 50.0f;
    f->ils_crab = cwrap(j->yaw - trk);
    f->ils_along = al; f->ils_height = hh;
}

static void fire_support_info(ViperEnv* e, int i) {
    FccState* f = &e->fcc[i];
    const JetState* j = &e->jets[i];
    f->own_msl_n = 0; f->own_tti = 0.0f;
    float best = 1e9f;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (!ms->active || ms->owner != i || ms->type == MSL_BOMB || ms->team != j->team) continue;
        f->own_msl_n++;
        Vec3 p, v; float rc; int kd;
        if (ms->target >= 0 && viper_entity(e, ms->target, j->team, &p, &v, &rc, &kd)) {
            Vec3 rel = v3sub(p, ms->pos); float d = v3len(rel) + 1.0f;
            float cl = v3dot(v3scale(rel, 1.0f / d), v3sub(ms->vel, v));
            float tt = d / fmaxf(cl, 50.0f);
            if (tt < best) best = tt;
        }
    }
    if (best < 1e8f) f->own_tti = best;
}

static void track_masks(ViperEnv* e, int i, FccTrack* t) {
    const FccState* f = &e->fcc[i];
    const JetState* j = &e->jets[i];
    uint8_t wm = 1u;
    for (int w = 1; w < VIPER_N_WPN; w++) if (viper_fcc_wpn_ok(e, i, t->code, w)) wm |= (uint8_t)(1u << w);
    t->wpn_mask = wm;
    uint16_t rm = (uint16_t)((1u << REF_OWN_VEL) | (1u << REF_WAYPOINT));
    if (e->agent[i].intent.mode == MODE_LAND) rm = (uint16_t)(1u << REF_OWN_VEL);
    if (f->ils_valid) rm |= 1u << REF_ILS;
    int threat = t->type == ETYPE_HOSTILE_AIR || t->type == ETYPE_SAM || t->type == ETYPE_MISSILE_IN;
    rm |= (uint16_t)((1u << REF_TARGET_LOS) | (1u << REF_PUMP));
    if (t->range_valid && (t->type == ETYPE_HOSTILE_AIR || t->type == ETYPE_FRIEND_AIR || t->type == ETYPE_MISSILE_IN)) rm |= 1u << REF_LEAD;
    if (j->n_bomb > 0 && f->ccip_valid && (t->type == ETYPE_GROUND || (t->type == ETYPE_WAYPOINT && t->assigned))) rm |= 1u << REF_CCIP;
    if (threat && v3len(t->notch_l) > 0.5f) rm |= (uint16_t)((1u << REF_NOTCH_L) | (1u << REF_NOTCH_R));
    if (e->crank_refs && f->own_msl_n > 0) rm |= (uint16_t)((1u << REF_CRANK_L) | (1u << REF_CRANK_R));
    t->ref_mask = rm;
}

void viper_fcc_update(ViperEnv* e, int i, float dt) {
    const JetState* j = &e->jets[i];
    if (!j->alive) return;
    ownship_cues(e, i, dt);
    fire_support_info(e, i);
    update_tracks(e, i, dt);
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        FccTrack* t = &e->fcc[i].trk[s];
        if (t->code < 0) continue;
        entity_cues(e, i, t);
        track_masks(e, i, t);
    }
}

/* ---------------------------------------------------------------- masks */
void viper_fcc_masks(const ViperEnv* e, int i, int legacy, unsigned char* m) {
    const JetState* j = &e->jets[i];
    const FccState* f = &e->fcc[i];
    memset(m, 0, VIPER_MASK_DIM);
    for (int s = 0; s < VIPER_N_TGT; s++) {
        int slot_code = -1;
        const FccTrack* t = 0;
        if (s < VIPER_N_SLOTS) {
            if (legacy) slot_code = e->agent[i].ent[s];                      /* legacy observation: its own slot order */
            else slot_code = f->trk[s].code;
            if (slot_code >= 0) { int k = viper_fcc_slot_of(e, i, slot_code); if (k >= 0) t = &f->trk[k]; }
        }
        unsigned char* wm = m + VM_WPN + s * VIPER_N_WPN;
        unsigned char* rm = m + VM_REF + s * VIPER_N_REF;
        wm[VWPN_NONE] = 1;
        rm[REF_OWN_VEL] = 1;
        if (s == VIPER_NONE_SLOT) {
            m[VM_TGT + s] = 1;
            rm[REF_WAYPOINT] = e->agent[i].intent.mode != MODE_LAND;
            rm[REF_ILS] = f->ils_valid;
            rm[REF_CRANK_L] = rm[REF_CRANK_R] = 0;
            continue;
        }
        if (!t) continue;                                                    /* empty slot: illegal target */
        int selectable = t->type != ETYPE_FRIEND_AIR && t->type != ETYPE_MISSILE_OWN && (t->age <= FCC_TMAX_AGE || t->briefed);
        m[VM_TGT + s] = (unsigned char)selectable;
        for (int w = 1; w < VIPER_N_WPN; w++) wm[w] = (unsigned char)(selectable && ((t->wpn_mask >> w) & 1));
        for (int r = 1; r < VIPER_N_REF; r++) rm[r] = (unsigned char)(selectable && ((t->ref_mask >> r) & 1));
    }
    m[VM_SPEED + SPD_VREF] = (unsigned char)(f->ils_valid || j->wow);
    for (int k = 1; k < VIPER_N_SPEED; k++) m[VM_SPEED + k] = 1;
    m[VM_CM + VCM_NONE] = 1;
    for (int k = 1; k < VIPER_N_CM; k++) m[VM_CM + k] = (unsigned char)(j->cm_charges > 0);
}

/* ---------------------------------------------------------------- references */
/* navigation-type references are flown as level turns: while more than VIPER_NAV_LEAD_LIMIT_DEG off, lead the aircraft around horizontally
 * (an exact reversal handed to the turn law would be pulled through the lift plane, i.e. a half loop) */
#define FCC_LEVEL_ROLL 1.0e-4f   /* rad: well above round-off, far below any real bank */
static float level_turn(const JetState* j, float want) {
    float trk = ctrack(j), d = cwrap(want - trk);
    float lim = (float)VIPER_NAV_LEAD_LIMIT_DEG * CD2R;
    if (fabsf(d) <= lim) return want;
    /* nearly straight back: keep turning the way the jet is banked.  Wings level counts as banked right: the threshold sits
     * just below zero so that round-off in the roll angle cannot pick the side (it differed between Linux and Windows) */
    float side = fabsf(d) > 170.0f * CD2R ? (j->roll > -FCC_LEVEL_ROLL ? 1.0f : -1.0f) : (d >= 0.0f ? 1.0f : -1.0f);
    return trk + side * lim;
}

void viper_fcc_ref(const ViperEnv* e, int i, int ref, int slot, FpecRef* out) {
    const JetState* j = &e->jets[i];
    const FccState* f = &e->fcc[i];
    const CommanderIntent* in = &e->agent[i].intent;
    memset(out, 0, sizeof(*out));
    const FccTrack* t = 0;
    if (slot >= 0 && slot < VIPER_N_SLOTS && f->trk[slot].code >= 0) t = &f->trk[slot];
    if (ref == REF_WAYPOINT) {
        if (in->mode == MODE_LAND) return;
        Vec3 w = in->wp;
        float brg = atan2f(w.y - j->rb.pos.y, w.x - j->rb.pos.x);
        float gam = vclampf((in->des_alt - (-j->rb.pos.z)) * 0.00012f, -0.25f, 0.22f);
        float dx = w.x - j->rb.pos.x, dy = w.y - j->rb.pos.y, d2 = dx * dx + dy * dy;
        out->r = chead(level_turn(j, brg), gam);
        if (d2 > 1.0f && fabsf(cwrap(brg - ctrack(j))) < (float)VIPER_NAV_LEAD_LIMIT_DEG * CD2R) {
            float bd = (dx * -j->rb.vel.y - dy * -j->rb.vel.x) / d2;           /* bearing rate */
            out->rdot = v3scale(v3(-sinf(brg), cosf(brg), 0.0f), vclampf(bd, -0.2f, 0.2f));
        }
        out->valid = 1; return;
    }
    if (ref == REF_ILS) {                                                    /* glideslope / localizer path with crab */
        if (!f->ils_valid) return;
        float al = f->ils_along, hh = f->ils_height, cr, a2, h2;
        viper_runway_frame(&e->runway, j->rb.pos, &a2, &cr, &h2);
        float gs_tan = tanf(3.0f * CD2R);
        float h_ref = (300.0f - al) * gs_tan;
        float vh_cmd = -gs_tan * j->gs + 0.08f * (h_ref - hh);
        if (hh < 18.0f) {
            float sink_min = 0.35f;
            if (e->dr_eff > 0.0f) sink_min += 0.005f * fmaxf(al - 350.0f, 0.0f);
            vh_cmd = fmaxf(vh_cmd, -fmaxf(sink_min, 0.17f * hh));
        }
        vh_cmd = vclampf(vh_cmd, -8.0f, j->gear_pos > 0.5f ? 6.0f : 25.0f);
        float vlat = -sinf(e->runway.heading) * j->rb.vel.x + cosf(e->runway.heading) * j->rb.vel.y;
        float drift = atan2f(vlat, fmaxf(j->gs, 1.0f));
        float hdg;
        if (j->gear_pos > 0.5f) hdg = e->runway.heading + vclampf(-0.002f * cr - 0.8f * drift, -0.15f, 0.15f);
        else hdg = e->runway.heading + vclampf(-0.0008f * cr, -0.6f, 0.6f);
        out->r = chead(hdg, atan2f(vh_cmd, fmaxf(j->gs, 1.0f)));
        out->valid = 1; return;
    }
    if (!t) return;
    Vec3 rel = v3sub(t->pos, j->rb.pos);
    float r = v3len(rel);
    if (!(r > 1.0f)) return;
    Vec3 u = v3scale(rel, 1.0f / r);
    Vec3 vr = v3sub(t->vel, j->rb.vel);
    if (!t->range_valid) vr = v3(0.0f, 0.0f, 0.0f);
    float brg = atan2f(rel.y, rel.x);
    switch (ref) {
    case REF_TARGET_LOS:
        out->r = u; out->rdot = v3scale(v3sub(vr, v3scale(u, v3dot(vr, u))), 1.0f / r); out->valid = 1; break;
    case REF_LEAD: {
        if (!t->range_valid) return;
        float tgo = r / (j->V + 250.0f);
        Vec3 aim = v3add(rel, v3scale(t->vel, tgo * 0.8f));
        float ra = v3len(aim) + 1.0f; Vec3 ua = v3scale(aim, 1.0f / ra);
        out->r = ua; out->rdot = v3scale(v3sub(vr, v3scale(ua, v3dot(vr, ua))), 1.0f / ra); out->valid = 1;
    } break;
    case REF_CCIP: {
        if (j->n_bomb <= 0) return;
        float hr = sqrtf(rel.x * rel.x + rel.y * rel.y) + 1.0f;
        float h = brg;
        if (f->ccip_valid) {                                                /* remove the lateral miss of the impact point */
            float al, cr; ccip_miss(f, j, t->pos, &al, &cr);
            if (hr > 600.0f) h = brg - vclampf(cr / hr, -0.15f, 0.15f);
        }
        out->r = chead(level_turn(j, h), 0.0f); out->valid = 1;
    } break;
    case REF_NOTCH_L: if (v3len(t->notch_l) > 0.5f) { out->r = t->notch_l; out->valid = 1; } break;
    case REF_NOTCH_R: if (v3len(t->notch_r) > 0.5f) { out->r = t->notch_r; out->valid = 1; } break;
    case REF_PUMP: {
        float el = asinf(vclampf(rel.z / r, -1.0f, 1.0f));                  /* climb angle of -LOS */
        out->r = chead(level_turn(j, brg + CPI), vclampf(el, -10.0f * CD2R, 5.0f * CD2R)); out->valid = 1;
    } break;
    case REF_CRANK_L: if (f->own_msl_n > 0) { out->r = t->crank_l; out->valid = 1; } break;
    case REF_CRANK_R: if (f->own_msl_n > 0) { out->r = t->crank_r; out->valid = 1; } break;
    default: break;
    }
}

/* ---------------------------------------------------------------- fire control */
void viper_fcc_request(ViperEnv* e, int i, int code, int wpn) {
    FccState* f = &e->fcc[i];
    if (wpn == VWPN_NONE || code < 0) {                                     /* cancel anything not yet launched */
        if (f->fire_state == FS_DWELL || f->fire_state == FS_ARMED) { f->fire_state = FS_IDLE; f->release_in = -1.0f; f->req_code = -1; f->req_wpn = 0; }
        return;
    }
    if ((f->fire_state == FS_DWELL || f->fire_state == FS_ARMED) && f->req_wpn == wpn && f->req_code == code) return;   /* latched */
    if (!viper_fcc_wpn_ok(e, i, code, wpn)) {
        if (f->fire_state == FS_DWELL || f->fire_state == FS_ARMED) { f->fire_state = FS_IDLE; f->release_in = -1.0f; }
        return;
    }
    f->req_wpn = (uint8_t)wpn; f->req_code = (int16_t)code; f->dwell_t = 0.0f; f->arm_t = 0.0f; f->release_in = -1.0f;
    f->fire_state = wpn == VWPN_GUN ? FS_ARMED : FS_DWELL;
}

static void note_launch(ViperEnv* e, int i, int code, int wpn, float pk) {
    FccState* f = &e->fcc[i];
    f->n_launch++;
    if (pk < FCC_WASTE_PK) f->n_waste++;
    if (i == 0) {
        e->m_shots++;
        if (pk < FCC_WASTE_PK) e->m_waste++;
        if (e->m_first_shot_s < 0.0f) e->m_first_shot_s = e->time_s;
        if (wpn == VWPN_AAM || wpn == VWPN_IR) e->m_aam_shots++;
        if (wpn == VWPN_HARM) {
            e->m_harm_shots++;
            int n = 0;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++)
                if (e->missiles[m].active && e->missiles[m].type == MSL_HARM && e->missiles[m].target == code) n++;
            if (n > 1) e->m_dup_harm++;
        }
    }
}

static void release_bomb(ViperEnv* e, int i) {
    FccState* f = &e->fcc[i];
    int s = viper_fcc_slot_of(e, i, f->req_code);
    if (viper_weapon_fire(e, i, VWPN_BOMB)) {
        if (s >= 0 && i == 0) {
            float al = 0.0f, cr = 0.0f;
            float x, y;
            if (viper_fcc_ccrp(e, &e->jets[i], f->trk[s].pos.z, &x, &y)) {
                const FccTrack* t = &f->trk[s];
                float dx = x - t->pos.x, dy = y - t->pos.y;
                float off = ((float)f->ripple_k - 0.5f * (float)(f->ripple_n - 1)) * FCC_RIPPLE_M;
                float h = ctrack(&e->jets[i]);
                al = dx * cosf(h) + dy * sinf(h) - off; cr = -dx * sinf(h) + dy * cosf(h);
                e->m_ccip_err_sum += sqrtf(al * al + cr * cr); e->m_ccip_n++;
            }
        }
        if (i == 0) { e->m_bombs++; if (e->m_first_shot_s < 0.0f) e->m_first_shot_s = e->time_s; }
        f->ripple_k++;
    }
    if (f->ripple_k >= f->ripple_n || e->jets[i].n_bomb <= 0) { f->fire_state = FS_DONE; f->release_in = -1.0f; }
}

void viper_fcc_fire_step(ViperEnv* e, int i, float dt) {
    FccState* f = &e->fcc[i];
    JetState* j = &e->jets[i];
    if (!j->alive) return;
    f->support_required = 0; f->time_to_active = 0.0f;
    if (f->fire_state == FS_LAUNCH) f->fire_state = f->req_wpn == VWPN_AAM ? FS_SUPPORT : FS_DONE;
    if (f->fire_state == FS_SUPPORT) {
        int found = 0;
        Vec3 p, v; float rc; int kd;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
            const MissileState* ms = &e->missiles[m];
            if (!ms->active || ms->owner != i || ms->type != MSL_AMRAAM || ms->target != f->req_code) continue;
            if (!viper_entity(e, ms->target, j->team, &p, &v, &rc, &kd)) break;
            Vec3 rel = v3sub(p, ms->pos); float d = v3len(rel) + 1.0f;
            float cl = v3dot(v3scale(rel, 1.0f / d), v3sub(ms->vel, v));
            found = 1;
            if (d > FCC_AAM_ACTIVE_M) { f->support_required = 1; f->time_to_active = (d - FCC_AAM_ACTIVE_M) / fmaxf(cl, 50.0f); }
            break;
        }
        if (!found) f->fire_state = FS_DONE;
        return;
    }
    if (f->fire_state != FS_DWELL && f->fire_state != FS_ARMED) return;
    if (!viper_fcc_wpn_ok(e, i, f->req_code, f->req_wpn)) {                 /* abort: lock loss, envelope or mask violation */
        f->fire_state = FS_IDLE; f->release_in = -1.0f; return;
    }
    if (f->fire_state == FS_DWELL) {
        f->dwell_t += dt;
        if (f->dwell_t < FCC_DWELL_S - 1e-3f) return;
        if (f->req_wpn == VWPN_BOMB) { f->fire_state = FS_ARMED; f->arm_t = 0.0f; f->ripple_n = (uint8_t)j->n_bomb; f->ripple_k = 0; f->along_valid = 0; }
        else {
            if (j->wpn_cd > 0.0f) return;
            int s = viper_fcc_slot_of(e, i, f->req_code);
            float pk = 0.0f;
            if (s >= 0) {
                const FccTrack* t = &f->trk[s];
                pk = f->req_wpn == VWPN_AAM ? t->pk_aam : (f->req_wpn == VWPN_IR ? t->pk_ir : t->pk_harm);
            }
            j->target = (int8_t)f->req_code;
            if (viper_weapon_fire(e, i, f->req_wpn)) { f->fire_state = FS_LAUNCH; note_launch(e, i, f->req_code, f->req_wpn, pk); }
            else f->fire_state = FS_IDLE;
            return;
        }
    }
    if (f->req_wpn == VWPN_GUN) { j->target = (int8_t)f->req_code; viper_weapon_fire(e, i, VWPN_GUN); return; }
    if (f->req_wpn == VWPN_BOMB) {                                          /* CCRP: schedule the release inside this tick */
        f->arm_t += dt;
        if (f->arm_t > FCC_ARM_TIMEOUT) { f->fire_state = FS_IDLE; return; }
        int s = viper_fcc_slot_of(e, i, f->req_code);
        if (s < 0 || f->release_in >= 0.0f) return;
        float x, y;
        if (!viper_fcc_ccrp(e, j, f->trk[s].pos.z, &x, &y)) return;
        f->ccip_x = x; f->ccip_y = y; f->ccip_valid = 1;
        float al, cr; ccip_miss(f, j, f->trk[s].pos, &al, &cr);
        float h = ctrack(j);
        float ahead = (f->trk[s].pos.x - j->rb.pos.x) * cosf(h) + (f->trk[s].pos.y - j->rb.pos.y) * sinf(h);
        float off = ((float)f->ripple_k - 0.5f * (float)(f->ripple_n - 1)) * FCC_RIPPLE_M;
        /* how fast the impact point is closing on the target: ground speed, corrected by the measured motion while manoeuvring */
        float rate = fmaxf(j->gs, 40.0f);
        int crossed = f->along_valid && f->along_prev < off && al >= off && al - off < 40.0f;
        if (f->along_valid) rate = vclampf((al - f->along_prev) / dt, 0.5f * rate, 3.0f * rate);
        f->along_prev = al; f->along_valid = 1;
        if (ahead <= 0.0f) { if (f->ripple_k > 0) f->fire_state = FS_DONE; return; }
        if (fabsf(cr) >= (f->ripple_k > 0 ? 60.0f : FCC_CROSS_TOL)) return;
        if (al < off && (off - al) / rate < dt) f->release_in = (off - al) / rate;
        else if (crossed || (al >= off && al < off + (f->ripple_k > 0 ? 150.0f : 25.0f))) f->release_in = 0.0f;
        else if (al >= off + 150.0f && f->ripple_k > 0) f->fire_state = FS_DONE;
    }
}

void viper_fcc_substep(ViperEnv* e, int i, float dt) {
    FccState* f = &e->fcc[i];
    if (f->release_in < 0.0f || f->fire_state != FS_ARMED || !e->jets[i].alive) return;
    f->release_in -= dt;
    if (f->release_in > 0.0f) return;
    release_bomb(e, i);
    f->release_in = -1.0f;
    f->arm_t = 0.0f;
    if (f->fire_state != FS_ARMED) return;
    /* next bomb of the ripple: re-solve from the present state (the flight path may have moved since the last tick) */
    int s = viper_fcc_slot_of(e, i, f->req_code);
    float x, y;
    if (s < 0 || !viper_fcc_ccrp(e, &e->jets[i], f->trk[s].pos.z, &x, &y)) return;
    f->ccip_x = x; f->ccip_y = y; f->ccip_valid = 1;
    float al, cr; ccip_miss(f, &e->jets[i], f->trk[s].pos, &al, &cr);
    float off = ((float)f->ripple_k - 0.5f * (float)(f->ripple_n - 1)) * FCC_RIPPLE_M;
    float rate = fmaxf(e->jets[i].gs, 40.0f);
    float t = vclampf((off - al) / rate, 0.0f, 0.5f);
    if (t < VIPER_AI_DT) f->release_in = t;
}

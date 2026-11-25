/* viper_weapons.c - PN/APN missiles (AIM-120, AIM-9X, HARM, SAM), bombs, 20 mm gun,
 * SAM batteries and AAA. Fixed-capacity arrays, no allocation. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"

typedef struct { float burn, boost_t, a_boost, a_sus, maxg, N, fov, fuse, pk, life; } MslParams;
static const MslParams MP[6] = {
    {0},
    /* AMRAAM */ { 8.0f, 2.0f, 95.0f, 55.0f, 35.0f, 4.0f, 0.70f, 15.0f, 0.85f, 70.0f },
    /* AIM-9X */ { 4.0f, 1.0f, 160.0f, 110.0f, 60.0f, 4.0f, 0.90f, 10.0f, 0.80f, 25.0f },
    /* HARM   */ { 20.0f, 2.0f, 60.0f, 32.0f, 20.0f, 4.0f, 0.80f, 40.0f, 0.90f, 120.0f },
    /* SAM    */ { 12.0f, 3.0f, 90.0f, 60.0f, 35.0f, 4.0f, 0.80f, 45.0f, 0.80f, 45.0f },
    /* bomb   */ { 0 },
};

#define BOMB_RADIUS 35.0f

void viper_jet_damage(ViperEnv* e, int i, float dmg, int shooter) {
    JetState* j = &e->jets[i];
    if (!j->alive) return;
    j->health -= dmg;
    if (j->health <= 0.0f) {
        j->alive = 0; j->crashed = 1; j->crash_reason = CRASH_SHOT;
        if (shooter >= 0 && shooter < e->n_jets) {
            if (e->jets[shooter].team != j->team) e->ev[shooter] += 0.5f;
            else e->ev[shooter] -= 1.0f;
        }
    }
}

static MissileState* alloc_missile(ViperEnv* e) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (!e->missiles[m].active) return &e->missiles[m];
    return 0;
}

/* Surface-launched SAMs use command guidance from the firing battery until
   their nose can acquire the target.  Keep that uplink conditional on the
   battery still holding a terrain-clear track; owner encodes -(SAM index+1). */
static int sam_command_track(const ViperEnv* e, const MissileState* m, Vec3 target_pos) {
    if (m->type != MSL_SAM || m->owner >= 0 || m->target < 0) return 0;
    int s = -(int)m->owner - 1;
    if (s < 0 || s >= VIPER_MAX_SAMS) return 0;
    const SamState* sm = &e->sams[s];
    if (!sm->alive || sm->state < SAM_TRACK || sm->target != m->target) return 0;
    /* Raise the radar origin above the launcher/base footprint to avoid a
       ground-plane self-hit while preserving terrain obstruction checks. */
    Vec3 radar = v3add(sm->pos, v3(0, 0, -12.0f));
    return viper_los_clear(&e->world, radar, target_pos);
}

static void spawn_missile(ViperEnv* e, int jet, int type, int target, Vec3 mem) {
    MissileState* m = alloc_missile(e);
    if (!m) return;
    const JetState* j = &e->jets[jet];
    memset(m, 0, sizeof(*m));
    Vec3 fwd = qrot(j->rb.q, v3(1, 0, 0));
    m->pos = v3add(j->rb.pos, v3(0, 0, 0.8f));
    m->vel = v3add(j->rb.vel, v3scale(fwd, 30.0f));
    m->mem = mem; m->tv_prev = v3(0, 0, 0);
    m->burn_t = MP[type].burn; m->fov = MP[type].fov;
    m->performance_mult = j->weapon_range_mult; m->life_mult = j->weapon_range_mult;
    m->pk_mult = j->weapon_pk_mult;
    m->owner = (int8_t)jet; m->target = (int8_t)target; m->type = (uint8_t)type; m->active = 1; m->team = j->team;
}

static int nearest_enemy_jet(const ViperEnv* e, int jet, float maxr, float max_off) {
    const JetState* j = &e->jets[jet];
    Vec3 fwd = qrot(j->rb.q, v3(1, 0, 0));
    int best = -1; float br = maxr;
    for (int k = 0; k < e->n_jets; k++) {
        const JetState* o = &e->jets[k];
        if (!o->alive || o->team == j->team || !(((e->trk_own[jet] | e->trk_team[j->team & 1]) >> k) & 1)) continue;
        Vec3 d = v3sub(o->rb.pos, j->rb.pos); float r = v3len(d);
        if (r < br && r > 1.0f && acosf(vclampf(v3dot(d, fwd) / r, -1, 1)) < max_off) { br = r; best = k; }
    }
    return best;
}

static float off_axis(const JetState* j, Vec3 p) {
    Vec3 d = v3sub(p, j->rb.pos); float r = v3len(d);
    if (r < 1.0f) return 0.0f;
    return acosf(vclampf(v3dot(d, qrot(j->rb.q, v3(1, 0, 0))) / r, -1.0f, 1.0f));
}

/* A HARM can be committed against a site that is radiating now or did so within the last VIPER_HARM_MEMORY seconds, inside the launch cone. */
int viper_harm_eligible(const ViperEnv* e, int jet, int s) {
    const SamState* sm = &e->sams[s];
    return sm->alive && sm->emit_age <= VIPER_HARM_MEMORY && off_axis(&e->jets[jet], sm->pos) < VIPER_HARM_OFFAXIS;
}

/* a HARM of this team is already guiding on site s (it frees up again as soon as that missile detonates, misses or despawns) */
int viper_harm_in_flight(const ViperEnv* e, int team, int s) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (ms->active && ms->type == MSL_HARM && ms->team == team && ms->target == ENT_SAM0 + s) return 1;
    }
    return 0;
}

/* >= 0: entity code to shoot at; -2: sites are alive but none is eligible and uncovered (hold fire); -1: no site left (the same trigger then releases bombs).
   Fire-control deconfliction (HTS/SMS): a site that already has a friendly HARM on the way is never shot again until that missile is gone.
   Only ELIGIBLE sites compete: choosing the nearest site regardless of emission / cone refused launches while another site was a valid target. */
static int pick_sam(const ViperEnv* e, int jet) {
    const JetState* j = &e->jets[jet];
    int pref = (j->target >= ENT_SAM0 && j->target < ENT_GROUND0) ? j->target - ENT_SAM0 : -1;
    int best = -1, any = 0; float br = 1e12f;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        if (!e->sams[s].alive) continue;
        any = 1;
        if (!viper_harm_eligible(e, jet, s)) continue;
        float r = v3len(v3sub(e->sams[s].pos, j->rb.pos));
        if (r > 240000.0f) continue;
        if (viper_harm_in_flight(e, j->team, s)) continue;  /* hold fire on a covered site */
        if (s == pref) return ENT_SAM0 + s;
        if (r < br) { br = r; best = ENT_SAM0 + s; }
    }
    return best >= 0 ? best : (any ? -2 : -1);
}

static void gun_burst(ViperEnv* e, int jet) {
    JetState* j = &e->jets[jet];
    if (j->gun_rounds < 10) return;
    j->gun_rounds -= 10;
    Vec3 fwd = qrot(j->rb.q, v3(1, 0, 0));
    for (int k = 0; k < e->n_jets; k++) {
        JetState* o = &e->jets[k];
        if (!o->alive || o->team == j->team) continue;
        Vec3 d = v3sub(o->rb.pos, j->rb.pos); float r = v3len(d);
        if (r < 1200.0f && r > 5.0f && acosf(vclampf(v3dot(d, fwd) / r, -1, 1)) < 0.045f &&
            viper_rndf(e, 0, 1) < 0.35f) viper_jet_damage(e, k, 0.30f, jet);
    }
    for (int g = 0; g < VIPER_MAX_GROUND; g++) {
        GroundUnit* u = &e->ground[g];
        if (!u->alive) continue;
        Vec3 d = v3sub(u->pos, j->rb.pos); float r = v3len(d);
        if (r < 1500.0f && r > 5.0f && acosf(vclampf(v3dot(d, fwd) / r, -1, 1)) < 0.05f && viper_rndf(e, 0, 1) < 0.4f) {
            u->alive = 0;
            e->ev[jet] += (u->type == GU_FRIENDLY_TROOPS) ? -1.0f : 0.25f;
        }
    }
}

/* Launch envelope. A missile needs a valid sensor track, the target inside the seeker/launch cone and a ripple interval since this jet's
   previous launch, so button-mashing cannot dump the whole rack in the first second at whatever happens to be in front. */
#define OFFAXIS_AMRAAM 0.785f   /* 45 deg */
#define OFFAXIS_AIM9X  0.520f   /* 30 deg */
#define CD_AMRAAM 2.0f
#define CD_AIM9X  1.5f
#define CD_HARM   2.5f

void viper_weapon_fire(ViperEnv* e, int jet, int weapon) {
    JetState* j = &e->jets[jet];
    if (!j->alive || weapon == WPN_NONE) return;
    switch (weapon) {
    case WPN_GUN: gun_burst(e, jet); break;
    case WPN_AMRAAM: {
        if (j->n_amraam <= 0 || j->wpn_cd > 0.0f) break;
        int t = -1;
        if (j->target >= 0 && j->target < ENT_SAM0 && j->target != jet && e->jets[(int)j->target].alive &&
            e->jets[(int)j->target].team != j->team && ((e->trk_team[j->team & 1] >> j->target) & 1) &&
            off_axis(j, e->jets[(int)j->target].rb.pos) < OFFAXIS_AMRAAM) t = j->target;
        else t = nearest_enemy_jet(e, jet, 80000.0f, OFFAXIS_AMRAAM);
        if (t < 0) break;
        j->n_amraam--; j->wpn_cd = CD_AMRAAM; spawn_missile(e, jet, MSL_AMRAAM, t, v3(0, 0, 0));
    } break;
    case WPN_AIM9X: {
        if (j->n_aim9 <= 0 || j->wpn_cd > 0.0f) break;
        int t = nearest_enemy_jet(e, jet, 12000.0f, OFFAXIS_AIM9X);
        if (t < 0) break;
        j->n_aim9--; j->wpn_cd = CD_AIM9X; spawn_missile(e, jet, MSL_AIM9X, t, v3(0, 0, 0));
    } break;
    case WPN_HARM_BOMB: {
        int s = (j->n_harm > 0) ? pick_sam(e, jet) : -1;
        if (s == -2) break;                                   /* sites alive but silent / outside the cone: hold fire */
        if (s >= 0) {
            if (j->wpn_cd > 0.0f) break;
            j->n_harm--; j->wpn_cd = CD_HARM; spawn_missile(e, jet, MSL_HARM, s, e->sams[s - ENT_SAM0].pos);
            if (!e->sams[s - ENT_SAM0].harm_credit) { e->sams[s - ENT_SAM0].harm_credit = 1; e->ev[jet] += 0.15f; }
        } else if (j->n_bomb > 0) {
            j->n_bomb--; j->n_stores = (uint8_t)(j->n_stores > 0 ? j->n_stores - 1 : 0);
            j->stores_kg -= 230.0f; if (j->stores_kg < 0) j->stores_kg = 0;
            MissileState* m = alloc_missile(e);
            if (m) {
                memset(m, 0, sizeof(*m));
                m->pos = v3add(j->rb.pos, v3(0, 0, 1.0f)); m->vel = j->rb.vel;
                m->owner = (int8_t)jet; m->target = ENT_NONE; m->type = MSL_BOMB; m->active = 1; m->team = j->team;
            }
        }
    } break;
    default: break;
    }
}

static void detonate_bomb(ViperEnv* e, const MissileState* m) {
    {   /* smooth impact-proximity bonus: near misses give a learning signal, direct hits the most */
        float miss = 1e9f;
        for (int g = 0; g < VIPER_MAX_GROUND; g++) {
            const GroundUnit* u = &e->ground[g];
            if (!u->alive || u->type == GU_FRIENDLY_TROOPS) continue;
            float dx = u->pos.x - m->pos.x, dy = u->pos.y - m->pos.y;
            float dd = sqrtf(dx * dx + dy * dy);
            if (dd < miss) miss = dd;
        }
        if (miss < 1e8f) e->ev[m->owner] += 0.15f * expf(-miss / 60.0f);
    }
    for (int g = 0; g < VIPER_MAX_GROUND; g++) {
        GroundUnit* u = &e->ground[g];
        if (!u->alive) continue;
        float dx = u->pos.x - m->pos.x, dy = u->pos.y - m->pos.y;
        if (dx * dx + dy * dy < BOMB_RADIUS * BOMB_RADIUS) {
            u->alive = 0;
            e->ev[m->owner] += (u->type == GU_FRIENDLY_TROOPS) ? -1.0f : 0.3f;
        }
    }
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        SamState* sm = &e->sams[s];
        if (!sm->alive) continue;
        float dx = sm->pos.x - m->pos.x, dy = sm->pos.y - m->pos.y;
        if (dx * dx + dy * dy < BOMB_RADIUS * BOMB_RADIUS) { sm->alive = 0; e->ev[m->owner] += 0.4f; }
    }
}

void viper_weapons_step(ViperEnv* e, float dt) {
    for (int mi = 0; mi < VIPER_MAX_MISSILES; mi++) {
        MissileState* m = &e->missiles[mi];
        if (!m->active) continue;
        m->age += dt;
        float rho; viper_atmosphere(-m->pos.z, &rho, 0, 0, 0);
        float spd = v3len(m->vel);
        Vec3 p0 = m->pos;

        if (m->type == MSL_BOMB) {
            Vec3 a = v3(0, 0, VIPER_G0);
            float dec = 0.00002f * spd * (rho / 1.225f);
            a = v3sub(a, v3scale(m->vel, dec));
            m->vel = v3add(m->vel, v3scale(a, dt));
            m->pos = v3add(m->pos, v3scale(m->vel, dt));
            if (-m->pos.z <= viper_ground_height(&e->world, m->pos.x, m->pos.y)) { detonate_bomb(e, m); m->active = 0; }
            continue;
        }
        const MslParams* P = &MP[m->type];
        float perf = m->performance_mult > 0.0f ? m->performance_mult : 1.0f;
        float life = m->life_mult > 0.0f ? P->life * m->life_mult : P->life;
        if (m->age > life) { m->active = 0; continue; }

        /* target state */
        Vec3 tp = {0, 0, 0}, tv = {0, 0, 0}; float rcs; int kind, have = 0;
        if (m->target >= 0) {
            have = viper_entity(e, m->target, m->team, &tp, &tv, &rcs, &kind);
            if (!have && m->type != MSL_HARM) m->target = ENT_NONE;
            if (m->type == MSL_HARM) {
                int sidx = m->target - ENT_SAM0;
                if (sidx < 0 || sidx >= VIPER_MAX_SAMS || !e->sams[sidx].alive) { m->active = 0; continue; }
                if (e->sams[sidx].state != SAM_RADAR_OFF) m->mem = e->sams[sidx].pos;
                tp = m->mem; tv = v3(0, 0, 0); have = 1;
            }
        }
        Vec3 acmd = v3(0, 0, 0);
        if (have && m->age > 0.4f) {
            Vec3 R = v3sub(tp, m->pos); float r = v3len(R);
            Vec3 dir = v3scale(m->vel, 1.0f / (spd + 1e-3f));
            /* A SAM's ground radar supplies command guidance during pitch-over.
               Do not mistake the initial vertical-launch off-boresight angle
               for a lost seeker lock; the launcher LOS/track check above is
               the authority until the missile's own seeker can see the jet. */
            int command_track = sam_command_track(e, m, tp);
            float off_axis = r > 1.0f ? v3dot(R, dir) / r : 1.0f;
            int seeker_track = m->type == MSL_SAM && m->age > 1.2f && off_axis >= cosf(P->fov) &&
                               viper_los_clear(&e->world, m->pos, tp);
            if (m->type == MSL_SAM && !command_track && !seeker_track) { m->target = ENT_NONE; have = 0; }
            else if (!command_track && !(m->type == MSL_HARM && e->world.hm_n >= 2) && m->age > 1.2f && r > 1.0f && v3dot(R, dir) / r < cosf(P->fov)) {
                m->target = ENT_NONE; have = 0;             /* (a lofting HARM flies GPS/INS to the site: no seeker cone while it climbs) */
            }
            /* chaff / flare decoys */
            if (have && m->type != MSL_HARM && m->target < ENT_SAM0 && r < 4000.0f && !m->rolled &&
                e->jets[(int)m->target].cm_timer > 0.0f) {
                m->rolled = 1;                                   /* one decoy roll per engagement */
                if (viper_rndf(e, 0, 1) < (m->type == MSL_AIM9X ? 0.55f : 0.45f)) { m->target = ENT_NONE; have = 0; }
            }
        }
        if (have && m->age > 0.4f) {
            /* HARM loft (terrain worlds): steer at a point above the site whose height shrinks with the remaining ground range, so the missile arcs over
               ridges and dives onto the target; a straight proportional-navigation line hit terrain on ~77 % of shots, on average 15 km short. */
            Vec3 tg = tp;
            if (m->type == MSL_HARM && e->world.hm_n >= 2) {
                float hx = tp.x - m->pos.x, hy = tp.y - m->pos.y;
                tg.z -= vclampf((sqrtf(hx * hx + hy * hy) - VIPER_HARM_TERMINAL) * VIPER_HARM_LOFT_SLOPE, 0.0f, VIPER_HARM_LOFT_MAX);
            }
            Vec3 R = v3sub(tg, m->pos); float r = v3len(R) + 1e-3f;
            Vec3 vhat = v3scale(m->vel, 1.0f / (spd + 1e-3f));
            Vec3 l = v3scale(R, 1.0f / r), vr = v3sub(tv, m->vel);
            Vec3 Om = v3scale(v3cross(R, vr), 1.0f / (r * r));
            float Vc = fmaxf(-v3dot(R, vr) / r, 0.0f);
            /* Vector PN turns the missile velocity about the LOS angular-rate
               vector.  Crossing with LOS itself leaves a near-vertical launch
               accelerating mostly vertically, so it never pitches over. */
            acmd = v3scale(v3cross(Om, vhat), P->N * Vc);
            if (m->type == MSL_SAM && sam_command_track(e, m, tp) && v3dot(l, vhat) < cosf(0.26f)) {
                /* Radar command guidance supplies a smooth pitch-over while
                   the target is outside the missile nose seeker. */
                float align = vclampf(v3dot(l, vhat), -1.0f, 1.0f);
                Vec3 pitch = v3sub(l, v3scale(vhat, align));
                float plen = v3len(pitch);
                if (plen > 1.0e-4f) {
                    float turn_g = fminf(P->maxg * 0.85f, acosf(align) * 24.0f);
                    acmd = v3add(acmd, v3scale(pitch, turn_g * VIPER_G0 / plen));
                }
            }
            /* augmented PN: add half the target's acceleration normal to the LOS */
            if (m->type != MSL_HARM && m->age > 0.5f) {
                Vec3 at = v3scale(v3sub(tv, m->tv_prev), 1.0f / dt);
                at = v3sub(at, v3scale(l, v3dot(at, l)));
                acmd = v3add(acmd, v3scale(at, 0.5f * P->N));
            }
            acmd.z -= VIPER_G0 * 0.95f;                          /* gravity compensation (lofting/glide) */
            float am = v3len(acmd), lim = P->maxg * VIPER_G0;
            if (am > lim) acmd = v3scale(acmd, lim / am);
        }
        m->tv_prev = tv;

        /* propulsion + drag */
        float thr = 0.0f;
        if (m->age < P->burn) thr = ((m->age < P->boost_t) ? P->a_boost : P->a_sus) * perf;
        float aG = v3len(acmd) / VIPER_G0;
        float drag = 0.00002f * spd * spd * (rho / 1.225f) + 0.4f * aG * aG;
        Vec3 vdir = v3add(m->vel, v3scale(v3add(acmd, v3(0, 0, VIPER_G0)), dt));
        float vl = v3len(vdir) + 1e-6f;
        spd += (thr - drag) * dt;
        if (spd < 0.0f) spd = 0.0f;
        m->vel = v3scale(vdir, spd / vl);
        m->pos = v3add(m->pos, v3scale(m->vel, dt));
        if (m->age > P->burn && spd < 180.0f) { m->active = 0; continue; }

        /* proximity fuze via segment closest approach */
        if (have) {
            Vec3 tp1 = v3add(tp, v3scale(tv, dt));
            Vec3 r0 = v3sub(p0, tp), r1 = v3sub(m->pos, tp1), d = v3sub(r1, r0);
            float dd = v3dot(d, d);
            float u = dd > 1e-6f ? vclampf(-v3dot(r0, d) / dd, 0.0f, 1.0f) : 0.0f;
            Vec3 c = v3add(r0, v3scale(d, u));
            if (v3len(c) < P->fuse) {
                if (m->type == MSL_HARM) {
                    int s = m->target - ENT_SAM0;
                    if (viper_rndf(e, 0, 1) < vclampf(P->pk * m->pk_mult, 0.05f, 0.98f)) { e->sams[s].alive = 0; e->ev[m->owner] += 1.0f; }
                } else if (m->target < ENT_SAM0) {
                    float dmg = (viper_rndf(e, 0, 1) < vclampf(P->pk * m->pk_mult, 0.05f, 0.98f)) ? 1.0f : 0.4f;
                    viper_jet_damage(e, m->target, dmg, m->type == MSL_SAM ? -1 : m->owner);
                }
                m->active = 0; continue;
            }
        }
        if (-m->pos.z <= viper_ground_height(&e->world, m->pos.x, m->pos.y)) {
            if (m->type == MSL_HARM && have && v3len(v3sub(tp, m->pos)) < 80.0f && viper_rndf(e, 0, 1) < vclampf(P->pk * m->pk_mult, 0.05f, 0.98f)) {
                int s = m->target - ENT_SAM0;
                if (s >= 0 && s < VIPER_MAX_SAMS && e->sams[s].alive) { e->sams[s].alive = 0; e->ev[m->owner] += 1.0f; }
            }
            m->active = 0;
        }
    }
}

void viper_defenses_step(ViperEnv* e, float dt) {
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        SamState* sm = &e->sams[s];
        if (!sm->alive) continue;
        if (sm->cool > 0.0f) sm->cool -= dt;
        sm->emit_age = sm->state != SAM_RADAR_OFF ? 0.0f : sm->emit_age + dt;      /* emitter memory for HARM launches */
        /* defensive shutdown when a HARM is inbound */
        int harm = 0;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
            const MissileState* ms = &e->missiles[m];
            if (ms->active && ms->type == MSL_HARM && ms->target == ENT_SAM0 + s && ms->age > 1.0f &&
                v3len(v3sub(ms->pos, sm->pos)) < 30000.0f) harm = 1;
        }
        if (harm && sm->state != SAM_RADAR_OFF) { sm->state = SAM_RADAR_OFF; sm->timer = fmaxf(8.0f, sm->blink_off); sm->target = -1; sm->dwell = 0; }
        if (sm->state == SAM_RADAR_OFF) {
            sm->timer -= dt;
            if (sm->timer <= 0.0f && !harm) { sm->state = SAM_SEARCH; sm->dwell = 0; sm->blink_left = sm->blink_on; }
            continue;
        }
        sm->blink_left -= dt;
        if (sm->blink_left <= 0.0f && sm->blink_off > 0.0f) {
            sm->state = SAM_RADAR_OFF; sm->timer = sm->blink_off; sm->target = -1; sm->dwell = 0.0f;
            continue;
        }
        int tgt = -1; float br = 45000.0f * (sm->range_mult > 0.0f ? sm->range_mult : 1.0f);
        for (int k = 0; k < e->n_jets; k++) {
            const JetState* j = &e->jets[k];
            if (!j->alive || j->team == 1 || j->agl < 30.0f) continue;
            float r = v3len(v3sub(j->rb.pos, sm->pos));
            if (r < br && viper_los_clear(&e->world, v3add(sm->pos, v3(0, 0, -12.0f)), j->rb.pos)) { br = r; tgt = k; }
        }
        if (tgt < 0) { sm->state = SAM_SEARCH; sm->dwell = 0; sm->target = -1; continue; }
        sm->target = (int8_t)tgt; sm->dwell += dt;
        if (sm->state == SAM_SEARCH && sm->dwell > 2.0f) { sm->state = SAM_TRACK; sm->dwell = 0; }
        else if (sm->state == SAM_TRACK && sm->dwell > 2.0f) { sm->state = SAM_LAUNCH; sm->dwell = 0; }
        else if (sm->state == SAM_LAUNCH && sm->missiles > 0 && sm->cool <= 0.0f && br < 35000.0f * (sm->range_mult > 0.0f ? sm->range_mult : 1.0f)) {
            MissileState* m = alloc_missile(e);
            if (m) {
                memset(m, 0, sizeof(*m));
                m->pos = v3add(sm->pos, v3(0, 0, -5.0f)); m->vel = v3(0, 0, -150.0f);
                m->burn_t = MP[MSL_SAM].burn; m->fov = MP[MSL_SAM].fov;
                m->owner = (int8_t)(-s - 1); /* negative owner identifies the command-guidance battery */
                m->target = (int8_t)tgt;
                m->performance_mult = sm->range_mult > 0.0f ? sm->range_mult : 1.0f;
                m->life_mult = m->performance_mult; m->pk_mult = sm->pk_mult > 0.0f ? sm->pk_mult : 1.0f;
                m->type = MSL_SAM; m->active = 1; m->team = 1;
                sm->missiles--; sm->cool = 6.0f;
            }
        }
    }
    /* AAA flak / MANPADS bubble */
    for (int g = 0; g < VIPER_MAX_GROUND; g++) {
        const GroundUnit* u = &e->ground[g];
        if (!u->alive || u->type != GU_HOSTILE_AAA) continue;
        for (int k = 0; k < e->n_jets; k++) {
            const JetState* j = &e->jets[k];
            if (!j->alive || j->team == 1) continue;
            float r = v3len(v3sub(j->rb.pos, u->pos));
            if (r < 3500.0f && j->agl < 4500.0f && viper_rndf(e, 0, 1) < 0.10f)
                viper_jet_damage(e, k, 0.04f * (1.0f - r / 3500.0f) + 0.002f, -1);
        }
    }
}

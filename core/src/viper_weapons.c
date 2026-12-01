/* viper_weapons.c - PN/APN missiles (AIM-120, AIM-9X, HARM, SAM), bombs, 20 mm gun,
 * SAM batteries and AAA. Fixed-capacity arrays, no allocation. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#if !defined(__CUDACC__)
/* showcase-only flare model (viper_live.h); off unless the game viewer turns it on, so training and evaluation are unchanged */
int viper_showcase_flares = 0;
int viper_sc_flares[VIPER_MAX_JETS];
float viper_sc_flare_age[VIPER_MAX_JETS];
#endif
#include "viper_sim.h"
#include "viper_rf.h"
#include "viper_sam.h"

#if !defined(__CUDACC__)
/* showcase-only shared air-to-air envelope (viper_live.h): one set of Fox-2 / Fox-3 launch limits for the player and every
 * AI jet in the game viewer.  Off by default, so training, evaluation and the DLZ tables keep the simulator's envelope. */
int viper_showcase_envelope = 0;
float viper_showcase_cone(int weapon) { return weapon == VWPN_AAM ? 0.6109f /* 35 deg */ : 0.5236f /* 30 deg */; }
float viper_showcase_range(int weapon, Vec3 shooter, const JetState* target) {
    if (weapon == VWPN_AAM) return 26000.0f;
    Vec3 to = v3sub(shooter, target->rb.pos);
    float c = v3dot(target->rb.vel, to) / (fmaxf(v3len(target->rb.vel), 1.0f) * fmaxf(v3len(to), 1.0f));   /* +1 nose on, -1 tail chase */
    float range = c < 0.0f ? 4800.0f - 1200.0f * c : 4800.0f - 600.0f * c;      /* 6.0 km rear, 4.8 km beam, 4.2 km head on */
    return target->ab > 0.5f ? range * 1.15f : range;
}
static int showcase_launch_ok(const ViperEnv* e, int jet, int weapon) {
    const JetState* j = &e->jets[jet];
    int t = j->target;
    if (t < 0 || t >= e->n_jets || t == jet || !e->jets[t].alive) return 0;
    Vec3 d = v3sub(e->jets[t].rb.pos, j->rb.pos);
    float r = v3len(d);
    float off = r < 1.0f ? 0.0f : acosf(vclampf(v3dot(d, qrot(j->rb.q, v3(1, 0, 0))) / r, -1.0f, 1.0f));
    return off <= viper_showcase_cone(weapon) + 1e-3f && r <= viper_showcase_range(weapon, j->rb.pos, &e->jets[t]);
}
#endif

typedef struct { float burn, boost_t, a_boost, a_sus, maxg, N, fov, fuse, pk, life; } MslParams;
#define MP_SAM_REACH 6
static const MslParams MP[7] = {
    {0},
    /* AMRAAM */ { 8.0f, 2.0f, 95.0f, 55.0f, 35.0f, 4.0f, 0.70f, 15.0f, 0.85f, 70.0f },
    /* AIM-9X */ { 4.0f, 1.0f, 160.0f, 110.0f, 60.0f, 4.0f, 0.90f, 10.0f, 0.80f, 25.0f },
    /* HARM   */ { 20.0f, 2.0f, 60.0f, 32.0f, 20.0f, 4.0f, 0.80f, 40.0f, 0.90f, 120.0f },
    /* SAM    */ { 12.0f, 3.0f, 90.0f, 60.0f, 35.0f, 4.0f, 0.80f, 45.0f, 0.80f, 45.0f },
    /* bomb   */ { 0 },
    /* SAM, longer reach (VIPER_SAM_REACH) */ { 12.0f, 5.0f, 130.0f, 65.0f, 35.0f, 4.0f, 0.80f, 45.0f, 0.80f, 65.0f },
};

/* parameter row of a missile type under this env's ground-defence bits */
static int msl_row(const ViperEnv* e, int type) { return type == MSL_SAM && (e->sam_doctrine & VIPER_SAM_REACH) ? MP_SAM_REACH : type; }

void viper_sam_launch_setup(const ViperEnv* e, MissileState* m) {
    m->burn_t = MP[msl_row(e, MSL_SAM)].burn; m->fov = MP[msl_row(e, MSL_SAM)].fov;
}

#define BOMB_RADIUS 35.0f

/* a site is destroyed (anti-radiation missile or bomb) */
static void sam_destroyed(ViperEnv* e, int s) { e->sams[s].alive = 0; e->sam_rew[s] -= VIPER_SAM_LOSS; }

void viper_jet_damage(ViperEnv* e, int i, float dmg, int shooter) {
    JetState* j = &e->jets[i];
    if (!j->alive) return;
    j->health -= dmg;
    if (j->health <= 0.0f) {
        j->alive = 0; j->crashed = 1; j->crash_reason = CRASH_SHOT;
        viper_kc_log(e, KC_KILL, shooter >= 0 && shooter < e->n_jets ? shooter : -1, i, -1);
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

/* Terrain diffraction without the radar equation: the site's original range, eaten into by the two-way terrain loss. */
int viper_sam_sees_over_terrain(const ViperEnv* e, const SamState* sm, Vec3 target_pos) {
    const Vec3 radar = v3add(sm->pos, v3(0, 0, -12.0f));
    const float rmax = 45000.0f * (sm->range_mult > 0.0f ? sm->range_mult : 1.0f) * VIPER_UQ_M(e->uq.sam_radar_range_mult);
    const float r = fmaxf(v3len(v3sub(target_pos, radar)), 1.0f);
    return 40.0f * log10f(rmax / r) >= 2.0f * viper_rf_diffraction_db(&e->world, radar, target_pos, VIPER_RF_LAMBDA_X);
}

/* Battery s holds a fire-control track on the missile's target. */
static int sam_site_tracks(const ViperEnv* e, int s, const MissileState* m, Vec3 target_pos) {
    const SamState* sm = &e->sams[s];
    if (!sm->alive || sm->state < SAM_TRACK || sm->target != m->target) return 0;
    if (viper_rf_on(e, VIPER_RF_RADAR) && m->target < e->n_jets) return viper_rf_sam_sees(e, sm, m->target, VIPER_RF_LAMBDA_X);
    if (viper_rf_on(e, VIPER_RF_DIFFRACTION)) return viper_sam_sees_over_terrain(e, sm, target_pos);
    /* Raise the radar origin above the launcher/base footprint to avoid a
       ground-plane self-hit while preserving terrain obstruction checks. */
    Vec3 radar = v3add(sm->pos, v3(0, 0, -12.0f));
    return viper_los_clear(&e->world, radar, target_pos);
}

/* Surface-launched SAMs use command guidance from the firing battery until
   their nose can acquire the target.  Keep that uplink conditional on the
   battery still holding a terrain-clear track; owner encodes -(SAM index+1).
   With VIPER_SAM_HANDOFF any other battery that tracks the same jet and has a
   clear path to the missile can send the commands instead. */
static int sam_command_track(const ViperEnv* e, const MissileState* m, Vec3 target_pos) {
    if (m->type != MSL_SAM || m->owner >= 0 || m->target < 0) return 0;
    int s = -(int)m->owner - 1;
    if (s < 0 || s >= VIPER_MAX_SAMS) return 0;
    if (sam_site_tracks(e, s, m, target_pos)) return 1;
    if (!(e->sam_doctrine & VIPER_SAM_HANDOFF)) return 0;
    for (int k = 0; k < VIPER_MAX_SAMS; k++)
        if (k != s && sam_site_tracks(e, k, m, target_pos) &&
            viper_los_clear(&e->world, v3add(e->sams[k].pos, v3(0, 0, -12.0f)), m->pos)) return 1;
    return 0;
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
    m->pk_mult = j->weapon_pk_mult * VIPER_UQ_SIDE(e->uq, j->team, jet_pk_mult);
    m->owner = (int8_t)jet; m->target = (int8_t)target; m->type = (uint8_t)type; m->active = 1; m->team = j->team;
    viper_kc_log(e, KC_LAUNCH, jet, target, type);
}

/* kill-chain code of the unit that fired a missile: 0..7 a jet, VIPER_KC_SAM_ACTOR + s battery s */
static int kc_actor(const MissileState* m) { return m->owner >= 0 ? m->owner : VIPER_KC_SAM_ACTOR + (-(int)m->owner - 1); }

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

/* an enemy jet that is tracked (own or datalink) and inside the launch cone */
static int air_target_ok(const ViperEnv* e, int jet, int t, float max_off, float max_r) {
    const JetState* j = &e->jets[jet];
    if (t < 0 || t >= e->n_jets || t == jet) return 0;
    const JetState* o = &e->jets[t];
    if (!o->alive || o->team == j->team || !(((e->trk_own[jet] | e->trk_team[j->team & 1]) >> t) & 1)) return 0;
    return off_axis(j, o->rb.pos) < max_off && v3len(v3sub(o->rb.pos, j->rb.pos)) < max_r;
}

int viper_weapon_fire(ViperEnv* e, int jet, int weapon) {
    JetState* j = &e->jets[jet];
    if (!j->alive) return 0;
#if !defined(__CUDACC__)
    if (viper_showcase_envelope && (weapon == VWPN_AAM || weapon == VWPN_IR) && !showcase_launch_ok(e, jet, weapon)) return 0;
#endif
    switch (weapon) {
    case VWPN_GUN:
        if (j->gun_rounds < 10) return 0;
        gun_burst(e, jet); return 1;
    case VWPN_AAM:
        if (j->n_amraam <= 0 || j->wpn_cd > 0.0f || !air_target_ok(e, jet, j->target, OFFAXIS_AMRAAM, 1.0e9f)) return 0;
        j->n_amraam--; j->wpn_cd = CD_AMRAAM; spawn_missile(e, jet, MSL_AMRAAM, j->target, v3(0, 0, 0)); return 1;
    case VWPN_IR:
        if (j->n_aim9 <= 0 || j->wpn_cd > 0.0f || !air_target_ok(e, jet, j->target, OFFAXIS_AIM9X, 12000.0f)) return 0;
        j->n_aim9--; j->wpn_cd = CD_AIM9X; spawn_missile(e, jet, MSL_AIM9X, j->target, v3(0, 0, 0)); return 1;
    case VWPN_HARM: {
        int s = j->target - ENT_SAM0;
        if (j->n_harm <= 0 || j->wpn_cd > 0.0f || s < 0 || s >= VIPER_MAX_SAMS) return 0;
        if (!viper_harm_eligible(e, jet, s) || viper_harm_in_flight(e, j->team, s)) return 0;
        j->n_harm--; j->wpn_cd = CD_HARM; spawn_missile(e, jet, MSL_HARM, j->target, e->sams[s].pos); return 1;
    }
    case VWPN_BOMB: {
        if (j->n_bomb <= 0) return 0;
        MissileState* m = alloc_missile(e);
        if (!m) return 0;
        j->n_bomb--; j->n_stores = (uint8_t)(j->n_stores > 0 ? j->n_stores - 1 : 0);
        j->stores_kg -= 230.0f; if (j->stores_kg < 0) j->stores_kg = 0;
        memset(m, 0, sizeof(*m));
        m->pos = v3add(j->rb.pos, v3(0, 0, 1.0f)); m->vel = j->rb.vel;
        m->owner = (int8_t)jet; m->target = ENT_NONE; m->type = MSL_BOMB; m->active = 1; m->team = j->team;
        viper_kc_log(e, KC_LAUNCH, jet, -1, MSL_BOMB);
        return 1;
    }
    default: return 0;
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
            if (u->type == GU_HOSTILE_ARMOR)                              /* the asset the sites defend: every site answers */
                for (int s = 0; s < e->sams_total && s < VIPER_MAX_SAMS; s++)
                    e->sam_rew[s] -= VIPER_SAM_ASSET_LOSS / ((float)VIPER_CAS_ARMOR * (float)e->sams_total);
        }
    }
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        SamState* sm = &e->sams[s];
        if (!sm->alive) continue;
        float dx = sm->pos.x - m->pos.x, dy = sm->pos.y - m->pos.y;
        if (dx * dx + dy * dy < BOMB_RADIUS * BOMB_RADIUS) { sam_destroyed(e, s); e->ev[m->owner] += 0.4f; }
    }
}

void viper_weapons_step(ViperEnv* e, float dt) {
    uint32_t was = 0, fuzed = 0;                                   /* kill-chain: which rounds were flying, which reached the target */
    for (int mi = 0; mi < VIPER_MAX_MISSILES; mi++) if (e->missiles[mi].active) was |= 1u << mi;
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
            if (-m->pos.z <= viper_ground_height(&e->world, m->pos.x, m->pos.y)) { detonate_bomb(e, m); m->active = 0; fuzed |= 1u << mi; }
            continue;
        }
        const MslParams* P = &MP[msl_row(e, m->type)];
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
        int coasting = 0;              /* VIPER_SAM_COAST: no track, flying at the predicted target (tp / tv stay the truth) */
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
                               viper_los_clear(&e->world, m->pos, tp) &&
                               !(viper_rf_on(e, VIPER_RF_RADAR) && viper_rf_in_clutter_notch(e, m->pos, tp, tv));
            if (m->type == MSL_SAM && !command_track && !seeker_track) {
                const float window = e->sam_coast_s > 0.0f ? e->sam_coast_s : 8.0f;
                if ((e->sam_doctrine & VIPER_SAM_COAST) && m->coast_t + dt <= window) { m->coast_t += dt; coasting = 1; }
                else { m->target = ENT_NONE; have = 0; }
            } else if (!command_track && !(m->type == MSL_HARM && e->world.hm_n >= 2) && m->age > 1.2f && r > 1.0f && v3dot(R, dir) / r < cosf(P->fov)) {
                m->target = ENT_NONE; have = 0;             /* (a lofting HARM flies GPS/INS to the site: no seeker cone while it climbs) */
            }
            if (m->type == MSL_SAM && have && !coasting) {
                if (m->coast_t > 0.0f) m->tv_prev = tv;     /* reacquired: no acceleration estimate across the gap */
                m->mem = tp; m->mem_vel = tv; m->coast_t = 0.0f;
            }
            if (m->type == MSL_AIM9X && have && viper_rf_on(e, VIPER_RF_CLOUD) &&       /* heat seeker blind through cloud */
                -2.0f * logf(fmaxf(viper_rf_optic_factor(e, m->pos, tp), 1.0e-30f)) > VIPER_RF_IR_LOSS) { m->target = ENT_NONE; have = 0; }
            /* chaff / flare decoys */
            if (have && !coasting && m->type != MSL_HARM && m->target < ENT_SAM0 && r < 4000.0f && !m->rolled &&
                e->jets[(int)m->target].cm_timer > 0.0f) {
#if !defined(__CUDACC__)
                if (viper_showcase_flares && m->type == MSL_AIM9X) {          /* showcase duel only (viewer): heat-aware flares */
                    int t = m->target, n = viper_sc_flares[t] < 3 ? viper_sc_flares[t] : 3;
                    if (n < 3 && viper_sc_flare_age[t] < 0.7f) goto decoy_later;   /* wait for the salvo to finish */
                    const JetState* tj = &e->jets[t];
                    Vec3 los = v3scale(R, 1.0f / r), tv_hat = v3scale(tj->rb.vel, 1.0f / fmaxf(v3len(tj->rb.vel), 1.0f));
                    int pulling = tj->nz > 5.0f && fabsf(v3dot(los, tv_hat)) < 0.8f;   /* hard turn, beaming the seeker */
                    float p = (tj->ab > 0.3f ? 0.15f : 0.35f) + 0.15f * (float)(n - 1) + (pulling ? 0.15f : 0.0f);
                    m->rolled = 1;
                    if (viper_rndf(e, 0, 1) < p) { m->target = ENT_NONE; have = 0; }
                    goto decoy_later;
                }
#endif
                m->rolled = 1;                                   /* one decoy roll per engagement */
                if (viper_rndf(e, 0, 1) < (m->type == MSL_AIM9X ? 0.55f : 0.45f)) { m->target = ENT_NONE; have = 0; }
            }
#if !defined(__CUDACC__)
            decoy_later:;
#endif
        }
        if (have && m->age > 0.4f) {
            /* HARM loft (terrain worlds): steer at a point above the site whose height shrinks with the remaining ground range, so the missile arcs over
               ridges and dives onto the target; a straight proportional-navigation line hit terrain on ~77 % of shots, on average 15 km short. */
            Vec3 tg = coasting ? v3add(m->mem, v3scale(m->mem_vel, m->coast_t)) : tp;
            if (m->type == MSL_HARM && e->world.hm_n >= 2) {
                float hx = tp.x - m->pos.x, hy = tp.y - m->pos.y;
                tg.z -= vclampf((sqrtf(hx * hx + hy * hy) - VIPER_HARM_TERMINAL) * VIPER_HARM_LOFT_SLOPE, 0.0f, VIPER_HARM_LOFT_MAX);
            }
            Vec3 R = v3sub(tg, m->pos); float r = v3len(R) + 1e-3f;
            Vec3 vhat = v3scale(m->vel, 1.0f / (spd + 1e-3f));
            const Vec3 gv = coasting ? m->mem_vel : tv;
            Vec3 l = v3scale(R, 1.0f / r), vr = v3sub(gv, m->vel);
            Vec3 Om = v3scale(v3cross(R, vr), 1.0f / (r * r));
            float Vc = fmaxf(-v3dot(R, vr) / r, 0.0f);
            /* Vector PN turns the missile velocity about the LOS angular-rate
               vector.  Crossing with LOS itself leaves a near-vertical launch
               accelerating mostly vertically, so it never pitches over. */
            acmd = v3scale(v3cross(Om, vhat), P->N * Vc);
            if (m->type == MSL_SAM && (coasting || sam_command_track(e, m, tp)) && v3dot(l, vhat) < cosf(0.26f)) {
                /* Radar command guidance supplies a smooth pitch-over while
                   the target is outside the missile nose seeker (a coasting
                   missile steers the same way at its predicted point). */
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
                Vec3 at = v3scale(v3sub(gv, m->tv_prev), 1.0f / dt);
                at = v3sub(at, v3scale(l, v3dot(at, l)));
                acmd = v3add(acmd, v3scale(at, 0.5f * P->N));
            }
            acmd.z -= VIPER_G0 * 0.95f;                          /* gravity compensation (lofting/glide) */
            float am = v3len(acmd), lim = P->maxg * VIPER_G0;
            if (am > lim) acmd = v3scale(acmd, lim / am);
        }
        m->tv_prev = coasting ? m->mem_vel : tv;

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
                fuzed |= 1u << mi;
                if (m->type == MSL_HARM) {
                    int s = m->target - ENT_SAM0;
                    if (viper_rndf(e, 0, 1) < vclampf(P->pk * m->pk_mult, 0.05f, 0.98f)) {
                        if (e->sams[s].alive) sam_destroyed(e, s);
                        e->ev[m->owner] += 1.0f; viper_kc_log(e, KC_KILL, m->owner, m->target, -1);
                    }
                } else if (m->target < ENT_SAM0) {
                    float dmg = (viper_rndf(e, 0, 1) < vclampf(P->pk * m->pk_mult, 0.05f, 0.98f)) ? 1.0f : 0.4f;
                    const JetState* hit = &e->jets[(int)m->target];
                    const float before = hit->alive ? hit->health : 0.0f;
                    viper_jet_damage(e, m->target, dmg, m->type == MSL_SAM ? -1 : m->owner);
                    const int site = -(int)m->owner - 1;                /* the firing site's reward: health removed, kill */
                    if (m->type == MSL_SAM && site >= 0 && site < VIPER_MAX_SAMS && before > 0.0f)
                        e->sam_rew[site] += fminf(dmg, before) + (hit->alive ? 0.0f : VIPER_SAM_KILL_BONUS);
                }
                m->active = 0; continue;
            }
        }
        if (-m->pos.z <= viper_ground_height(&e->world, m->pos.x, m->pos.y)) {
            if (m->type == MSL_HARM && have && v3len(v3sub(tp, m->pos)) < 80.0f && viper_rndf(e, 0, 1) < vclampf(P->pk * m->pk_mult, 0.05f, 0.98f)) {
                int s = m->target - ENT_SAM0;
                fuzed |= 1u << mi;
                if (s >= 0 && s < VIPER_MAX_SAMS && e->sams[s].alive) {
                    sam_destroyed(e, s); e->ev[m->owner] += 1.0f; viper_kc_log(e, KC_KILL, m->owner, m->target, -1);
                }
            }
            m->active = 0;
        }
    }
    for (int mi = 0; mi < VIPER_MAX_MISSILES; mi++)                /* every round that stopped flying this step */
        if ((was >> mi & 1u) && !e->missiles[mi].active) {
            const MissileState* m = &e->missiles[mi];
            viper_kc_log(e, (fuzed >> mi & 1u) ? KC_HIT : KC_MISS, kc_actor(m), m->target, m->type);
        }
}

/* doctrine 1 launch envelope: some flight time t up to 35 s must cover the range with the distance the missile flies by t
 * plus the target's closing speed times t.  The distances (km at 0, 5, ..., 35 s) are rounded from SAM flights in scripted
 * SEAD episodes under a first draft of this gate: the mean path length of the missiles still flying in each 5 s age bin,
 * taken at the bin's end, so on the short side.  Later the missile is below about 480 m/s.  Head on at 250 m/s closing the
 * gate reaches about 27 km, against a still target 19 km, against a jet opening at 250 m/s 10 km. */
static const float SAM_PATH_KM[8] = { 0.0f, 0.5f, 2.6f, 6.0f, 9.6f, 12.9f, 16.0f, 18.9f };
/* the longer-reach interceptor, measured the same way (0, 5, ..., 60 s; still above about 530 m/s at the end).  Still
 * target: about 40 km. */
static const float SAM_REACH_PATH_KM[13] = { 0.0f, 0.6f, 3.4f, 7.5f, 11.8f, 15.7f, 19.2f, 22.6f, 25.9f, 29.1f, 32.1f, 35.7f, 39.7f };
int viper_sam_in_envelope(const ViperEnv* e, const SamState* sm, const JetState* j, float r) {
    const int reach = (e->sam_doctrine & VIPER_SAM_REACH) != 0;
    float perf = sm->range_mult > 0.0f ? sm->range_mult : 1.0f;
    Vec3 rel = v3sub(j->rb.pos, sm->pos);
    float closing = -v3dot(j->rb.vel, rel) / fmaxf(r, 1.0f);           /* + : the jet comes towards the site */
    for (int k = 1; k < (reach ? 13 : 8); k++) {
        const float path = reach ? SAM_REACH_PATH_KM[k] : SAM_PATH_KM[k];
        if (1000.0f * path * perf + closing * 5.0f * (float)k >= r) return 1;
    }
    return 0;
}

int viper_sam_fire(ViperEnv* e, int s, int tgt) {
    SamState* sm = &e->sams[s];
    MissileState* m = alloc_missile(e);
    if (!m) return 0;
    memset(m, 0, sizeof(*m));
    m->pos = v3add(sm->pos, v3(0, 0, -5.0f)); m->vel = v3(0, 0, -150.0f);
    viper_sam_launch_setup(e, m);
    m->owner = (int8_t)(-s - 1); /* negative owner identifies the command-guidance battery */
    m->target = (int8_t)tgt;
    m->mem = e->jets[tgt].rb.pos; m->mem_vel = e->jets[tgt].rb.vel;
    m->performance_mult = sm->range_mult > 0.0f ? sm->range_mult : 1.0f;
    m->life_mult = m->performance_mult; m->pk_mult = (sm->pk_mult > 0.0f ? sm->pk_mult : 1.0f) * VIPER_UQ_M(e->uq.sam_pk_mult);
    m->type = MSL_SAM; m->active = 1; m->team = 1;
    viper_kc_log(e, KC_LAUNCH, VIPER_KC_SAM_ACTOR + s, tgt, MSL_SAM);
    sm->missiles--; sm->cool = 6.0f;
    e->sam_rew[s] -= VIPER_SAM_LAUNCH_COST;
    return 1;
}

void viper_defenses_step(ViperEnv* e, float dt) {
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        SamState* sm = &e->sams[s];
        if (!sm->alive) continue;
        if (e->sam_external) { viper_sam_external_site(e, s, dt); continue; }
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
        int guiding = 0;                         /* discipline: keep emitting while one of this battery's missiles still flies */
        if (e->sam_doctrine & VIPER_SAM_DISCIPLINE)
            for (int m = 0; m < VIPER_MAX_MISSILES; m++)
                if (e->missiles[m].active && e->missiles[m].type == MSL_SAM && e->missiles[m].owner == -s - 1) guiding = 1;
        if (sm->blink_left <= 0.0f && sm->blink_off > 0.0f && !guiding) {
            sm->state = SAM_RADAR_OFF; sm->timer = sm->blink_off; sm->target = -1; sm->dwell = 0.0f;
            continue;
        }
        int tgt = -1; float br = 45000.0f * (sm->range_mult > 0.0f ? sm->range_mult : 1.0f) * VIPER_UQ_M(e->uq.sam_radar_range_mult);
        int fire_control = 1;                    /* with the radar physics on: does the X-band radar hold the chosen jet? */
        if (viper_rf_on(e, VIPER_RF_RADAR)) {
            /* the nearest jet the fire-control radar sees; failing that, the nearest one only the VHF search radar sees,
             * which starts the dwell early (a cue) but cannot be tracked or fired on */
            fire_control = 0; br = 1.0e30f;
            for (int k = 0; k < e->n_jets; k++) {
                const JetState* j = &e->jets[k];
                if (!j->alive || j->team == 1 || j->agl < 30.0f) continue;
                float r = v3len(v3sub(j->rb.pos, sm->pos));
                int fc = viper_rf_sam_sees(e, sm, k, VIPER_RF_LAMBDA_X);
                if (fc < fire_control || (fc == fire_control && r >= br)) continue;
                if (fc || viper_rf_sam_sees(e, sm, k, VIPER_RF_LAMBDA_VHF)) { fire_control = fc; br = r; tgt = k; }
            }
        } else {
            const int bent = viper_rf_on(e, VIPER_RF_DIFFRACTION);
            for (int k = 0; k < e->n_jets; k++) {
                const JetState* j = &e->jets[k];
                if (!j->alive || j->team == 1 || j->agl < 30.0f) continue;
                float r = v3len(v3sub(j->rb.pos, sm->pos));
                if (r < br && (bent ? viper_sam_sees_over_terrain(e, sm, j->rb.pos)
                                    : viper_los_clear(&e->world, v3add(sm->pos, v3(0, 0, -12.0f)), j->rb.pos))) { br = r; tgt = k; }
            }
        }
        if (tgt < 0) { sm->state = SAM_SEARCH; sm->dwell = 0; sm->target = -1; continue; }
        if (!fire_control && sm->state != SAM_SEARCH) { sm->state = SAM_SEARCH; sm->dwell = 0; }
        sm->target = (int8_t)tgt; sm->dwell += dt;
        if (sm->state == SAM_SEARCH && sm->dwell > 2.0f && fire_control) { sm->state = SAM_TRACK; sm->dwell = 0; }
        else if (sm->state == SAM_TRACK && sm->dwell > 2.0f) { sm->state = SAM_LAUNCH; sm->dwell = 0; }
        else if (sm->state == SAM_LAUNCH && sm->missiles > 0 && sm->cool <= 0.0f && br < viper_sam_launch_range(e) * (sm->range_mult > 0.0f ? sm->range_mult : 1.0f) &&
                 (!(e->sam_doctrine & VIPER_SAM_DISCIPLINE) || viper_sam_in_envelope(e, sm, &e->jets[tgt], br))) {
            viper_sam_fire(e, s, tgt);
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

/* viper_sensors.c - radar cone + Doppler notch + terrain masking, IR/visual, RWR, datalink, entity access. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_rf.h"

#define RADAR_R0     VIPER_RF_R0_JET   /* detection range for 1 m^2 */
#define RADAR_FOV    1.0472f    /* +-60 deg */
#define NOTCH_MS     45.0f
#define IR_RANGE     6000.0f
#define EYE_RANGE    12000.0f

int viper_entity(const ViperEnv* e, int code, int team, Vec3* pos, Vec3* vel, float* rcs, int* kind) {
    if (code < 0) return 0;
    if (code < ENT_SAM0) {
        if (code >= e->n_jets) return 0;
        const JetState* j = &e->jets[code];
        if (!j->alive) return 0;
        *pos = j->rb.pos; *vel = j->rb.vel; *rcs = 4.0f;
        *kind = (j->team == team) ? EK_ALLY_JET : EK_ENEMY_JET;
        return 1;
    }
    if (code < ENT_GROUND0) {
        const SamState* s = &e->sams[code - ENT_SAM0];
        if (!s->alive) return 0;
        *pos = s->pos; *vel = v3(0, 0, 0); *rcs = 0.0f; *kind = EK_SAM; return 1;
    }
    if (code < ENT_TRAFFIC0) {
        const GroundUnit* g = &e->ground[code - ENT_GROUND0];
        if (!g->alive) return 0;
        *pos = g->pos; *vel = v3(0, 0, 0); *rcs = 0.0f;
        *kind = (g->type == GU_FRIENDLY_TROOPS) ? EK_FRIENDLY_GND : EK_HOSTILE_GND; return 1;
    }
    if (code < ENT_MISSILE0) {
        int k = code - ENT_TRAFFIC0;
        if (k >= VIPER_MAX_TRAFFIC || !e->traffic[k].active) return 0;
        *pos = e->traffic[k].rb.pos; *vel = e->traffic[k].rb.vel; *rcs = 8.0f; *kind = EK_TRAFFIC; return 1;
    }
    int m = code - ENT_MISSILE0;
    if (m >= VIPER_MAX_MISSILES || !e->missiles[m].active) return 0;
    const MissileState* ms = &e->missiles[m];
    *pos = ms->pos; *vel = ms->vel; *rcs = 0.1f; *kind = EK_MISSILE; return 1;
}

int viper_radar_sees(const ViperEnv* e, int jet, Vec3 tp, Vec3 tv, float rcs) {
    const JetState* j = &e->jets[jet];
    if (!j->radar_on || rcs <= 0.0f) return 0;
    Vec3 rel = v3sub(tp, j->rb.pos);
    float r = v3len(rel);
    if (r < 1.0f) return 0;
    const int rf = viper_rf_on(e, VIPER_RF_RADAR);
    float rmax = RADAR_R0 * sqrtf(sqrtf(rcs)) * VIPER_UQ_SIDE(e->uq, j->team, radar_range_mult);
    if (!rf && r > rmax) return 0;
    Vec3 b = qrot_inv(j->rb.q, rel);
    if (b.x <= 0.0f) return 0;
    if (fabsf(atan2f(b.y, b.x)) > RADAR_FOV || fabsf(atan2f(-b.z, b.x)) > RADAR_FOV) return 0;
    if (rf)
        return viper_rf_radar_margin_db(e, j->team, j->rb.pos, RADAR_R0 * VIPER_UQ_SIDE(e->uq, j->team, radar_range_mult),
                                        VIPER_RF_LAMBDA_X, tp, tv, rcs) >= 0.0f;
    if (viper_rf_on(e, VIPER_RF_DIFFRACTION)) {              /* the original radar with terrain loss in place of masking */
        const float loss = viper_rf_diffraction_db(&e->world, j->rb.pos, tp, VIPER_RF_LAMBDA_X);
        if (40.0f * log10f(rmax / r) < 2.0f * loss) return 0;
    }
    Vec3 vr = v3sub(tv, j->rb.vel);
    float closure = -v3dot(rel, vr) / r;
    if (fabsf(closure) < NOTCH_MS && -tp.z - viper_ground_height(&e->world, tp.x, tp.y) < 3000.0f) return 0;   /* Doppler notch vs terrain clutter */
    return viper_rf_on(e, VIPER_RF_DIFFRACTION) || viper_los_clear(&e->world, j->rb.pos, tp);
}

/* warning receivers with the radar physics on: one-way reach is VIPER_RF_RWR_FACTOR times the emitter's range against a jet */
static float jet_warning_reach(const ViperEnv* e, const JetState* o) {
    return VIPER_RF_RWR_FACTOR * RADAR_R0 * 1.41421356f /* 4 m^2 */ * VIPER_UQ_SIDE(e->uq, o->team, radar_range_mult);
}
static int rf_jet_heard(const ViperEnv* e, int emitter, int listener) {
    const JetState* o = &e->jets[emitter];
    const Vec3 b = qrot_inv(o->rb.q, v3sub(e->jets[listener].rb.pos, o->rb.pos));
    if (b.x <= 0.0f || fabsf(atan2f(b.y, b.x)) > RADAR_FOV || fabsf(atan2f(-b.z, b.x)) > RADAR_FOV) return 0;
    return viper_rf_hears(e, o->rb.pos, e->jets[listener].rb.pos, jet_warning_reach(e, o), VIPER_RF_LAMBDA_X);
}
static int rf_sam_heard(const ViperEnv* e, const SamState* sm, int listener) {
    const float reach = VIPER_RF_RWR_FACTOR * 45000.0f * (sm->range_mult > 0.0f ? sm->range_mult : 1.0f) *
                        VIPER_UQ_M(e->uq.sam_radar_range_mult);
    return viper_rf_hears(e, v3add(sm->pos, v3(0, 0, -12.0f)), e->jets[listener].rb.pos, reach, VIPER_RF_LAMBDA_X);
}

void viper_sensors_update(ViperEnv* e) {
    memset(e->trk_own, 0, sizeof(e->trk_own));
    e->trk_team[0] = e->trk_team[1] = 0;
    memset(e->rwr, 0, sizeof(e->rwr));

    for (int i = 0; i < e->n_jets; i++) {
        const JetState* j = &e->jets[i];
        if (!j->alive) continue;
        uint64_t m = 0;
        for (int c = 0; c < 64; c++) {
            if (c == i) continue;
            Vec3 p, v; float rcs; int kind;
            if (!viper_entity(e, c, j->team, &p, &v, &rcs, &kind)) continue;
            float r = v3len(v3sub(p, j->rb.pos));
            int seen = 0;
            const float optic = VIPER_UQ_SIDE(e->uq, j->team, ir_range_mult);
            switch (kind) {
            case EK_ENEMY_JET: case EK_TRAFFIC: case EK_MISSILE:
                if (c < e->n_jets && viper_rf_on(e, VIPER_RF_RADAR)) rcs = viper_rf_jet_rcs(&e->jets[c], j->rb.pos);
                seen = viper_radar_sees(e, i, p, v, rcs);
                if (!seen && kind == EK_ENEMY_JET && r < IR_RANGE * optic * viper_rf_optic_factor(e, j->rb.pos, p) &&
                    viper_los_clear_k(&e->world, j->rb.pos, p, VIPER_K_OPTIC)) seen = 1;
                if (kind == EK_MISSILE && e->missiles[c - ENT_MISSILE0].team == j->team) seen = 0;
                break;
            case EK_HOSTILE_GND: case EK_FRIENDLY_GND:
                seen = (r < EYE_RANGE * optic * (e->cas_eye > 0.0f && j->team == 0 ? e->cas_eye : 1.0f) *
                            viper_rf_optic_factor(e, j->rb.pos, p) &&
                        viper_los_clear_k(&e->world, j->rb.pos, p, VIPER_K_OPTIC));
                break;
            default: break;
            }
            if (seen) m |= (1ull << c);
        }
        e->trk_own[i] = m;
        uint64_t fresh = m & ~e->kc_seen[i] & ((1ull << ENT_MISSILE0) - 1);   /* kill chain: first detection of each aircraft / unit */
        e->kc_seen[i] |= fresh;
        for (int c = 0; fresh; c++, fresh >>= 1) if (fresh & 1ull) viper_kc_log(e, KC_DETECT, i, c, -1);
    }
    /* Link-16 style datalink: teammates' tracks arrive 0.2 s (two 10 Hz frames) late; own tracks are current.
       Uncertainty sweeps can drop a jet's whole share for a tick (uq.datalink_drop; no random draw when it is zero). */
    for (int i = 0; i < e->n_jets; i++) {
        if (!e->jets[i].alive) continue;
        if (e->uq.datalink_drop > 0.0f && viper_rndf(e, 0, 1) < e->uq.datalink_drop) continue;
        const int bent = viper_rf_on(e, VIPER_RF_DIFFRACTION);
        if (e->world.los_mode || bent) {  /* the radio needs a path to at least one teammate (no relay aircraft modelled) */
            int mates = 0, heard = 0;
            for (int k = 0; k < e->n_jets && !heard; k++) {
                if (k == i || !e->jets[k].alive || e->jets[k].team != e->jets[i].team) continue;
                mates++;
                heard = bent ? viper_rf_diffraction_db(&e->world, e->jets[i].rb.pos, e->jets[k].rb.pos, VIPER_RF_LAMBDA_L)
                                   <= VIPER_RF_LINK_MARGIN_DB
                             : viper_los_clear(&e->world, e->jets[i].rb.pos, e->jets[k].rb.pos);
            }
            if (mates && !heard) continue;
        }
        e->trk_team[e->jets[i].team & 1] |= e->trk_hist[1][i];
    }
    for (int i = 0; i < VIPER_MAX_JETS; i++) { e->trk_hist[1][i] = e->trk_hist[0][i]; e->trk_hist[0][i] = e->trk_own[i]; }
    /* ESM geolocation of emitting SAMs is shared with the blue datalink (with the radar physics on, a site must be heard
     * by some blue jet) */
    const int rf = viper_rf_on(e, VIPER_RF_RADAR);
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        const SamState* sm = &e->sams[s];
        if (!sm->alive || sm->state == SAM_RADAR_OFF) continue;
        int heard = !rf;
        for (int i = 0; i < e->n_jets && !heard; i++)
            heard = e->jets[i].alive && e->jets[i].team == 0 && rf_sam_heard(e, sm, i);
        if (heard) e->trk_team[0] |= 1ull << (ENT_SAM0 + s);
    }
    for (int i = 0; i < e->n_jets; i++)
        if (e->jets[i].alive && e->jets[i].team == 0) e->trk_own[i] |= e->trk_team[0] & (0x3Full << ENT_SAM0);

    /* RWR */
    for (int i = 0; i < e->n_jets; i++) {
        const JetState* me = &e->jets[i];
        if (!me->alive) continue;
        for (int k = 0; k < e->n_jets; k++) {
            const JetState* o = &e->jets[k];
            if (k == i || !o->alive || o->team == me->team) continue;
            if (rf) {                   /* one way: heard well beyond the emitter's own range, when I am inside its scan */
                if (o->radar_on && rf_jet_heard(e, k, i)) e->rwr[i][k] = (o->target == i) ? 2 : 1;
                else if (viper_rf_on(e, VIPER_RF_JAMMING) && e->rf.jam_erp_w[o->team & 1] > 0.0f &&   /* a jammer gives itself away */
                         viper_rf_hears(e, o->rb.pos, me->rb.pos, jet_warning_reach(e, o), VIPER_RF_LAMBDA_X)) e->rwr[i][k] = 1;
                continue;
            }
            if (!o->radar_on) continue;
            if (viper_radar_sees(e, k, me->rb.pos, me->rb.vel, 4.0f)) e->rwr[i][k] = (o->target == i) ? 2 : 1;
        }
        for (int s = 0; s < VIPER_MAX_SAMS; s++) {
            const SamState* sm = &e->sams[s];
            if (!sm->alive || sm->state == SAM_RADAR_OFF || me->team == 1) continue;
            float r = v3len(v3sub(sm->pos, me->rb.pos));
            if (rf ? !rf_sam_heard(e, sm, i) : r > 70000.0f) continue;
            int st = 1;
            if (sm->target == i) st = (sm->state == SAM_LAUNCH) ? 3 : (sm->state == SAM_TRACK ? 2 : 1);
            e->rwr[i][ENT_SAM0 + s] = (uint8_t)st;
        }
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
            const MissileState* ms = &e->missiles[m];
            if (ms->active && ms->team != me->team && ms->target == i) e->rwr[i][ENT_MISSILE0 + m] = 3;
        }
    }
}

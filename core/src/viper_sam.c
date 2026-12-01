/* viper_sam.c - ground-defence sites as agents (see viper_sam.h).  Pure functions of the env state apart from the executor,
 * which applies a site's held action; no random draws except those of a missile launch's later flight.  Compiled for the CPU
 * and, through gen_device_src.py, for CUDA. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_rf.h"
#include "viper_sam.h"
#if !defined(__CUDACC__)
#include "viper_nn.h"
#endif

#define SAM_HEAR_M   90000.0f        /* a silent site still hears a transmitting jet within this (bearing only) */
#define SAM_MAX_AIR  (VIPER_SAM_SLOT_ARM - VIPER_SAM_SLOT_AIR)

static float sclip(float x) { return vclampf(x, -1.0f, 1.0f); }
static Vec3 site_radar(const SamState* sm) { return v3add(sm->pos, v3(0, 0, -12.0f)); }
static float site_mult(const SamState* sm) { return sm->range_mult > 0.0f ? sm->range_mult : 1.0f; }

void viper_sam_reset_actions(ViperEnv* e) {
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        int32_t* a = &e->sam_act[s * VIPER_SAM_BRANCHES];
        a[SA_TGT] = VIPER_NONE_SLOT; a[SA_RADAR] = SAMR_SEARCH; a[SA_LAUNCH] = 0; a[SA_SHUT] = 0;
    }
}

void viper_sam_set_action(ViperEnv* e, int s, const int32_t* act) {
    for (int b = 0; b < VIPER_SAM_BRANCHES; b++) e->sam_act[s * VIPER_SAM_BRANCHES + b] = act[b];
}

/* detection as the scripted sites do it: the radar equation when the radar physics are on, else range and terrain */
int viper_sam_detects(const ViperEnv* e, int s, int k) {
    const SamState* sm = &e->sams[s];
    if (!sm->alive || k < 0 || k >= e->n_jets) return 0;
    const JetState* j = &e->jets[k];
    if (!j->alive || j->team == 1 || j->agl < 30.0f) return 0;
    if (viper_rf_on(e, VIPER_RF_RADAR)) {
        if (viper_rf_sam_sees(e, sm, k, VIPER_RF_LAMBDA_X)) return 2;
        return viper_rf_sam_sees(e, sm, k, VIPER_RF_LAMBDA_VHF) ? 1 : 0;
    }
    const float reach = 45000.0f * site_mult(sm) * VIPER_UQ_M(e->uq.sam_radar_range_mult);
    if (v3len(v3sub(j->rb.pos, sm->pos)) >= reach) return 0;
    if (viper_rf_on(e, VIPER_RF_DIFFRACTION)) return viper_sam_sees_over_terrain(e, sm, j->rb.pos) ? 2 : 0;
    return viper_los_clear(&e->world, site_radar(sm), j->rb.pos) ? 2 : 0;
}

int viper_sam_optical(const ViperEnv* e, int s, int k) {
    const SamState* sm = &e->sams[s];
    if (e->sam_eo_m <= 0.0f || !sm->alive || k < 0 || k >= e->n_jets) return 0;
    const JetState* j = &e->jets[k];
    if (!j->alive || j->team == 1 || v3len(v3sub(j->rb.pos, sm->pos)) >= e->sam_eo_m) return 0;
    if (viper_rf_on(e, VIPER_RF_CLOUD) &&
        -2.0f * logf(fmaxf(viper_rf_optic_factor(e, site_radar(sm), j->rb.pos), 1.0e-30f)) > VIPER_RF_IR_LOSS) return 0;
    return viper_los_clear(&e->world, site_radar(sm), j->rb.pos);
}

/* an anti-radiation missile guiding on site s that the site knows about (the scripted sites' rule); returns the missile
 * index or -1, the nearest first, skipping `skip` */
static int inbound_arm(const ViperEnv* e, int s, int skip) {
    int best = -1; float bd = 30000.0f;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (m == skip || !ms->active || ms->type != MSL_HARM || ms->target != ENT_SAM0 + s || ms->age <= 1.0f) continue;
        const float d = v3len(v3sub(ms->pos, e->sams[s].pos));
        if (d < bd) { bd = d; best = m; }
    }
    return best;
}

static int own_in_flight(const ViperEnv* e, int s, int target) {
    int n = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (ms->active && ms->type == MSL_SAM && ms->owner == -s - 1 && (target < 0 || ms->target == target)) n++;
    }
    return n;
}

static int in_launch_range(const ViperEnv* e, const SamState* sm, int k) {
    return v3len(v3sub(e->jets[k].rb.pos, sm->pos)) <= viper_sam_launch_range(e) * site_mult(sm);
}

void viper_sam_external_site(ViperEnv* e, int s, float dt) {
    SamState* sm = &e->sams[s];
    int32_t* a = &e->sam_act[s * VIPER_SAM_BRANCHES];
    if (sm->cool > 0.0f) sm->cool -= dt;
    sm->emit_age = sm->state != SAM_RADAR_OFF ? 0.0f : sm->emit_age + dt;
    if (a[SA_SHUT] > 0) {                                      /* shut down for 5, 10 or 20 s (used up) */
        sm->state = SAM_RADAR_OFF; sm->timer = a[SA_SHUT] == 1 ? 5.0f : (a[SA_SHUT] == 2 ? 10.0f : 20.0f);
        sm->target = -1; sm->dwell = 0.0f; a[SA_SHUT] = 0;
        return;
    }
    if (sm->state == SAM_RADAR_OFF && sm->timer > 0.0f) { sm->timer -= dt; return; }      /* still shut down */
    const int mode = a[SA_RADAR];
    if (mode == SAMR_OFF) { sm->state = SAM_RADAR_OFF; sm->timer = 0.0f; sm->target = -1; sm->dwell = 0.0f; return; }
    if (sm->state == SAM_RADAR_OFF) { sm->state = SAM_SEARCH; sm->dwell = 0.0f; sm->target = -1; sm->blink_left = sm->blink_on; }
    sm->blink_left -= dt;
    const int k = a[SA_TGT] >= 0 && a[SA_TGT] < SAM_MAX_AIR ? a[SA_TGT] : -1;
    const int seen = k >= 0 ? viper_sam_detects(e, s, k) : 0;
    if (!seen) { sm->state = SAM_SEARCH; sm->dwell = 0.0f; sm->target = -1; return; }
    if (sm->target != k) { sm->target = (int8_t)k; sm->dwell = 0.0f; sm->state = SAM_SEARCH; }
    sm->dwell += dt;
    if (mode != SAMR_TRACK || seen < 2) { sm->state = SAM_SEARCH; return; }      /* cued: acquisition time builds */
    if (sm->state == SAM_SEARCH && sm->dwell > 2.0f) { sm->state = SAM_TRACK; sm->dwell = 0.0f; }
    else if (sm->state == SAM_TRACK && sm->dwell > 2.0f) { sm->state = SAM_LAUNCH; sm->dwell = 0.0f; }
    if (a[SA_LAUNCH] == 1 && sm->state == SAM_LAUNCH && sm->missiles > 0 && sm->cool <= 0.0f && in_launch_range(e, sm, k) &&
        viper_sam_fire(e, s, k)) a[SA_LAUNCH] = 0;
}

static void rel_features(const SamState* sm, Vec3 pos, Vec3 vel, float* f) {
    const Vec3 d = v3sub(pos, sm->pos);
    const float r = v3len(d) + 1.0f, flat = sqrtf(d.x * d.x + d.y * d.y);
    const float brg = atan2f(d.y, d.x), hdg = atan2f(vel.y, vel.x) - brg;
    f[9] = sclip(r / 80000.0f); f[10] = sinf(brg); f[11] = cosf(brg); f[12] = sclip(atan2f(-d.z, flat) * 0.63662f);
    f[13] = sclip(-pos.z / 15000.0f); f[14] = sclip(-v3dot(vel, d) / r / 600.0f); f[15] = sclip(v3len(vel) / 600.0f);
    f[16] = sinf(hdg); f[17] = cosf(hdg);
}

void viper_sam_write_obs(const ViperEnv* e, int s, float* obs, unsigned char* mask) {
    memset(obs, 0, sizeof(float) * VIPER_SAM_OBS_DIM);
    memset(mask, 0, VIPER_SAM_MASK_DIM);
    mask[VIPER_SAM_VM_TGT + VIPER_NONE_SLOT] = 1;
    for (int t = 0; t < VIPER_SAM_N_TGT; t++) mask[VIPER_SAM_VM_LAUNCH + t * VIPER_SAM_N_LAUNCH] = 1;      /* holding is always legal */
    mask[VIPER_SAM_VM_RADAR + SAMR_OFF] = 1;
    mask[VIPER_SAM_VM_SHUT] = 1;
    if (s < 0 || s >= VIPER_MAX_SAMS || !e->sams[s].alive) return;      /* a dead site: no target, off */
    for (int b = 0; b < VIPER_SAM_N_RADAR; b++) mask[VIPER_SAM_VM_RADAR + b] = 1;
    for (int b = 0; b < VIPER_SAM_N_SHUT; b++) mask[VIPER_SAM_VM_SHUT + b] = 1;
    const SamState* sm = &e->sams[s];
    const int32_t* a = &e->sam_act[s * VIPER_SAM_BRANCHES];
    const int radiating = sm->state != SAM_RADAR_OFF;
    float* o = obs;
    o[sm->state] = 1.0f; o[4] = sm->missiles / 8.0f; o[5] = vclampf(sm->cool, 0.0f, 6.0f) / 6.0f; o[6] = fminf(sm->dwell, 4.0f) / 4.0f;
    o[7] = fminf(sm->emit_age, 10.0f) / 10.0f; o[8] = radiating ? 0.0f : sclip(fmaxf(sm->timer, 0.0f) / 20.0f);
    o[9] = sclip(sm->blink_left / 22.0f); o[10] = sm->blink_off / 14.0f; o[11] = sm->blink_on / 22.0f;
    o[12] = sclip(own_in_flight(e, s, -1) / 4.0f); o[13] = 3.0f * (site_mult(sm) - 1.0f);
    o[14] = 3.0f * ((sm->pk_mult > 0.0f ? sm->pk_mult : 1.0f) - 1.0f); o[15] = viper_sam_launch_range(e) * site_mult(sm) / 40000.0f;
    o[16] = (e->sam_doctrine & VIPER_SAM_REACH) ? 1.0f : 0.0f; o[17] = (e->sam_doctrine & VIPER_SAM_COAST) ? 1.0f : 0.0f;
    o[18] = (e->sam_doctrine & VIPER_SAM_HANDOFF) ? 1.0f : 0.0f; o[19] = viper_rf_on(e, VIPER_RF_RADAR) ? 1.0f : 0.0f;
    int allies = 0, loud = 0;
    for (int q = 0; q < VIPER_MAX_SAMS; q++)
        if (q != s && e->sams[q].alive) { allies++; loud += e->sams[q].state != SAM_RADAR_OFF; }
    o[21] = allies / 5.0f; o[22] = loud / 5.0f; o[23] = sclip(e->time_s / 300.0f);
    if (a[SA_RADAR] >= 0 && a[SA_RADAR] < VIPER_SAM_N_RADAR) o[24 + a[SA_RADAR]] = 1.0f;
    o[27] = a[SA_LAUNCH] ? 1.0f : 0.0f;
    const int arm = inbound_arm(e, s, -1);
    o[28] = arm >= 0 ? 1.0f : 0.0f; o[29] = 1.0f;
    if (arm >= 0)
        o[29] = sclip(v3len(v3sub(e->missiles[arm].pos, sm->pos)) / fmaxf(v3len(e->missiles[arm].vel), 50.0f) / 30.0f);
    o[30] = 1.0f;                                             /* alive */
    o[31] = sclip(e->sam_eo_m / 40000.0f);

    /* aircraft: slot = jet index.  Own radar, a networked site's track or the optical tracker give the position; failing all
     * three, only a bearing from the jet's own transmissions */
    for (int k = 0; k < e->n_jets && k < SAM_MAX_AIR; k++) {
        const JetState* j = &e->jets[k];
        if (!j->alive || j->team == 1) continue;
        const int own = radiating ? viper_sam_detects(e, s, k) : 0;
        int net = 0;
        for (int q = 0; q < VIPER_MAX_SAMS && !net; q++)
            if (q != s && e->sams[q].alive && e->sams[q].state != SAM_RADAR_OFF) net = viper_sam_detects(e, q, k) > 0;
        const float r = v3len(v3sub(j->rb.pos, sm->pos));
        const int eo = viper_sam_optical(e, s, k), placed = own || net || eo;
        int heard = 0;
        if (!placed && j->radar_on && r <= SAM_HEAR_M)
            heard = viper_rf_on(e, VIPER_RF_RADAR) ? viper_rf_hears(e, j->rb.pos, site_radar(sm), SAM_HEAR_M, VIPER_RF_LAMBDA_X)
                                                    : viper_los_clear(&e->world, site_radar(sm), j->rb.pos);
        if (!placed && !heard) continue;
        float* f = obs + VIPER_SAM_OWN_DIM + (VIPER_SAM_SLOT_AIR + k) * VIPER_SAM_ENT_DIM;
        f[0] = 1.0f; f[1 + SAMT_AIRCRAFT] = 1.0f;
        if (heard) {                                          /* a bearing and nothing else */
            const float brg = atan2f(j->rb.pos.y - sm->pos.y, j->rb.pos.x - sm->pos.x);
            f[10] = sinf(brg); f[11] = cosf(brg); f[21] = 1.0f;
            if (viper_rf_on(e, VIPER_RF_JAMMING) && e->rf.jam_erp_w[0] > 0.0f) o[20] = 1.0f;
            continue;
        }
        rel_features(sm, j->rb.pos, j->rb.vel, f);
        f[18] = own == 2 ? 1.0f : 0.0f; f[19] = own == 1 ? 1.0f : 0.0f; f[20] = !own && net ? 1.0f : 0.0f; f[30] = eo ? 1.0f : 0.0f;
        f[22] = in_launch_range(e, sm, k) ? 1.0f : 0.0f; f[23] = viper_sam_in_envelope(e, sm, j, r) ? 1.0f : 0.0f;
        f[24] = radiating && sm->target == k ? 1.0f : 0.0f; f[25] = sclip(own_in_flight(e, s, k) / 4.0f);
        mask[VIPER_SAM_VM_TGT + VIPER_SAM_SLOT_AIR + k] = 1;
        /* a launch can be ordered on the jet being tracked: it goes as soon as the site is ready within the decision */
        if (sm->state >= SAM_TRACK && sm->target == k && sm->missiles > 0 && sm->cool <= 1.0f && f[22] > 0.5f)
            mask[VIPER_SAM_VM_LAUNCH + (VIPER_SAM_SLOT_AIR + k) * VIPER_SAM_N_LAUNCH + 1] = 1;
    }
    int skip = -1;
    for (int n = 0; n < VIPER_SAM_SLOT_ALLY - VIPER_SAM_SLOT_ARM; n++) {
        const int m = inbound_arm(e, s, skip);
        if (m < 0) break;
        const MissileState* ms = &e->missiles[m];
        float* f = obs + VIPER_SAM_OWN_DIM + (VIPER_SAM_SLOT_ARM + n) * VIPER_SAM_ENT_DIM;
        f[0] = 1.0f; f[1 + SAMT_ARM] = 1.0f; rel_features(sm, ms->pos, ms->vel, f);
        f[26] = sclip(v3len(v3sub(ms->pos, sm->pos)) / fmaxf(v3len(ms->vel), 50.0f) / 60.0f);
        skip = m;
    }
    int slot = VIPER_SAM_SLOT_ALLY;
    for (int q = 0; q < VIPER_MAX_SAMS && slot < VIPER_SAM_SLOT_OWN; q++) {
        const SamState* al = &e->sams[q];
        if (q == s || !al->alive) continue;
        float* f = obs + VIPER_SAM_OWN_DIM + slot++ * VIPER_SAM_ENT_DIM;
        f[0] = 1.0f; f[1 + SAMT_ALLY] = 1.0f; rel_features(sm, al->pos, v3(0, 0, 0), f);
        f[27] = al->state / 3.0f; f[28] = al->missiles / 8.0f;
        f[29] = al->state != SAM_RADAR_OFF && al->target >= 0 ? (al->target + 1) / 9.0f : 0.0f;
    }
    slot = VIPER_SAM_SLOT_OWN;
    for (int m = 0; m < VIPER_MAX_MISSILES && slot < VIPER_SAM_SLOTS; m++) {
        const MissileState* ms = &e->missiles[m];
        if (!ms->active || ms->type != MSL_SAM || ms->owner != -s - 1) continue;
        float* f = obs + VIPER_SAM_OWN_DIM + slot++ * VIPER_SAM_ENT_DIM;
        f[0] = 1.0f; f[1 + SAMT_INTERCEPTOR] = 1.0f; rel_features(sm, ms->pos, ms->vel, f);
        f[27] = sclip(ms->age / 60.0f); f[28] = ms->target >= 0 ? 1.0f : 0.0f; f[29] = ms->coast_t > 0.0f ? 1.0f : 0.0f;
    }
}

/* The original site logic (viper_weapons.c) said in actions: shut down for an inbound anti-radiation missile and for its
 * scheduled blink (held back, with VIPER_SAM_DISCIPLINE, while a missile of its own flies), otherwise take the nearest jet
 * fire control holds (failing that one the search radar holds), track it and fire when ready (with the discipline bit only
 * inside the kinematic envelope). */
void viper_sam_script_action(const ViperEnv* e, int s, int32_t* act) {
    act[SA_TGT] = VIPER_NONE_SLOT; act[SA_RADAR] = SAMR_SEARCH; act[SA_LAUNCH] = 0; act[SA_SHUT] = 0;
    if (s < 0 || s >= VIPER_MAX_SAMS || !e->sams[s].alive) { act[SA_RADAR] = SAMR_OFF; return; }
    const SamState* sm = &e->sams[s];
    if (inbound_arm(e, s, -1) >= 0) {
        act[SA_RADAR] = SAMR_OFF;
        if (sm->state != SAM_RADAR_OFF) act[SA_SHUT] = fmaxf(8.0f, sm->blink_off) <= 15.0f ? 2 : 3;
        return;
    }
    if (sm->state == SAM_RADAR_OFF) return;      /* shut down, or turn on first: a silent radar holds nothing */
    const int guiding = (e->sam_doctrine & VIPER_SAM_DISCIPLINE) && own_in_flight(e, s, -1) > 0;
    if (sm->blink_left <= 0.0f && sm->blink_off > 0.0f && !guiding) {
        act[SA_RADAR] = SAMR_OFF; act[SA_SHUT] = sm->blink_off <= 7.5f ? 1 : (sm->blink_off <= 15.0f ? 2 : 3);
        return;
    }
    int tgt = -1, held = 0; float br = 1.0e30f;
    for (int k = 0; k < e->n_jets && k < SAM_MAX_AIR; k++) {
        const int seen = viper_sam_detects(e, s, k);
        if (!seen) continue;
        const float r = v3len(v3sub(e->jets[k].rb.pos, sm->pos));
        if (seen < held || (seen == held && r >= br)) continue;
        tgt = k; held = seen; br = r;
    }
    if (tgt < 0) return;
    act[SA_TGT] = VIPER_SAM_SLOT_AIR + tgt; act[SA_RADAR] = held == 2 ? SAMR_TRACK : SAMR_SEARCH;
    if (sm->state >= SAM_TRACK && sm->target == tgt && sm->missiles > 0 && sm->cool <= 1.0f && in_launch_range(e, sm, tgt) &&
        (!(e->sam_doctrine & VIPER_SAM_DISCIPLINE) || viper_sam_in_envelope(e, sm, &e->jets[tgt], br))) act[SA_LAUNCH] = 1;
}                                                       /* the launch conditions are the mask's: the action is always legal */

#if !defined(__CUDACC__)
int viper_sam_think(ViperEnv* e, const struct ViperNN* nn, float* h) {
    if (!viper_nn_is_sam(nn)) return 0;
    const int H = viper_nn_hidden(nn);
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        if (!e->sams[s].alive) continue;
        float obs[VIPER_SAM_OBS_DIM]; unsigned char mask[VIPER_SAM_MASK_DIM]; int32_t act[VIPER_ACT_BRANCHES];
        viper_sam_write_obs(e, s, obs, mask);
        viper_nn_step(nn, obs, mask, h + s * H, 0, act);
        viper_sam_set_action(e, s, act);
    }
    return 1;
}
#endif

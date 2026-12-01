/* viper_env.c - step / reset orchestration, the v2 observation, masks, privileged critic state and the unified reward.
 * Rates: 100 Hz physics + FLCS + FPEC tracker, 10 Hz FCC + FPEC guidance, brain every e->substeps physics ticks.
 * Zero heap allocation anywhere in step/reset. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_sam.h"
#include "viper_fpec.h"
#include "viper_fcc.h"
#if !defined(__CUDACC__)
#include "viper_mouseaim.h"
#endif

#define DEG2RAD 0.017453293f
#define PI_F    3.14159265f

/* ------------------------------------------------------------------ helpers */
static float lg_range(float r) { return vclampf(log10f(1.0f + r) / 2.5f - 1.0f, -1.0f, 1.0f); }   /* legacy obs: 0..~316 km */
static float smooth_abs(float x) { return sqrtf(x * x + 0.01f) - 0.1f; }
static float specific_energy(const JetState* j) { return -j->rb.pos.z + j->V * j->V / (2.0f * VIPER_G0); }
static float clip1(float x) { return vclampf(x, -1.0f, 1.0f); }
static int brain_substeps(const ViperEnv* e) { return e->substeps ? e->substeps : 20; }

/* the ground-defence operator interface: its own hash, so its brains and the pilot's cannot be loaded as each other */
uint32_t viper_sam_schema_hash(void) {
    const uint32_t v[] = { 0x53414Du, VIPER_SAM_IFACE_VERSION, VIPER_SAM_OWN_DIM, VIPER_SAM_ENT_DIM, VIPER_SAM_SLOTS, VIPER_SAM_N_TGT,
                           VIPER_SAM_N_RADAR, VIPER_SAM_N_LAUNCH, VIPER_SAM_N_SHUT, VIPER_SAM_MASK_DIM, VIPER_SAM_SLOT_ARM,
                           VIPER_SAM_SLOT_ALLY, VIPER_SAM_SLOT_OWN };
    uint32_t h = 2166136261u;
    for (unsigned i = 0; i < sizeof(v) / sizeof(v[0]); i++) { h ^= v[i]; h *= 16777619u; }
    return h;
}

uint32_t viper_schema_hash(void) {
    const uint32_t v[] = {
        VIPER_IFACE_VERSION, VIPER_ACT_BRANCHES, VIPER_N_TGT, VIPER_N_WPN, VIPER_N_REF, VIPER_N_DAZ, VIPER_N_DEL, VIPER_N_GFRAC,
        VIPER_N_SPEED, VIPER_N_FLOOR, VIPER_N_CM, VIPER_N_RADAR, VIPER_N_COMMIT, VIPER_MASK_DIM, V2_OWN_DIM, V2_ENT_DIM,
        VIPER_N_SLOTS, VIPER_PRIV_DIM, VIPER_AUX_DIM, O_KEAS, O_GRAV, O_ES, O_FPV, O_FAN, O_INV, O_FIRE, O_RADAR, O_ROE, O_ATC,
        O_ILSV, O_WPSIN, O_NONEWPN, O_NONEREF, O_PREV_REF, O_PMASK_SPD, O_RIPPLE, E_TYPE, E_LOS, E_SRC, E_EMODE, E_PK_AAM, E_RN,
        E_CCIPA, E_TTI, E_NOTCHL, E_CRANKL, E_WPNMASK, E_REFMASK,
        /* pinned deviations: observation size, deflection-frame handedness, navigation lead limit */
        V2_OBS_DIM, (uint32_t)(VIPER_DEFL_RIGHT_SIGN + 1), VIPER_NAV_LEAD_LIMIT_DEG };   /* the extension has its own version */
    uint32_t h = 2166136261u;
    for (unsigned i = 0; i < sizeof(v) / sizeof(v[0]); i++) { h ^= v[i]; h *= 16777619u; }
    return h;
}

/* ------------------------------------------------------------------ legacy observation latches (Ablation 1a) */
static int sead_site(const ViperEnv* e, int i) {
    const JetState* j = &e->jets[i];
    int best = -1, best_free = 0; float bd = 1e12f;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        if (!e->sams[s].alive) continue;
        int busy = 0;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++)
            if (e->missiles[m].active && e->missiles[m].type == MSL_HARM && e->missiles[m].owner == i && e->missiles[m].target == ENT_SAM0 + s) busy = 1;
        float d = v3len(v3sub(e->sams[s].pos, j->rb.pos));
        if (best < 0 || (!busy && !best_free) || (!busy == best_free && d < bd)) { best = s; best_free = !busy; bd = d; }
    }
    return best;
}

static void legacy_latches(ViperEnv* e, int i) {
    AgentState* a = &e->agent[i]; const JetState* j = &e->jets[i];
    int s = sead_site(e, i);
    if (s < 0) a->cycle = 0;
    else {
        float dx = e->sams[s].pos.x - j->rb.pos.x, dy = e->sams[s].pos.y - j->rb.pos.y, d = sqrtf(dx * dx + dy * dy);
        if (!a->cycle && d < 14000.0f) a->cycle = 1;
        else if (a->cycle && d > 30000.0f) a->cycle = 0;
    }
    int launch_m = -1, lock_jet = -1;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (e->rwr[i][ENT_MISSILE0 + m] == 3 && ms->active && ms->team != j->team && ms->target == i) { launch_m = m; break; }
    }
    if (launch_m < 0)
        for (int k = 0; k < e->n_jets; k++)
            if (k != i && e->jets[k].alive && e->jets[k].team != j->team && e->rwr[i][k] == 2) { lock_jet = k; break; }
    if ((launch_m >= 0 || lock_jet >= 0) && !j->wow && j->gear_pos < 0.5f) {
        if (a->evade_dir == 0) {
            Vec3 threat = launch_m >= 0 ? e->missiles[launch_m].pos : e->jets[lock_jet].rb.pos;
            Vec3 rel = qrot_inv(j->rb.q, v3sub(threat, j->rb.pos));
            if (fabsf(rel.y) > 25.0f) a->evade_dir = (rel.y > 0.0f) ? -1 : 1;
            else a->evade_dir = ((i + (launch_m >= 0 ? launch_m : lock_jet)) & 1) ? 1 : -1;
        }
    } else a->evade_dir = 0;
}

/* ------------------------------------------------------------------ legacy observation (289 floats) */
typedef struct { float score; int code; int kind; Vec3 p, v; } Cand;

static void write_obs_legacy(ViperEnv* e, int i, float* o) {
    const JetState* j = &e->jets[i];
    AgentState* a = &e->agent[i];
    memset(o, 0, sizeof(float) * VL_BASE_DIM);
    for (int s = 0; s < 16; s++) a->ent[s] = ENT_NONE;
    if (!j->alive && j->crash_reason == 0) return;
    float h = -j->rb.pos.z;
    float vh = -j->rb.vel.z;
    float E = specific_energy(j);
    float Edot = (E - a->E_prev) / (VIPER_PHYS_DT * (float)brain_substeps(e)); a->E_prev = E;
    float* p = o;
    p[0] = clip1(h / 10000.0f);
    p[1] = clip1(j->agl / 5000.0f);
    p[2] = clip1(j->mach / 2.0f);
    p[3] = clip1(j->V / 600.0f);
    p[4] = sinf(j->pitch); p[5] = cosf(j->pitch); p[6] = sinf(j->roll); p[7] = cosf(j->roll);
    p[8] = clip1(j->alpha / 0.6f);
    p[9] = clip1(j->beta / 0.35f);
    p[10] = clip1(j->rb.omega.x / 4.0f);
    p[11] = clip1(j->rb.omega.y / 2.0f);
    p[12] = clip1(j->rb.omega.z / 1.5f);
    p[13] = clip1(j->nz / 9.0f);
    p[14] = clip1(Edot / 100.0f);
    p[15] = clip1(j->fuel_kg / F16_FUEL_INIT * 2.0f - 1.0f);
    p[16] = clip1(j->gun_rounds / 511.0f * 2.0f - 1.0f);
    p[17] = j->gear_pos * 2.0f - 1.0f;
    p[18] = j->wow ? 1.0f : -1.0f;
    p[19] = j->radar_on ? 1.0f : -1.0f;
    p[20] = j->power * 2.0f - 1.0f;
    p[21] = j->ab * 2.0f - 1.0f;
    p[22] = clip1(vh / 150.0f);
    p[23] = (a->intent.mode == MODE_TAKEOFF_TRANSIT || a->intent.mode == MODE_LAND) ? clip1(j->gs / 600.0f) : clip1(vh / 10.0f);
    p[24] = sinf(j->yaw); p[25] = cosf(j->yaw);
    p[26] = vclampf(j->n_amraam / 4.0f, 0, 1);
    p[27] = vclampf(j->n_aim9 / 2.0f, 0, 1);
    p[28] = vclampf(j->n_harm / 3.0f, 0, 1);
    p[29] = vclampf(j->n_bomb / 4.0f, 0, 1);
    p[30] = clip1(j->health * 2.0f - 1.0f);

    float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
    Vec3 to_thr = v3sub(e->runway.threshold, j->rb.pos);
    Vec3 tb = qrot_inv(j->rb.q, to_thr);
    float rr = v3len(to_thr);
    float gsdev = 0.0f;
    if (al < 300.0f) gsdev = clip1((atan2f(hh, 300.0f - al) / DEG2RAD - 3.0f) / 5.0f);
    p[31] = lg_range(rr);
    p[32] = rr > 1.0f ? sinf(atan2f(tb.y, tb.x)) : 0.0f;
    p[33] = rr > 1.0f ? cosf(atan2f(tb.y, tb.x)) : 1.0f;
    p[34] = gsdev;
    p[35] = clip1(cr / 200.0f);
    p[36] = sinf(j->yaw - e->runway.heading);
    if (a->atc < 7) p[37 + a->atc] = 1.0f;
    if (a->intent.mode == MODE_CAS) {
        float dx = a->intent.wp.x - j->rb.pos.x, dy = a->intent.wp.y - j->rb.pos.y;
        float dg = sqrtf(dx * dx + dy * dy);
        float rb = 0.946f * j->gs * sqrtf(2.0f * fmaxf(j->agl, 0.0f) / VIPER_G0) + 130.0f;
        p[34] = clip1((dg - rb) / 350.0f);
        Vec3 wbody = qrot_inv(j->rb.q, v3sub(a->intent.wp, j->rb.pos));
        p[35] = clip1(wbody.y / 500.0f);
    }
    float glide_angle_deg = atan2f(hh, fmaxf(300.0f - al, 50.0f)) / DEG2RAD;
    float glide_error_deg = glide_angle_deg - 3.0f;
    float heading_error = atan2f(sinf(j->yaw - e->runway.heading), cosf(j->yaw - e->runway.heading));
    p[44] = tanhf(j->agl / 50.0f);
    p[45] = tanhf(vh / 10.0f);
    p[46] = tanhf(cr / 50.0f);
    p[47] = tanhf(glide_error_deg / 3.0f);
    p[48] = tanhf(heading_error / 0.2f);
    if (a->intent.mode == MODE_SEAD) {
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
        p[34] = a->cycle ? 1.0f : 0.0f;
        p[35] = (float)a->evade_dir;
    }

    float* q = o + VL_OWN_DIM;
    const CommanderIntent* in = &a->intent;
    if (in->mode < MODE_N) q[in->mode] = 1.0f;
    Vec3 wpv = v3sub(in->wp, j->rb.pos);
    if (in->mode == MODE_LAND) wpv = v3sub(v3(300.0f, 0, 0), j->rb.pos);
    Vec3 wb = qrot_inv(j->rb.q, wpv);
    float wr = v3len(wpv);
    q[7] = lg_range(wr);
    q[8] = atan2f(wb.y, wb.x) / PI_F;
    q[9] = atan2f(-wb.z, sqrtf(wb.x * wb.x + wb.y * wb.y)) / (0.5f * PI_F);
    q[10] = (in->mode == MODE_TAKEOFF_TRANSIT || in->mode == MODE_LAND) ? clip1(in->des_alt / 10000.0f) : clip1((in->des_alt - h) / 500.0f);
    q[11] = clip1((in->des_speed - j->V) / 60.0f);
    q[12] = in->roe ? 1.0f : -1.0f;
    q[13] = in->aggr * 2.0f - 1.0f;
    q[14] = in->override_ok ? 1.0f : -1.0f;
    q[15] = (float)e->tick / (float)e->max_ticks * 2.0f - 1.0f;

    Cand best[VIPER_N_SLOTS]; int nb = 0;
    uint64_t seen = e->trk_own[i] | e->trk_team[j->team & 1];
    for (int c = 0; c < 64; c++) {
        if (c == i) continue;
        Vec3 ep, ev; float rcs; int kind;
        if (!viper_entity(e, c, j->team, &ep, &ev, &rcs, &kind)) continue;
        int vis = (int)((seen >> c) & 1);
        if (kind == EK_ALLY_JET) vis = 1;
        if (kind == EK_SAM && j->team == 0) vis = 1;
        if (kind == EK_MISSILE && e->rwr[i][c] == 3) vis = 1;
        if (kind == EK_MISSILE && e->missiles[c - ENT_MISSILE0].team == j->team) vis = 1;
        if (kind == EK_FRIENDLY_GND && !vis) vis = (v3len(v3sub(ep, j->rb.pos)) < 12000.0f);
        if (!vis) continue;
        float r = v3len(v3sub(ep, j->rb.pos));
        float w = 1.0f;
        if (kind == EK_MISSILE) w = (e->rwr[i][c] == 3) ? 10.0f : 1.5f;
        else if (kind == EK_ENEMY_JET || kind == EK_SAM) w = 2.0f;
        Cand cd; cd.score = r / w; cd.code = c; cd.kind = kind; cd.p = ep; cd.v = ev;
        if (nb < VIPER_N_SLOTS) { best[nb++] = cd; }
        else {
            int worst = 0;
            for (int k = 1; k < nb; k++) if (best[k].score > best[worst].score) worst = k;
            if (cd.score < best[worst].score) best[worst] = cd;
        }
    }
    for (int s = 0; s < nb; s++) {
        int k = s;
        while (k > 0 && best[k].score < best[k - 1].score) { Cand t = best[k]; best[k] = best[k - 1]; best[k - 1] = t; k--; }
    }
    float* sl = o + VL_OWN_DIM + VL_INTENT_DIM;
    for (int s = 0; s < nb; s++) {
        const Cand* cd = &best[s];
        float* f = sl + s * VL_SLOT_DIM;
        Vec3 rel = v3sub(cd->p, j->rb.pos);
        float r = v3len(rel) + 1e-3f;
        Vec3 ub = qrot_inv(j->rb.q, v3scale(rel, 1.0f / r));
        Vec3 vrel = v3sub(cd->v, j->rb.vel);
        float closure = -v3dot(rel, vrel) / r;
        float spd = v3len(cd->v);
        float aspect = 0.0f;
        if (spd > 5.0f) aspect = acosf(clip1(-v3dot(v3scale(cd->v, 1.0f / spd), v3scale(rel, 1.0f / r)) * -1.0f)) / PI_F;
        a->ent[s] = (int8_t)cd->code;
        f[0] = 1.0f;
        f[1] = ((float)cd->kind - 4.0f) / 3.0f;
        f[2] = ub.x; f[3] = ub.y; f[4] = ub.z;
        f[5] = lg_range(r);
        f[6] = clip1(closure / 1000.0f);
        f[7] = aspect * 2.0f - 1.0f;
        f[8] = e->rwr[i][cd->code] / 3.0f;
        int inwez = 0;
        if (cd->kind == EK_ENEMY_JET) {
            float off = acosf(clip1(ub.x));
            inwez = (j->n_amraam > 0 && r < 40000.0f && off < 0.8f) || (j->n_aim9 > 0 && r < 8000.0f && off < 0.9f) ||
                    (j->gun_rounds >= 10 && r < 900.0f && off < 0.05f);
        } else if (cd->kind == EK_SAM) inwez = (j->n_harm > 0 && r < 90000.0f);
        else if (cd->kind == EK_HOSTILE_GND) inwez = (j->n_bomb > 0 && r < 15000.0f);
        f[9] = inwez ? 1.0f : 0.0f;
        f[10] = (j->target == cd->code) ? 1.0f : 0.0f;
        f[11] = clip1(-rel.z / 10000.0f);
        f[12] = (cd->kind == EK_ALLY_JET || cd->kind == EK_FRIENDLY_GND) ? 1.0f :
                (cd->kind == EK_TRAFFIC ? 0.0f : (cd->kind == EK_MISSILE ? (e->missiles[cd->code - ENT_MISSILE0].team == j->team ? 1.0f : -1.0f) : -1.0f));
        f[13] = clip1(spd / 600.0f);
        if (cd->kind == EK_SAM) f[13] = viper_harm_in_flight(e, j->team, cd->code - ENT_SAM0) ? 1.0f : 0.0f;
    }
}

/* ------------------------------------------------------------------ v2 observation */
static void put3(float* o, Vec3 v) { o[0] = v.x; o[1] = v.y; o[2] = v.z; }

static void write_obs_v2(const ViperEnv* e, int i, const unsigned char* mask, float* o) {
    const JetState* j = &e->jets[i];
    const AgentState* a = &e->agent[i];
    const FccState* f = &e->fcc[i];
    const FpecState* fp = &e->fpec[i];
    memset(o, 0, sizeof(float) * V2_OBS_DIM);
    if (!j->alive && j->crash_reason == 0) return;
    float h = -j->rb.pos.z;
    float eas_kt = viper_eas(j) / FPEC_KT;
    Vec3 xb = qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f));
    Vec3 vh = j->V > 1.0f && v3len(j->rb.vel) > 1.0f ? v3scale(j->rb.vel, 1.0f / v3len(j->rb.vel)) : xb;
    float trk = (j->rb.vel.x * j->rb.vel.x + j->rb.vel.y * j->rb.vel.y > 25.0f) ? atan2f(j->rb.vel.y, j->rb.vel.x) : j->yaw;
    o[O_KEAS] = eas_kt / 700.0f; o[O_MACH] = j->mach / 2.0f; o[O_MSL] = h / 15000.0f; o[O_AGL] = vclampf(j->agl / 5000.0f, 0.0f, 3.0f);
    o[O_VZ] = clip1(-j->rb.vel.z / 150.0f); o[O_ALPHA] = clip1(j->alpha / 0.5f); o[O_SBETA] = clip1(sinf(j->beta) / 0.35f);
    o[O_P] = clip1(j->rb.omega.x / 4.0f); o[O_Q] = clip1(j->rb.omega.y / 2.0f); o[O_R] = clip1(j->rb.omega.z / 1.5f); o[O_NZ] = j->nz / 9.0f;
    put3(o + O_GRAV, qrot_inv(j->rb.q, v3(0.0f, 0.0f, 1.0f)));
    Vec3 wind = viper_wind_at(&e->world, j->rb.pos);
    put3(o + O_VAIR, v3scale(qrot_inv(j->rb.q, v3sub(j->rb.vel, wind)), 1.0f / 600.0f));
    Vec3 we = v3add(wind, v3(f->wind_err_x, f->wind_err_y, 0.0f));
    put3(o + O_WIND, v3scale(qrot_inv(j->rb.q, we), 1.0f / 30.0f));
    float gav = viper_g_avail(j, &e->world);
    o[O_ES] = specific_energy(j) / 20000.0f; o[O_PS] = clip1(f->ps / 300.0f); o[O_CORNER] = clip1((eas_kt - 440.0f) / 200.0f);
    o[O_GAVAIL] = gav / 9.0f; o[O_GMARGIN] = clip1((gav - j->nz) / 9.0f); o[O_AOAM] = clip1(viper_aoa_margin(j) / 0.5f);
    o[O_FUEL] = j->fuel_kg / F16_FUEL_INIT;
    float flow = fmaxf(viper_engine_fuel_flow(j, 0.0f, fmaxf(j->thrust, 0.0f)), 0.2f);
    o[O_BINGO] = clip1((j->fuel_kg * (1.0f + f->mass_err) - 600.0f) / flow / 600.0f);
    Vec3 right, up; viper_frame_basis(vh, viper_lift_axis(j, vh), e->frame_cfg, &right, &up, 0);
    o[O_FPV] = v3dot(fp->d_hat, vh); o[O_FPV + 1] = v3dot(fp->d_hat, right); o[O_FPV + 2] = v3dot(fp->d_hat, up);
    o[O_SPDERR] = clip1((fp->v_tgt - j->V) / 100.0f);
    o[O_ROLLSIN] = sinf(fp->bank_err); o[O_ROLLCOS] = cosf(fp->bank_err);
    o[O_GCAS] = fp->gcas_active; o[O_GCASAGE] = vclampf(fp->gcas_age / 30.0f, 0.0f, 1.0f); o[O_LIMITER] = fp->limiter_active;
    o[O_ENPROT] = fp->energy_protect; o[O_FLOORF] = fp->floor_active; o[O_FALLBACK] = fp->fallback;
    o[O_WPOLE] = fp->w_pole; o[O_RESID] = fp->res_scale * (fabsf(fp->res_pitch) + fabsf(fp->res_roll)); o[O_CUEINV] = fp->cue_invalid;
    o[O_PUSH] = fp->push;
    for (int k = 0; k < 20; k++) o[O_FAN + k] = tanhf(f->fan[k] / 1000.0f);
    o[O_TTT] = f->ttt / 30.0f;
    o[O_INV] = j->n_amraam / 4.0f; o[O_INV + 1] = j->n_aim9 / 4.0f; o[O_INV + 2] = j->n_harm / 6.0f; o[O_INV + 3] = j->n_bomb / 4.0f;
    o[O_INV + 4] = j->gun_rounds / 511.0f;
    o[O_FIRE + (f->fire_state < FS_N ? f->fire_state : 0)] = 1.0f;
    o[O_DWELL] = vclampf(f->dwell_t / FCC_DWELL_S, 0.0f, 1.0f); o[O_NOWN] = vclampf(f->own_msl_n / 4.0f, 0.0f, 1.0f);
    o[O_SUPREQ] = f->support_required; o[O_TTACT] = clip1(f->time_to_active / 30.0f);
    o[O_OWNTTI] = f->own_msl_n ? 1.0f / fmaxf(f->own_tti, 1.0f) : 0.0f;
    int stt = -1;
    if (j->target >= 0) stt = viper_fcc_slot_of(e, i, j->target);
    o[O_RADAR + (j->radar_on ? (stt >= 0 ? 1 : 0) : 2)] = 1.0f;
    if (stt >= 0) {
        Vec3 b = qrot_inv(j->rb.q, v3sub(f->trk[stt].pos, j->rb.pos));
        o[O_GIMAZ] = clip1(atan2f(b.y, b.x) / (60.0f * DEG2RAD)); o[O_GIMEL] = clip1(atan2f(-b.z, sqrtf(b.x * b.x + b.y * b.y)) / (60.0f * DEG2RAD));
        o[O_STTSLOT] = (float)(stt + 1) / 16.0f;
    }
    o[O_ROE + (a->intent.roe < 3 ? a->intent.roe : 0)] = 1.0f;
    o[O_MINAGL] = 100.0f / 3000.0f; o[O_BINGOF] = 600.0f / F16_FUEL_INIT;
    o[O_TIME] = vclampf(1.0f - (float)e->tick / (float)(e->max_ticks ? e->max_ticks : 1), 0.0f, 1.0f);
    if (a->intent.mode == MODE_TAKEOFF_TRANSIT || a->intent.mode == MODE_LAND) {
        if (a->atc == ATC_HOLD_SHORT) o[O_ATC] = 1.0f;
        if (a->atc == ATC_CLEARED_TAKEOFF || a->atc == ATC_CLIMB_DEPARTURE) o[O_ATC + 1] = 1.0f;
        if (a->atc == ATC_CLEARED_LAND) o[O_ATC + 2] = 1.0f;
        if (a->atc == ATC_GO_AROUND || a->atc == ATC_PATTERN_ENTRY) o[O_ATC + 3] = 1.0f;
    }
    o[O_WOW] = j->wow; o[O_GEAR] = j->gear_pos;
    o[O_ILSV] = f->ils_valid;
    if (f->ils_valid) {
        o[O_ILSLOC] = f->ils_loc; o[O_ILSGS] = f->ils_gs; o[O_ILSVREF] = clip1(f->ils_vref_err);
        o[O_ILSALONG] = clip1(f->ils_along / 10000.0f); o[O_ILSH] = vclampf(f->ils_height / 1000.0f, 0.0f, 3.0f);
    }
    o[O_ILSCSIN] = sinf(f->ils_crab); o[O_ILSCCOS] = cosf(f->ils_crab);
    {
        Vec3 d = v3sub(a->intent.wp, j->rb.pos);
        float brg = atan2f(d.y, d.x) - trk, dg = sqrtf(d.x * d.x + d.y * d.y);
        o[O_WPSIN] = sinf(brg); o[O_WPCOS] = cosf(brg); o[O_WPRANGE] = log10f(1.0f + dg) / 6.0f;
        o[O_WPALT] = clip1((a->intent.des_alt - h) / 2000.0f);
    }
    for (int w = 0; w < VIPER_N_WPN; w++) o[O_NONEWPN + w] = mask[VM_WPN + VIPER_NONE_SLOT * VIPER_N_WPN + w];
    for (int r = 0; r < VIPER_N_REF; r++) o[O_NONEREF + r] = mask[VM_REF + VIPER_NONE_SLOT * VIPER_N_REF + r];
    const FpecCmd* c = &fp->cmd;
    if (fp->has_cmd) {
        o[O_PREV_REF + c->ref] = 1.0f;
        o[O_PREV_DAZ] = sinf(viper_daz_rad(c->daz)); o[O_PREV_DAZ + 1] = cosf(viper_daz_rad(c->daz));
        o[O_PREV_DEL] = sinf(viper_del_rad(c->del)); o[O_PREV_DEL + 1] = cosf(viper_del_rad(c->del));
        o[O_PREV_G] = viper_gfrac(c->gfrac); o[O_PREV_SPD + c->speed] = 1.0f; o[O_PREV_FLOOR] = c->floor / 3.0f;
        o[O_PREV_CM] = c->cm / 3.0f; o[O_PREV_WPN + c->wpn] = 1.0f;
        if (c->tgt < VIPER_N_SLOTS) { o[O_PREV_TGT] = (float)(c->tgt + 1) / 16.0f; o[O_PREV_TGTV] = 1.0f; }
    }
    for (int k = 0; k < VIPER_N_SPEED; k++) o[O_PMASK_SPD + k] = mask[VM_SPEED + k];
    for (int k = 0; k < VIPER_N_CM; k++) o[O_PMASK_CM + k] = mask[VM_CM + k];
    o[O_RIPPLE] = f->fire_state == FS_ARMED ? (float)(f->ripple_n - f->ripple_k) / 4.0f : 0.0f;

    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const FccTrack* t = &f->trk[s];
        if (t->code < 0) continue;
        float* p = o + V2_OWN_DIM + s * V2_ENT_DIM;
        Vec3 rel = v3sub(t->pos, j->rb.pos);
        float r = v3len(rel) + 1e-3f;
        Vec3 u = v3scale(rel, 1.0f / r);
        Vec3 ub = qrot_inv(j->rb.q, u);
        Vec3 vr = v3sub(t->vel, j->rb.vel);
        p[E_VALID] = 1.0f; p[E_TYPE + t->type] = 1.0f; p[E_ASSIGNED] = t->assigned;
        p[E_SELECTED] = (fp->has_cmd && c->tgt == s) ? 1.0f : 0.0f; p[E_BRIEFED] = t->briefed;
        put3(p + E_LOS, ub);
        p[E_LOGR] = t->range_valid ? log10f(1.0f + r) / 6.0f : 0.0f; p[E_RVALID] = t->range_valid;
        if (t->range_valid) {
            p[E_CLOSURE] = clip1(-v3dot(u, vr) / 1000.0f);
            Vec3 rd = qrot_inv(j->rb.q, v3scale(v3sub(vr, v3scale(u, v3dot(vr, u))), 1.0f / r));
            p[E_LOSAZ] = clip1(rd.y * 5.0f); p[E_LOSEL] = clip1(-rd.z * 5.0f);
        }
        float brg = atan2f(rel.y, rel.x);
        float spd = v3len(t->vel);
        if (spd > 5.0f) { float asp = atan2f(t->vel.y, t->vel.x) - (brg + PI_F); p[E_ASPSIN] = sinf(asp); p[E_ASPCOS] = cosf(asp); }
        float ata = atan2f(ub.y, ub.x);
        p[E_ATASIN] = sinf(ata); p[E_ATACOS] = cosf(ata);
        p[E_ALTD] = clip1(-rel.z / 10000.0f); p[E_SPEED] = spd / 600.0f;
        p[E_HSIN] = sinf(brg - trk); p[E_HCOS] = cosf(brg - trk);
        p[E_ELEV] = asinf(clip1(-u.z)) / (0.5f * PI_F);
        p[E_SRC + t->source] = 1.0f; p[E_QUAL] = t->quality; p[E_AGE] = log10f(1.0f + t->age); p[E_TMASK] = t->terrain_masked;
        p[E_GIMBAL] = clip1((60.0f * DEG2RAD - acosf(clip1(ub.x))) / (60.0f * DEG2RAD));
        p[E_EMODE + (t->emitter > 3 ? 3 : t->emitter)] = 1.0f; p[E_RWR] = t->rwr / 3.0f;
        p[E_PK_AAM] = t->pk_aam; p[E_PK_IR] = t->pk_ir; p[E_PK_HARM] = t->pk_harm;
        for (int k = 0; k < 4; k++) p[E_RN + k] = t->rn[k] * 0.5f;
        p[E_CCIPA] = clip1(t->ccip_along / 500.0f); p[E_CCIPC] = clip1(t->ccip_cross / 500.0f); p[E_INWIN] = t->in_window;
        p[E_FRINN] = t->frin_n; p[E_FRINT] = t->frin_tti;
        p[E_SAMR] = t->sam_ratio * 0.5f; p[E_SAMIN] = t->sam_inside; p[E_SAMT] = t->sam_time;
        if (t->type == ETYPE_MISSILE_IN) { p[E_TTI] = 1.0f / fmaxf(t->tti, 1.0f); p[E_TTICONF] = t->tti_conf; }
        if (v3len(t->notch_l) > 0.5f) { put3(p + E_NOTCHL, qrot_inv(j->rb.q, t->notch_l)); p[E_NLCLR] = t->notch_l_clear; }
        if (v3len(t->notch_r) > 0.5f) { put3(p + E_NOTCHR, qrot_inv(j->rb.q, t->notch_r)); p[E_NRCLR] = t->notch_r_clear; }
        put3(p + E_CRANKL, qrot_inv(j->rb.q, t->crank_l)); put3(p + E_CRANKR, qrot_inv(j->rb.q, t->crank_r));
        for (int w = 0; w < VIPER_N_WPN; w++) p[E_WPNMASK + w] = mask[VM_WPN + s * VIPER_N_WPN + w];
        for (int q = 0; q < VIPER_N_REF; q++) p[E_REFMASK + q] = mask[VM_REF + s * VIPER_N_REF + q];
    }
}

/* the extension block (viper_iface.h): the mission, and for CAS the release geometry at far finer scale than the entity
 * cues E_CCIPA / E_CCIPC, from the same ballistic solution the fire control uses */
static void write_obs_ext(const ViperEnv* e, int i, float* x) {
    for (int k = 0; k < V2_EXT_DIM; k++) x[k] = 0.0f;
    const JetState* j = &e->jets[i];
    const CommanderIntent* in = &e->agent[i].intent;
    if (in->mode < MODE_N) x[X_MISSION + in->mode] = 1.0f;
    if (in->mode != MODE_CAS) return;
    float ground = viper_ground_height(&e->world, in->wp.x, in->wp.y);
    x[X_REL_FLOOR] = clip1((-j->rb.pos.z - ground - VIPER_CAS_FLOOR) / 2000.0f);
    float bx, by;
    if (!viper_fcc_ccrp(e, j, -ground, &bx, &by)) return;
    float gs = sqrtf(j->rb.vel.x * j->rb.vel.x + j->rb.vel.y * j->rb.vel.y);
    float c = gs > 1.0f ? j->rb.vel.x / gs : cosf(j->yaw), s = gs > 1.0f ? j->rb.vel.y / gs : sinf(j->yaw);
    float ex = bx - in->wp.x, ey = by - in->wp.y;
    float along = ex * c + ey * s, cross = -ex * s + ey * c;
    float ahead = (in->wp.x - j->rb.pos.x) * c + (in->wp.y - j->rb.pos.y) * s;
    x[X_REL_VALID] = 1.0f;
    x[X_REL_ALONG] = tanhf(along / 50.0f);
    x[X_REL_CROSS] = tanhf(cross / FCC_CROSS_TOL);
    x[X_REL_ALONG_FAR] = clip1(along / 2000.0f);
    x[X_REL_CROSS_FAR] = clip1(cross / 500.0f);
    x[X_REL_TTR] = clip1(-along / fmaxf(gs, 40.0f) / 30.0f);
    x[X_REL_PASSED] = (along > 25.0f || ahead <= 0.0f) ? 1.0f : 0.0f;
}

void viper_env_write_obs_agent(ViperEnv* e, int i, int legacy, float* out, unsigned char* mask) {
    unsigned char local[VIPER_MASK_DIM];
    unsigned char* m = mask ? mask : local;
    if (legacy) {
        write_obs_legacy(e, i, out);                   /* defines the legacy slot order used by the masks */
        viper_fcc_masks(e, i, 1, m);
        for (int k = 0; k < VIPER_MASK_DIM; k++) out[VL_BASE_DIM + k] = (float)m[k];
        for (int k = VL_OBS_DIM; k < VIPER_OBS_DIM; k++) out[k] = 0.0f;
    } else {
        viper_fcc_masks(e, i, 0, m);
        write_obs_v2(e, i, m, out);
        write_obs_ext(e, i, out + V2_OBS_DIM);
    }
}

static void write_agent_buffers(ViperEnv* e, int i, float* obs, unsigned char* mask) {
    viper_env_write_obs_agent(e, i, e->obs_mode == 1, obs + (size_t)i * VIPER_OBS_DIM, mask ? mask + (size_t)i * VIPER_MASK_DIM : 0);
}

void viper_env_write_obs(ViperEnv* e) {
    for (int i = 0; i < e->n_agents; i++) write_agent_buffers(e, i, e->observations, e->masks);
}

/* ------------------------------------------------------------------ privileged critic state and belief targets */
void viper_env_privileged(const ViperEnv* e, int agent, float* out) {
    memset(out, 0, sizeof(float) * VIPER_PRIV_DIM);
    const JetState* j = &e->jets[agent];
    Vec3 wind = viper_wind_at(&e->world, j->rb.pos);
    out[0] = wind.x / 30.0f; out[1] = wind.y / 30.0f; out[2] = j->mass / 12000.0f; out[3] = j->fuel_kg / F16_FUEL_INIT;
    out[4] = (e->world.preset.density_mult - 1.0f) * 8.0f; out[5] = -j->rb.pos.z / 15000.0f; out[6] = j->agl / 5000.0f;
    out[7] = j->rb.vel.x / 600.0f; out[8] = j->rb.vel.y / 600.0f; out[9] = j->rb.vel.z / 600.0f; out[10] = j->health; out[11] = e->dr_eff;
    float* p = out + VP_OWN;
    int n = 0;
    for (int k = 0; k < e->n_jets && n < VP_RED; k++) {
        const JetState* o = &e->jets[k];
        if (o->team == j->team) continue;
        float* q = p + n * VP_RED_DIM; n++;
        if (!o->alive) continue;
        put3(q, v3scale(qrot_inv(j->rb.q, v3sub(o->rb.pos, j->rb.pos)), 1.0f / 50000.0f));
        put3(q + 3, v3scale(qrot_inv(j->rb.q, v3sub(o->rb.vel, j->rb.vel)), 1.0f / 600.0f));
        q[6] = o->health; q[7] = o->n_amraam / 4.0f; q[8] = o->n_aim9 / 4.0f; q[9] = 1.0f; q[10] = e->agent[k].intent.aggr;
        q[11] = e->red_profile / 3.0f; q[12] = e->fpec[k].cmd.ref / 10.0f; q[13] = o->target == agent ? 1.0f : 0.0f;
    }
    p += VP_RED * VP_RED_DIM;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        const SamState* sm = &e->sams[s];
        float* q = p + s * VP_SAM_DIM;
        if (!sm->alive) continue;
        put3(q, v3scale(qrot_inv(j->rb.q, v3sub(sm->pos, j->rb.pos)), 1.0f / 80000.0f));
        q[3] = sm->state / 3.0f; q[4] = sm->missiles / 8.0f; q[5] = fminf(sm->emit_age, 10.0f) / 10.0f; q[6] = 1.0f;
        q[7] = sm->target == agent ? 1.0f : 0.0f;
    }
    p += VIPER_MAX_SAMS * VP_SAM_DIM;
    n = 0;
    for (int g = 0; g < VIPER_MAX_GROUND && n < VP_GND; g++) {
        const GroundUnit* u = &e->ground[g];
        if (u->type == GU_FRIENDLY_TROOPS) continue;
        float* q = p + n * VP_GND_DIM; n++;
        if (!u->alive) continue;
        put3(q, v3scale(qrot_inv(j->rb.q, v3sub(u->pos, j->rb.pos)), 1.0f / 20000.0f));
        q[3] = 1.0f;
    }
    p += VP_GND * VP_GND_DIM;
    n = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int m = 0; m < VIPER_MAX_MISSILES && n < VP_MSL; m++) {
            const MissileState* ms = &e->missiles[m];
            if (!ms->active || (ms->target == agent) != (pass == 0)) continue;
            float* q = p + n * VP_MSL_DIM; n++;
            put3(q, v3scale(qrot_inv(j->rb.q, v3sub(ms->pos, j->rb.pos)), 1.0f / 30000.0f));
            put3(q + 3, v3scale(qrot_inv(j->rb.q, v3sub(ms->vel, j->rb.vel)), 1.0f / 1500.0f));
            q[6] = ms->target == agent ? 1.0f : 0.0f; q[7] = ms->team == j->team ? 1.0f : -1.0f; q[8] = ms->age / 30.0f;
        }
}

/* critic-only extension: what the simulator knows and neither the observation nor the privileged state shows.  Layout:
 * VIPER_PRIVX_SAM values per site (alive, range and kill multipliers, state timers), then own-jet randomisation, the
 * uncertainty multipliers, the ground-defence and sensor-physics switches and the ground-attack visual range. */
void viper_env_privx(const ViperEnv* e, int agent, float* out) {
    memset(out, 0, sizeof(float) * VIPER_PRIVX_DIM);
    if (agent < 0 || agent >= e->n_jets) return;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        const SamState* sm = &e->sams[s];
        float* q = out + s * VIPER_PRIVX_SAM;
        if (!sm->alive) continue;
        q[0] = 1.0f; q[1] = 3.0f * (sm->range_mult - 1.0f); q[2] = 3.0f * (sm->pk_mult - 1.0f); q[3] = fminf(sm->dwell, 4.0f) / 4.0f;
        q[4] = fminf(fmaxf(sm->cool, 0.0f), 6.0f) / 6.0f; q[5] = clip1(sm->blink_left / 22.0f); q[6] = sm->blink_off / 14.0f;
        q[7] = clip1(sm->timer / 22.0f);
    }
    const JetState* j = &e->jets[agent];
    float* p = out + VIPER_MAX_SAMS * VIPER_PRIVX_SAM;
    p[0] = 3.0f * (j->thrust_health - 1.0f); p[1] = 3.0f * (j->weapon_range_mult - 1.0f); p[2] = 3.0f * (j->weapon_pk_mult - 1.0f);
    p[3] = j->store_asym; p[4] = 4.0f * j->cg_offset_m;
    p[5] = VIPER_UQ_M(e->uq.blue_jet_pk_mult) - 1.0f; p[6] = VIPER_UQ_M(e->uq.red_jet_pk_mult) - 1.0f; p[7] = VIPER_UQ_M(e->uq.sam_pk_mult) - 1.0f;
    p[8] = VIPER_UQ_M(e->uq.blue_radar_range_mult) - 1.0f; p[9] = VIPER_UQ_M(e->uq.red_radar_range_mult) - 1.0f;
    p[10] = VIPER_UQ_M(e->uq.sam_radar_range_mult) - 1.0f; p[11] = VIPER_UQ_M(e->uq.blue_ir_range_mult) - 1.0f;
    p[12] = VIPER_UQ_M(e->uq.red_ir_range_mult) - 1.0f; p[13] = e->uq.datalink_drop;
    for (int b = 0; b < 4; b++) { p[14 + b] = (float)((e->sam_doctrine >> b) & 1u); p[18 + b] = (float)((e->rf.flags >> b) & 1u); }
    p[22] = clip1(e->rf.jam_erp_w[0] / 5000.0f); p[23] = clip1(e->rf.jam_erp_w[1] / 5000.0f);
    p[24] = e->cas_eye > 0.0f ? e->cas_eye : 1.0f; p[25] = e->sam_coast_s / 12.0f;
}

void viper_env_auxiliary(const ViperEnv* e, int agent, float* out) {
    memset(out, 0, sizeof(float) * VIPER_AUX_DIM);
    if (agent < 0 || agent >= e->n_jets) return;
    const JetState* j = &e->jets[agent];
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        int code = e->fcc[agent].trk[s].code;
        Vec3 p, v; float rc; int kd;
        float* q = out + s * VIPER_AUX_PER_SLOT;
        if (code < 0 || code >= 64 || !viper_entity(e, code, j->team, &p, &v, &rc, &kd)) continue;
        Vec3 rel = qrot_inv(j->rb.q, v3sub(v3add(p, v3scale(v, 2.0f)), j->rb.pos));
        put3(q, v3(clip1(rel.x / 50000.0f), clip1(rel.y / 50000.0f), clip1(rel.z / 50000.0f)));
        q[3] = 1.0f;
        if (kd == EK_SAM) q[4] = e->sams[code - ENT_SAM0].state != SAM_RADAR_OFF ? 1.0f : 0.0f;
        else if (code < ENT_SAM0) q[4] = e->jets[code].radar_on;
    }
    float tti = 60.0f; int found = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (!ms->active || ms->team == j->team || ms->target != agent) continue;
        Vec3 rel = v3sub(ms->pos, j->rb.pos), vr = v3sub(ms->vel, j->rb.vel);
        float r = v3len(rel) + 1.0f, cl = -v3dot(rel, vr) / r;
        float t = cl > 1.0f ? r / cl : 60.0f;
        if (!found || t < tti) { tti = t; found = 1; }
    }
    out[VIPER_N_SLOTS * VIPER_AUX_PER_SLOT] = vclampf(tti / 60.0f, 0.0f, 1.0f);
    out[VIPER_N_SLOTS * VIPER_AUX_PER_SLOT + 1] = found ? 1.0f : 0.0f;
}

void viper_env_metrics(const ViperEnv* e, float* out) { memcpy(out, e->last_metrics, sizeof(float) * VIPER_METRICS); }

/* ------------------------------------------------------------------ reset / init */
void viper_env_set_preset(ViperEnv* e, const ViperPhysicsPreset* p) {
    e->world.preset = *p;
    if (!isfinite(e->world.preset.density_mult) || e->world.preset.density_mult < 0.75f || e->world.preset.density_mult > 1.25f)
        e->world.preset.density_mult = 1.0f;
}

typedef struct { int sams, armor, aaa, foes, friends, troops; } Census;
static Census census(const ViperEnv* e, int team, int self) {
    Census c = { 0, 0, 0, 0, 0, 0 };
    for (int s = 0; s < VIPER_MAX_SAMS; s++) c.sams += e->sams[s].alive;
    for (int g = 0; g < VIPER_MAX_GROUND; g++) {
        if (!e->ground[g].alive) continue;
        if (e->ground[g].type == GU_HOSTILE_ARMOR) c.armor++;
        else if (e->ground[g].type == GU_HOSTILE_AAA) c.aaa++;
        else c.troops++;
    }
    for (int k = 0; k < e->n_jets; k++) {
        if (!e->jets[k].alive || k == self) continue;
        if (e->jets[k].team != team) c.foes++; else c.friends++;
    }
    return c;
}

/* potential Phi >= 0 (design doc 8.3: DLZ margin, energy, exposure; traffic: approach / departure geometry).
 * CAS: how close the computed bomb impact point is to the strike point.  Releasing must not forfeit it (a bomber that
 * loses shaping on every release learns never to release), so its last value is latched and counts once the racks are
 * empty. */
static float potential(ViperEnv* e, int i) {
    const JetState* j = &e->jets[i];
    const AgentState* a = &e->agent[i];
    const FccState* f = &e->fcc[i];
    int mode = a->intent.mode;
    float dx = a->intent.wp.x - j->rb.pos.x, dy = a->intent.wp.y - j->rb.pos.y, dwp = sqrtf(dx * dx + dy * dy);
    if (mode == MODE_TAKEOFF_TRANSIT) return 2.0f * fmaxf(0.0f, 1.0f - dwp / 12000.0f) + 1.0f * vclampf(j->agl / 400.0f, 0.0f, 1.0f);
    if (mode == MODE_LAND) {
        float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
        float ex = al - 300.0f, dist = sqrtf(ex * ex + cr * cr);
        float h_ref = fmaxf(300.0f - al, 0.0f) * tanf(3.0f * DEG2RAD);
        float heading_err = atan2f(sinf(j->yaw - e->runway.heading), cosf(j->yaw - e->runway.heading));
        float vh = -j->rb.vel.z;
        float sink_ref = -vclampf(j->gs * tanf(3.0f * DEG2RAD), 1.0f, 8.0f);
        if (hh < 18.0f) sink_ref = -fmaxf(0.35f, 0.17f * hh);
        float err = dist / 8000.0f + 0.20f * smooth_abs(cr / 50.0f) + 0.20f * smooth_abs((hh - h_ref) / 50.0f) +
                    0.10f * smooth_abs(heading_err / 0.2f) + 0.10f * smooth_abs((vh - sink_ref) / 5.0f);
        return 5.0f * fmaxf(0.0f, 3.0f - err) / 3.0f;
    }
    if (mode == MODE_RTB || mode == MODE_ESCORT) return fmaxf(0.0f, 1.0f - dwp / (mode == MODE_RTB ? 40000.0f : 12000.0f));
    float phi = 0.05f * vclampf(specific_energy(j) / 15000.0f, 0.0f, 1.0f);
    float best_pk = 0.0f, threat = 0.0f, d_obj = 1e9f;
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const FccTrack* t = &f->trk[s];
        if (t->code < 0) continue;
        float r = v3len(v3sub(t->pos, j->rb.pos));
        if (t->type == ETYPE_HOSTILE_AIR) { best_pk = fmaxf(best_pk, fmaxf(t->pk_aam, t->pk_ir)); if (t->range_valid) d_obj = fminf(d_obj, r); }
        if (t->type == ETYPE_SAM || t->type == ETYPE_GROUND) d_obj = fminf(d_obj, r);
        if (t->type == ETYPE_SAM && t->sam_inside && !t->terrain_masked) threat += 0.04f;
        if (t->type == ETYPE_MISSILE_IN) threat += 0.15f / fmaxf(t->tti * 0.2f, 1.0f);
    }
    phi += 0.2f * best_pk + 0.2f - fminf(threat, 0.2f);
    if (d_obj < 1e8f) phi += 0.4f * fmaxf(0.0f, 1.0f - d_obj / 60000.0f);
    else phi += 0.4f * fmaxf(0.0f, 1.0f - dwp / 60000.0f);
    if (mode == MODE_CAS) {
        if (j->n_bomb > 0) {
            float aim = 0.0f;
            if (f->ccip_valid) {
                float ex = f->ccip_x - a->intent.wp.x, ey = f->ccip_y - a->intent.wp.y;
                float ahead = (dx * j->rb.vel.x + dy * j->rb.vel.y) > 0.0f ? 1.0f : 0.0f;
                aim = 0.4f * ahead * expf(-sqrtf(ex * ex + ey * ey) / 1500.0f);
            }
            e->agent[i].cas_credit = aim;
            phi += aim;
        } else phi += a->cas_credit;
    }
    return phi;
}

static void reward_baseline(ViperEnv* e, int i) {
    AgentState* a = &e->agent[i];
    const JetState* j = &e->jets[i];
    Census c = census(e, j->team, i);
    a->n_sam_prev = (uint8_t)c.sams; a->n_armor_prev = (uint8_t)(c.armor + 16 * 0); a->n_foe_prev = (uint8_t)c.foes;
    a->n_friend_prev = (uint8_t)(c.friends + 16 * c.troops);
    a->health_prev = j->health; a->fuel_prev = j->fuel_kg; a->gcas_prev = e->fpec[i].gcas_active;
    a->phi_prev = potential(e, i);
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
    viper_sam_reset_actions(e);                      /* externally controlled sites start searching, no target */
    e->tick = 0; e->time_s = 0.0f;
    e->log.ep_return = 0.0f; e->log.ep_len = 0;
    memset(e->trk_own, 0, sizeof(e->trk_own)); memset(e->trk_team, 0, sizeof(e->trk_team));
    memset(e->rwr, 0, sizeof(e->rwr));
    memset(e->trk_hist, 0, sizeof(e->trk_hist));
    memset(e->prev_act, 0, sizeof(e->prev_act));
    memset(e->commit_left, 0, sizeof(e->commit_left));
    e->intent_shifts = (e->scenario_mode == SCEN_MIXED);
    e->next_shift_s = 20.0f + (float)(viper_rnd(e) % 30);
    e->m_gcas = e->m_shots = e->m_waste = e->m_dup_harm = e->m_fallback = e->m_aam_shots = e->m_aam_kills = 0;
    e->m_msl_in = e->m_msl_defeated = e->m_bombs = e->m_ccip_n = 0;
    e->m_sam_time = 0.0f; e->m_ccip_err_sum = 0.0f; e->m_min_agl = 1e9f; e->m_first_shot_s = -1.0f;
    e->m_harm_shots = e->m_dep_mask = 0; e->m_nz_hold = 0.0f; e->m_nz_peak = 0.0f;
    e->kc_n = 0; memset(e->kc_seen, 0, sizeof(e->kc_seen));       /* kill-chain log of the new episode */
    memset(e->m_nz_run, 0, sizeof(e->m_nz_run));
    memset(e->m_dep_info, 0, sizeof(e->m_dep_info)); memset(e->m_ovl_info, 0, sizeof(e->m_ovl_info));
    for (int i = e->n_agents; i < e->n_jets; i++) {          /* exploiter / opponent profiles */
        AgentState* a = &e->agent[i];
        if (e->jets[i].team != 1) continue;
        if (e->red_profile == 1) { a->intent.aggr = 0.3f; a->intent.des_speed = 280.0f; }
        else if (e->red_profile == 2) { a->intent.aggr = 0.15f; }
        else if (e->red_profile == 3) { a->intent.aggr = 1.0f; }
    }
    viper_sensors_update(e);
    for (int i = 0; i < e->n_jets; i++) {
        AgentState* a = &e->agent[i];
        a->E_prev = specific_energy(&e->jets[i]);
        for (int s = 0; s < 16; s++) a->ent[s] = ENT_NONE;
        e->jets[i].target = ENT_NONE;
        viper_fpec_reset(&e->fpec[i], &e->jets[i]);
        viper_fcc_reset(e, i);
    }
    for (int i = 0; i < e->n_jets; i++) viper_fcc_update(e, i, VIPER_AI_DT);
    for (int i = 0; i < e->n_agents; i++) { if (e->obs_mode == 1) legacy_latches(e, i); reward_baseline(e, i); }
}

void viper_env_init(ViperEnv* e, uint32_t seed, int n_agents, int scenario, int curriculum) {
    float* o = e->observations; float* fo = e->final_observations; float* fp = e->final_privileged;
    unsigned char* mk = e->masks; unsigned char* fmk = e->final_masks;
    int32_t* ac = e->actions; float* r = e->rewards;
    unsigned char* t = e->terminals; unsigned char* tr = e->truncations; const float* hm = e->heightmap;
    memset(e, 0, sizeof(*e));
    e->observations = o; e->final_observations = fo; e->final_privileged = fp; e->masks = mk; e->final_masks = fmk;
    e->actions = ac; e->rewards = r; e->terminals = t; e->truncations = tr;
    e->heightmap = hm; e->external_heightmap = hm;
    if (n_agents < 1) n_agents = 1;
    if (n_agents > 4) n_agents = 4;
    e->player_jet = 255;
    e->dr_scale = 1.0f;
    e->substeps = 20;                      /* 5 Hz brain */
    e->frame_cfg = FRAME_HORIZON_BLEND;
    e->reward_gamma_tau = 40.0f;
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

/* ------------------------------------------------------------------ actions */
static int clampi(int v, int hi) { return v < 0 ? 0 : (v >= hi ? hi - 1 : v); }

void viper_env_apply_action(ViperEnv* e, int i, const int32_t* act, int legacy) {
    JetState* j = &e->jets[i];
    FpecState* fp = &e->fpec[i];
    unsigned char m[VIPER_MASK_DIM];
    if (!j->alive) return;
    viper_fcc_masks(e, i, legacy, m);
    if (e->commit_head && e->commit_left[i] > 0) {
        /* temporal abstraction: hold the previous command unless an event interrupts (new missile, GCAS, lock loss) */
        int interrupt = fp->gcas_active;
        for (int s = 0; s < VIPER_N_SLOTS; s++) {
            const FccTrack* t = &e->fcc[i].trk[s];
            if (t->code >= 0 && (t->type == ETYPE_MISSILE_IN || t->emitter == 3)) interrupt = 1;
        }
        e->commit_left[i]--;
        if (!interrupt) return;
        e->commit_left[i] = 0;
    }
    int illegal = 0;
    int tgt = clampi(act[A_TGT], VIPER_N_TGT);
    if (!m[VM_TGT + tgt]) { tgt = VIPER_NONE_SLOT; illegal = 1; }
    int wpn = clampi(act[A_WPN], VIPER_N_WPN);
    if (!m[VM_WPN + tgt * VIPER_N_WPN + wpn]) { wpn = VWPN_NONE; illegal = 1; }
    int ref = clampi(act[A_REF], VIPER_N_REF);
    int ref_fallback = 0;
    if (!m[VM_REF + tgt * VIPER_N_REF + ref]) { ref = REF_OWN_VEL; ref_fallback = 1; illegal = 1; }
    int speed = clampi(act[A_SPEED], VIPER_N_SPEED);
    if (!m[VM_SPEED + speed]) { speed = SPD_440; illegal = 1; }
    int cm = clampi(act[A_CM], VIPER_N_CM);
    if (!m[VM_CM + cm]) cm = VCM_NONE;
    if (illegal && i == 0) e->m_fallback++;

    int code = -1, slot = VIPER_NONE_SLOT;
    if (tgt < VIPER_N_SLOTS) {
        code = legacy ? e->agent[i].ent[tgt] : e->fcc[i].trk[tgt].code;
        int s = code >= 0 ? viper_fcc_slot_of(e, i, code) : -1;
        slot = s >= 0 ? s : VIPER_NONE_SLOT;
    }
    if (cm != VCM_NONE && j->cm_charges > 0 && j->cm_timer <= 0.0f) { j->cm_charges--; j->cm_timer = 4.0f; }
    if (e->radar_head) j->radar_on = (uint8_t)(clampi(act[A_RADAR], VIPER_N_RADAR) != RADAR_STBY);
    /* radar lock follows the selected air / SAM track */
    j->target = ENT_NONE;
    if (slot < VIPER_N_SLOTS) {
        const FccTrack* t = &e->fcc[i].trk[slot];
        if ((t->type == ETYPE_HOSTILE_AIR || t->type == ETYPE_SAM) && t->code >= 0 && t->code < ENT_GROUND0) j->target = (int8_t)t->code;
    }
    viper_fcc_request(e, i, code, wpn);

    FpecCmd c;
    c.tgt = (uint8_t)slot; c.wpn = (uint8_t)wpn; c.ref = (uint8_t)ref;
    c.daz = (uint8_t)clampi(act[A_DAZ], VIPER_N_DAZ); c.del = (uint8_t)clampi(act[A_DEL], VIPER_N_DEL);
    c.gfrac = (uint8_t)clampi(act[A_GFRAC], VIPER_N_GFRAC); c.speed = (uint8_t)speed;
    c.floor = (uint8_t)clampi(act[A_FLOOR], VIPER_N_FLOOR); c.cm = (uint8_t)cm;
    c.radar = (uint8_t)clampi(act[A_RADAR], VIPER_N_RADAR); c.commit = (uint8_t)clampi(act[A_COMMIT], VIPER_N_COMMIT);
    viper_fpec_command(fp, j, &c, e->frame_cfg);
    if (ref_fallback) fp->fallback = 1;
    if (e->commit_head) e->commit_left[i] = (uint8_t)((c.commit == 0 ? 1 : (c.commit == 1 ? 2 : 4)) - 1);
    for (int b = 0; b < VIPER_ACT_BRANCHES; b++) e->prev_act[i * VIPER_ACT_BRANCHES + b] = act[b];
}

/* ------------------------------------------------------------------ one 10 Hz tick of the whole stack */
void viper_env_tick_begin(ViperEnv* e) {
    for (int i = 0; i < e->n_jets; i++) {
        JetState* j = &e->jets[i];
        if (!j->alive) continue;
        FpecState* fp = &e->fpec[i];
        viper_fcc_fire_step(e, i, VIPER_AI_DT);
        FpecRef ref; memset(&ref, 0, sizeof(ref));
        if (fp->cmd.ref != REF_OWN_VEL) viper_fcc_ref(e, i, fp->cmd.ref, fp->cmd.tgt, &ref);
        uint8_t was_fb = fp->fallback && fp->cmd.ref == REF_OWN_VEL;
        viper_fpec_guidance_aircraft(fp, j, &e->world, &e->runway, &ref, e->frame_cfg, e->smooth_tau, VIPER_AI_DT, e->jets, e->n_jets);
        if (was_fb) fp->fallback = 1;
    }
}

/* diagnostics: the state at the first departure / overload of an episode (ViperEnv.m_dep_info / m_ovl_info) */
static void record_excursion(const ViperEnv* e, int i, int k, int cause, float* out) {
    const JetState* j = &e->jets[i];
    out[0] = e->time_s + (float)k * VIPER_PHYS_DT + 0.001f; out[1] = (float)i; out[2] = (float)cause; out[3] = j->alpha * 57.29578f;
    out[4] = j->beta * 57.29578f; out[5] = j->rb.omega.x; out[6] = viper_eas(j); out[7] = j->nz; out[8] = e->fpec[i].nz_ceiling;
    out[9] = j->rb.omega.y; out[10] = j->health; out[11] = (float)e->fpec[i].push;
}

/* physics tick k (0..9) of the current FCC tick */
void viper_env_substep(ViperEnv* e, int k) {
    for (int i = 0; i < e->n_jets; i++) {
        JetState* j = &e->jets[i];
        if (!j->alive) continue;
        ViperCmd cmd;
        if (e->player_jet == i) {
#if !defined(__CUDACC__)
            if (e->player_aim.enabled) viper_mouseaim_cmd(&e->player_aim, j, &e->world, &e->player_cmd, VIPER_PHYS_DT);
#endif
            cmd = e->player_cmd;
        }
        else viper_fpec_track(&e->fpec[i], j, &e->world, &e->runway, &cmd, VIPER_PHYS_DT);
        viper_jet_step(j, &cmd, &e->world, VIPER_PHYS_DT);
        viper_fcc_substep(e, i, VIPER_PHYS_DT);
        if (j->alive && !j->wow) {
            int cause = (j->alpha > VIPER_DEP_ALPHA_HI) | ((j->alpha < VIPER_DEP_ALPHA_LO) << 1) | ((fabsf(j->beta) > VIPER_DEP_BETA) << 2) |
                        ((fabsf(j->rb.omega.x) > VIPER_DEP_P) << 3);
            if (cause && !e->m_dep_mask) record_excursion(e, i, k, cause, e->m_dep_info);
            if (cause) e->m_dep_mask |= (uint16_t)(1u << i);
            if (j->nz > VIPER_NZ_LIMIT) { e->m_nz_run[i] += VIPER_PHYS_DT; if (e->m_nz_run[i] > e->m_nz_hold) e->m_nz_hold = e->m_nz_run[i]; }
            else e->m_nz_run[i] = 0.0f;
            if (e->m_nz_run[i] > VIPER_NZ_SUSTAIN_S && e->m_ovl_info[0] == 0.0f) record_excursion(e, i, k, 0, e->m_ovl_info);
            if (j->nz > e->m_nz_peak) e->m_nz_peak = j->nz;
        }
    }
    if ((k % 5) == 4) viper_weapons_step(e, 0.05f);
}

void viper_env_tick_end(ViperEnv* e) {
    viper_traffic_step(e, VIPER_AI_DT);
    viper_defenses_step(e, VIPER_AI_DT);
    for (int i = 0; i < e->n_jets; i++) {
        if (e->jets[i].cm_timer > 0.0f) e->jets[i].cm_timer -= VIPER_AI_DT;
        if (e->jets[i].wpn_cd > 0.0f) e->jets[i].wpn_cd -= VIPER_AI_DT;
    }
    for (int a = 0; a < e->n_jets; a++)
        for (int b = a + 1; b < e->n_jets; b++) {
            JetState *ja = &e->jets[a], *jb = &e->jets[b];
            if (ja->alive && jb->alive && v3len(v3sub(ja->rb.pos, jb->rb.pos)) < 25.0f) {
                ja->alive = jb->alive = 0; ja->crashed = jb->crashed = 1; ja->crash_reason = jb->crash_reason = CRASH_HULL;
            }
        }
    viper_sensors_update(e);
    e->tick++; e->time_s += VIPER_AI_DT;
    for (int i = 0; i < e->n_agents; i++) {
        JetState* j = &e->jets[i];
        if (!j->alive || e->agent[i].done) continue;
        if (e->scenario_cur == SCEN_TRAFFIC_OPS) viper_atc_update(e, i);
        if (e->obs_mode == 1) legacy_latches(e, i);
    }
    for (int i = 0; i < e->n_jets; i++) viper_fcc_update(e, i, VIPER_AI_DT);
    /* episode metrics of agent 0 */
    {
        const JetState* j = &e->jets[0];
        AgentState* a = &e->agent[0];
        if (j->alive && !a->done) {
            if (e->fpec[0].gcas_active && !a->gcas_prev) e->m_gcas++;
            if (!j->wow && j->gear_pos < 0.5f && j->agl < e->m_min_agl) e->m_min_agl = j->agl;
            for (int s = 0; s < VIPER_MAX_SAMS; s++)
                if (e->sams[s].alive && v3len(v3sub(e->sams[s].pos, j->rb.pos)) < viper_sam_launch_range(e)) { e->m_sam_time += VIPER_AI_DT; break; }
            uint32_t in = 0u;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++)
                if (e->missiles[m].active && e->missiles[m].team != j->team && e->missiles[m].target == 0) in |= 1u << m;
            uint32_t fresh = in & ~a->msl_mask_prev, gone = a->msl_mask_prev & ~in;
            while (fresh) { e->m_msl_in++; fresh &= fresh - 1u; }
            if (j->health >= a->health_prev - 1e-6f) while (gone) { e->m_msl_defeated++; gone &= gone - 1u; }
            a->msl_mask_prev = in; a->health_prev = j->health;
        }
    }
}

void viper_env_tick(ViperEnv* e) {
    viper_env_tick_begin(e);
    for (int k = 0; k < VIPER_SUBSTEPS; k++) viper_env_substep(e, k);
    viper_env_tick_end(e);
}

/* ------------------------------------------------------------------ commander intent shifts (mixed scenario) */
static void apply_intent_shift(ViperEnv* e, int i) {
    JetState* j = &e->jets[i];
    CommanderIntent* in = &e->agent[i].intent;
    uint32_t r = viper_rnd(e) % 4;
    if (r == 0) in->roe = in->roe == 1 ? 2 : 1;                          /* weapons free <-> tight */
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
    e->agent[i].phi_prev = potential(e, i);
}

/* ------------------------------------------------------------------ step */
void viper_env_step(ViperEnv* e) {
    const int n = e->n_agents;
    memset(e->rewards, 0, sizeof(float) * (size_t)n);
    memset(e->terminals, 0, (size_t)n);
    memset(e->truncations, 0, (size_t)n);
    memset(e->ev, 0, sizeof(e->ev));

    for (int i = 0; i < e->n_jets; i++) {
        JetState* j = &e->jets[i];
        if (!j->alive || e->player_jet == i) continue;
        int32_t act[VIPER_ACT_BRANCHES];
        if (i < n && !e->agent[i].done) viper_env_apply_action(e, i, e->actions + i * VIPER_ACT_BRANCHES, e->obs_mode == 1);
        else if (e->red_external && i >= n && j->team == 1) viper_env_apply_action(e, i, e->red_actions + i * VIPER_ACT_BRANCHES, 0);
#ifndef __CUDA_ARCH__
        else if (e->red_hook && i >= n && j->team == 1) {   /* game opponent, e.g. the C99 brain (viper_live.c) */
            memset(act, 0, sizeof(act)); e->red_hook(e, i, act, e->red_user); viper_env_apply_action(e, i, act, 0);
        }
#endif
        else {                                              /* every other jet flies the same stack with its own sensor view */
            viper_autopilot_action(e, i, act);
            viper_env_apply_action(e, i, act, 0);
        }
    }
    const int ticks = brain_substeps(e) / VIPER_SUBSTEPS > 0 ? brain_substeps(e) / VIPER_SUBSTEPS : 1;
    const float dtd = VIPER_AI_DT * (float)ticks;
    for (int k = 0; k < ticks; k++) {
        viper_env_tick(e);
        int over = 0;
        for (int i = 0; i < n; i++) if (!e->jets[i].alive) over = 1;
        if (over || e->tick >= e->max_ticks) break;
    }

    if (e->intent_shifts && e->scenario_cur != SCEN_TRAFFIC_OPS && e->time_s >= e->next_shift_s) {
        e->next_shift_s = e->time_s + viper_rndf(e, 25.0f, 60.0f);
        for (int i = 0; i < n; i++) if (e->jets[i].alive && !e->agent[i].done) apply_intent_shift(e, i);
    }

    int truncate = e->tick >= e->max_ticks;
    int all_done = 1;
    int sams_alive = 0, armor_alive = 0;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) sams_alive += e->sams[s].alive;
    for (int g = 0; g < VIPER_MAX_GROUND; g++) if (e->ground[g].alive && e->ground[g].type == GU_HOSTILE_ARMOR) armor_alive++;
    const float gamma = expf(-dtd / fmaxf(e->reward_gamma_tau, 1.0f));

    for (int i = 0; i < n; i++) {
        JetState* j = &e->jets[i];
        AgentState* a = &e->agent[i];
        if (a->done) continue;
        float r = 0.0f;
        int success = 0, dead = !j->alive;
        float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
        Census c = census(e, j->team, i);
        switch (e->scenario_cur) {
        case SCEN_TRAFFIC_OPS: {
            int sep = viper_separation_check(e, i);
            if (sep == 2 && j->alive) { j->alive = 0; j->crashed = 1; j->crash_reason = CRASH_TRAFFIC; dead = 1; }
            else if (sep == 1) { r -= 0.25f * dtd; a->sep_violation = 1; }
            if (a->atc == ATC_HOLD_SHORT && j->gs > 5.0f) r -= 0.25f * dtd;
            if (a->intent.mode == MODE_TAKEOFF_TRANSIT) { if (a->atc == ATC_FREE_AIRSPACE) success = 1; }
            else {
                if (j->wow && al > 0.0f && al < 2700.0f && fabsf(cr) < 22.5f && j->gs < 3.0f) success = 1;
                if (j->wow && (al < -50.0f || al > 2700.0f || fabsf(cr) > 22.5f)) { dead = 1; j->alive = 0; }
                if (!j->wow && al > 1500.0f && a->atc != ATC_GO_AROUND) { dead = 1; j->alive = 0; }
            }
        } break;
        case SCEN_BVR: case SCEN_WVR: if (c.foes == 0) success = 1; break;
        case SCEN_SEAD: if (sams_alive == 0) success = 1; break;
        case SCEN_CAS: if (armor_alive == 0) success = 1; break;
        default: break;
        }
        if (e->intent_shifts && j->alive && a->intent.mode == MODE_RTB) {
            float dx = a->intent.wp.x - j->rb.pos.x, dy = a->intent.wp.y - j->rb.pos.y;
            if (dx * dx + dy * dy < 4000.0f * 4000.0f) success = 1;
        }
        /* unified reward: objective events, losses, potential-based shaping, costs */
        float d_sam = fmaxf((float)a->n_sam_prev - (float)c.sams, 0.0f);
        float d_arm = fmaxf((float)a->n_armor_prev - (float)c.armor, 0.0f);
        float d_foe = fmaxf((float)a->n_foe_prev - (float)c.foes, 0.0f);
        int friends_prev = a->n_friend_prev % 16, troops_prev = a->n_friend_prev / 16;
        float d_frat = fmaxf((float)(friends_prev - c.friends), 0.0f);
        float d_coll = fmaxf((float)(troops_prev - (c.troops % 16)), 0.0f);
        r += 1.0f * d_sam + 0.25f * d_arm + 1.0f * d_foe;
        if (d_foe > 0.0f && i == 0) e->m_aam_kills = (uint16_t)(e->m_aam_kills + (int)d_foe);
        r -= 1.0f * d_coll + (e->scenario_cur != SCEN_TRAFFIC_OPS ? 1.0f * d_frat : 0.0f);
        if (success && !dead) r += 1.0f;
        if (dead) r -= 1.0f;
        float phi = (dead || success) ? 0.0f : potential(e, i);
        r += gamma * phi - a->phi_prev;
        r -= 0.00002f * fmaxf(a->fuel_prev - j->fuel_kg, 0.0f);
        r -= 0.0015f * dtd;
        if (e->fpec[i].gcas_active && !a->gcas_prev) r -= 0.1f;
        if (e->fcc[i].n_waste > a->n_waste_prev) r -= 0.05f * (float)(e->fcc[i].n_waste - a->n_waste_prev);
        a->n_waste_prev = e->fcc[i].n_waste;
        a->phi_prev = phi;
        a->n_sam_prev = (uint8_t)c.sams; a->n_armor_prev = (uint8_t)c.armor; a->n_foe_prev = (uint8_t)c.foes;
        a->n_friend_prev = (uint8_t)(c.friends + 16 * c.troops);
        a->fuel_prev = j->fuel_kg; a->gcas_prev = e->fpec[i].gcas_active;

        if (dead) { e->terminals[i] = 1; a->done = 1; e->log.n_crash++; }
        else if (success) { e->terminals[i] = 1; a->done = 1; e->log.n_success++; e->episode_success = 1; }
        e->rewards[i] = vclampf(r, -3.0f, 4.0f);
        a->ep_return += e->rewards[i];
    }
    for (int i = 0; i < n; i++) if (!e->agent[i].done) all_done = 0;
    e->log.ep_return += (n > 0) ? e->rewards[0] : 0.0f;
    e->log.ep_len = e->tick;

    if (all_done || truncate) {
        /* preserve the actual final state before auto-reset replaces the observation (truncation bootstrap) */
        if (e->final_observations)
            for (int i = 0; i < n; i++) write_agent_buffers(e, i, e->final_observations, e->final_masks);
        if (e->final_privileged)
            for (int i = 0; i < n; i++) viper_env_privileged(e, i, e->final_privileged + (size_t)i * VIPER_PRIV_DIM);
        if (e->final_privx)
            for (int i = 0; i < n; i++) viper_env_privx(e, i, e->final_privx + (size_t)i * VIPER_PRIVX_DIM);
        for (int i = 0; i < n; i++)
            if (!e->agent[i].done) { if (truncate) e->truncations[i] = 1; else e->terminals[i] = 1; }
        {
            const JetState* j = &e->jets[0];
            float* m = e->last_metrics;
            m[0] = e->episode_success; m[1] = j->alive; m[2] = j->crash_reason; m[3] = e->m_gcas; m[4] = e->m_shots; m[5] = e->m_waste;
            m[6] = e->m_dup_harm; m[7] = e->m_fallback; m[8] = e->m_aam_kills; m[9] = e->m_msl_in; m[10] = e->m_msl_defeated;
            m[11] = e->m_sam_time; m[12] = e->m_ccip_n ? e->m_ccip_err_sum / (float)e->m_ccip_n : -1.0f;
            m[13] = e->m_min_agl < 1e8f ? e->m_min_agl : -1.0f; m[14] = e->m_first_shot_s; m[15] = j->fuel_kg / F16_FUEL_INIT;
            int red_shot = 0, blue_lost = 0;
            for (int k = 0; k < e->n_jets; k++) {
                if (e->jets[k].team == j->team) blue_lost += !e->jets[k].alive;
                else red_shot += !e->jets[k].alive && e->jets[k].crash_reason == CRASH_SHOT;
            }
            m[VM_SCEN] = e->scenario_cur;
            m[VM_SAM_KILLS] = (float)(e->sams_total - sams_alive); m[VM_SAM_TOTAL] = e->sams_total;
            m[VM_ARMOR_KILLS] = (float)(e->armor_total - armor_alive); m[VM_ARMOR_TOTAL] = e->armor_total;
            m[VM_RED_SHOT] = (float)red_shot; m[VM_BLUE_LOST] = (float)blue_lost; m[VM_HARM_SHOTS] = e->m_harm_shots;
            m[VM_DEPART] = (float)(e->m_dep_mask != 0); m[VM_NZ_HOLD] = (float)e->m_nz_hold; m[VM_NZ_PEAK] = e->m_nz_peak;
            memcpy(e->last_dep_info, e->m_dep_info, sizeof(e->last_dep_info));
            memcpy(e->last_ovl_info, e->m_ovl_info, sizeof(e->last_ovl_info));
        }
        e->log.n_episodes++;
        e->log.last_crash = e->jets[0].crash_reason; e->log.last_mode = e->agent[0].intent.mode;
        e->log.last_x = e->jets[0].rb.pos.x; e->log.last_agl = e->jets[0].agl;
        uint32_t ne = e->log.n_episodes, ns = e->log.n_success, nc = e->log.n_crash;
        uint8_t lc = e->log.last_crash, lm = e->log.last_mode; float lx = e->log.last_x, la = e->log.last_agl;
        e->last_episode_seed = e->episode_seed;
        e->last_episode_level = e->episode_level;
        e->last_episode_success = e->episode_success;
        e->last_episode_return = e->log.ep_return;
        e->last_kc_n = e->kc_n; memcpy(e->last_kc, e->kc, sizeof(ViperKcEvent) * e->kc_n);
        viper_env_reset(e);
        e->log.n_episodes = ne; e->log.n_success = ns; e->log.n_crash = nc;
        e->log.last_crash = lc; e->log.last_mode = lm; e->log.last_x = lx; e->log.last_agl = la;
    }
    viper_env_write_obs(e);
}

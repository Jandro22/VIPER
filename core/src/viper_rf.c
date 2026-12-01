/* viper_rf.c - optional sensor physics (see viper_rf.h and docs/PHYSICS_SOURCES.md).  Pure functions of the env state:
 * no random draws, no allocation; compiled for the CPU and, through gen_device_src.py, for CUDA. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_rf.h"

#define RF_EARTH_R 6371000.0f
#define RF_4PI     12.5663706f
#define RF_END_M   60.0f        /* terrain this close to either antenna is not an obstacle (as in the line-of-sight check) */

float viper_rf_knife_edge_db(float nu) {
    if (nu <= -0.78f) return 0.0f;
    const float u = nu - 0.1f;
    return 6.9f + 20.0f * log10f(sqrtf(u * u + 1.0f) + u);
}

/* Single knife edge: every terrain sample under the ray is treated as an edge of height h above the ray (negative: below
 * it) at distances d1, d2 from the ends, and the one with the largest nu = h sqrt(2/lambda (1/d1 + 1/d2)) sets the loss.
 * The ray runs over an Earth of 4/3 radius.  On real terrain, blocks too far below the ray to matter are skipped. */
float viper_rf_diffraction_db(const ViperWorld* w, Vec3 a, Vec3 b, float lambda) {
    const float ha = -a.z, hb = -b.z, dx = b.x - a.x, dy = b.y - a.y;
    const float D = sqrtf(dx * dx + dy * dy);
    if (D <= 2.0f * RF_END_M) return 0.0f;
    const float curv = D * D / (2.0f * VIPER_K_RADAR * RF_EARTH_R);
    const float k = sqrtf(2.0f / lambda);
    const int relief = (w->terrain_id != 0 || w->heightmap != 0) && w->hm_n >= 2 && w->hm_cell > 0.0f;
    const float cell = relief ? w->hm_cell : D / 64.0f, sc = w->hm_scale > 0.0f ? w->hm_scale : 1.0f;
    const ViperRealTerrain* R = w->terrain_id == VIPER_TERRAIN_REAL ? viper_real_terrain() : 0;
    const int pyramid = relief && R && R->hmax && R->mb > 0;
    const float span = (pyramid ? (float)R->mb : 16.0f) * cell;
    const int nc = relief && D > span ? (int)ceilf(D / span) : 1;
    const float clear_max = 0.78f * sqrtf(lambda * D / 8.0f);          /* no edge further below the ray than this counts */
    const float mx = (float)(w->hm_n - 1) - 0.001f;
    float nu_max = -0.78f;
    for (int c = 0; c < nc; c++) {
        const float t0 = (float)c / (float)nc, t1 = (float)(c + 1) / (float)nc;
        if (pyramid) {
            const float tm = vclampf(0.5f, t0, t1);
            const float low = fminf(ha + (hb - ha) * t0, ha + (hb - ha) * t1) - curv * tm * (1.0f - tm);
            float fx0 = vclampf((a.x + dx * t0 - w->hm_x0) / cell, 0.0f, mx), fx1 = vclampf((a.x + dx * t1 - w->hm_x0) / cell, 0.0f, mx);
            float fy0 = vclampf((a.y + dy * t0 - w->hm_y0) / cell, 0.0f, mx), fy1 = vclampf((a.y + dy * t1 - w->hm_y0) / cell, 0.0f, mx);
            int bi0 = (int)fminf(fx0, fx1) / R->mb, bi1 = (int)fmaxf(fx0, fx1) / R->mb;
            int bj0 = (int)fminf(fy0, fy1) / R->mb, bj1 = (int)fmaxf(fy0, fy1) / R->mb;
            float top = -1e30f;
            for (int bi = bi0; bi <= bi1 && bi < R->mn; bi++)
                for (int bj = bj0; bj <= bj1 && bj < R->mn; bj++) top = fmaxf(top, R->hmax[bi * R->mn + bj]);
            if (low - (w->ground_elev + sc * top) > clear_max) continue;
        }
        const int nf = relief ? (int)((t1 - t0) * D / (0.5f * cell)) + 1 : 64;
        for (int i = 0; i <= nf; i++) {
            const float t = t0 + (t1 - t0) * (float)i / (float)nf;
            const float s = t * D;
            if (s < RF_END_M || D - s < RF_END_M) continue;
            const float h = viper_ground_height(w, a.x + dx * t, a.y + dy * t) - (ha + (hb - ha) * t - curv * t * (1.0f - t));
            if (h <= -clear_max) continue;
            const float nu = h * k * sqrtf(1.0f / s + 1.0f / (D - s));
            if (nu > nu_max) nu_max = nu;
        }
    }
    return viper_rf_knife_edge_db(nu_max);
}

float viper_rf_world_path_db(const ViperWorld* w, const ViperRF* rf, Vec3 a, Vec3 b, float lambda) {
    if (rf->flags & VIPER_RF_DIFFRACTION) return viper_rf_diffraction_db(w, a, b, lambda);
    return viper_los_clear(w, a, b) ? 0.0f : VIPER_RF_BLOCKED_DB;
}

float viper_rf_path_db(const ViperEnv* e, Vec3 a, Vec3 b, float lambda) {
    return viper_rf_world_path_db(&e->world, &e->rf, a, b, lambda);
}

/* four smooth lobes weighted by the squared direction cosines of the view in body axes (top and bottom count as beam) */
float viper_rf_jet_rcs(const JetState* t, Vec3 from) {
    const Vec3 d = v3sub(from, t->rb.pos);
    const float r = v3len(d);
    if (r < 1.0f) return VIPER_RF_RCS_NOSE;
    const Vec3 u = qrot_inv(t->rb.q, v3scale(d, 1.0f / r));
    const float f = fmaxf(u.x, 0.0f), a = fminf(u.x, 0.0f);
    return VIPER_RF_RCS_NOSE * f * f + VIPER_RF_RCS_TAIL * a * a + VIPER_RF_RCS_BEAM * (u.y * u.y + u.z * u.z);
}

/* A pulse-Doppler radar removes returns near the ground's own Doppler shift: a target whose radial speed over the ground
 * is small is lost in that filter when the ground (or sea) is in the same beam behind it. */
int viper_rf_world_notch(const ViperWorld* w, const ViperRF* rf, Vec3 radar, Vec3 target, Vec3 target_vel) {
    const Vec3 rel = v3sub(target, radar);
    const float r = v3len(rel);
    if (r < 1.0f) return 0;
    const float notch = rf->notch_ms > 0.0f ? rf->notch_ms : VIPER_RF_NOTCH_MS;
    if (fabsf(v3dot(target_vel, rel)) / r >= notch) return 0;
    const float dx = rel.x, dy = rel.y, D = sqrtf(dx * dx + dy * dy);
    const float ha = -radar.z, hb = -target.z;
    if (D < 1.0f) return hb < ha;
    const float inv2kr = 1.0f / (2.0f * VIPER_K_RADAR * RF_EARTH_R);
    for (int i = 1; i <= (int)(VIPER_RF_CLUTTER_REACH / 200.0f); i++) {
        const float s = D + 200.0f * (float)i, t = s / D;
        const float h = ha + (hb - ha) * t - s * (D - s) * inv2kr;
        if (h <= viper_ground_height(w, radar.x + dx * t, radar.y + dy * t)) return 1;
        if (h > 9000.0f && (hb - ha) / D - (D - 2.0f * s) * inv2kr > 0.0f) return 0;      /* climbing above all terrain */
    }
    return 0;
}

int viper_rf_in_clutter_notch(const ViperEnv* e, Vec3 radar, Vec3 target, Vec3 target_vel) {
    return viper_rf_world_notch(&e->world, &e->rf, radar, target, target_vel);
}

float viper_rf_jam_to_noise(const ViperEnv* e, int team, Vec3 radar, Vec3 target) {
    if (!(e->rf.flags & VIPER_RF_JAMMING)) return 0.0f;
    const Vec3 beam = v3sub(target, radar);
    const float bl = v3len(beam);
    if (bl < 1.0f) return 0.0f;
    const float side = e->rf.sidelobe_db > 0.0f ? e->rf.sidelobe_db : VIPER_RF_SIDELOBE_DB;
    const float eccm = e->rf.eccm_db > 0.0f ? e->rf.eccm_db : VIPER_RF_ECCM_DB;
    float sum = 0.0f;
    for (int k = 0; k < e->n_jets; k++) {
        const JetState* j = &e->jets[k];
        if (!j->alive || j->team == team) continue;
        const float erp = e->rf.jam_erp_w[j->team & 1];
        if (erp <= 0.0f) continue;
        const Vec3 d = v3sub(j->rb.pos, radar);
        const float r = v3len(d);
        if (r < 1.0f) continue;
        const float loss = viper_rf_path_db(e, radar, j->rb.pos, VIPER_RF_LAMBDA_X);
        if (loss >= VIPER_RF_BLOCKED_DB) continue;
        const float gain = VIPER_RF_GAIN_DBI - (v3dot(beam, d) >= cosf(VIPER_RF_BEAM_HALF) * bl * r ? 0.0f : side);
        const float db = 10.0f * log10f(erp / VIPER_RF_JAM_BW_HZ) + gain + 20.0f * log10f(VIPER_RF_LAMBDA_X / (RF_4PI * r))
                         - loss - VIPER_RF_NOISE_DBW_HZ - eccm;
        sum += powf(10.0f, 0.1f * db);
    }
    return sum;
}

/* radar equation relative to a reference range: signal-to-noise falls as range^4 and rises with cross-section; terrain
 * loss counts both ways, the clutter notch and jamming (X band only) take their share.  >= 0 dB: detected. */
float viper_rf_radar_margin_db(const ViperEnv* e, int team, Vec3 radar, float range_1m2, float lambda, Vec3 target,
                               Vec3 target_vel, float rcs) {
    const float r = v3len(v3sub(target, radar));
    if (r < 1.0f) return 100.0f;
    float m = 40.0f * log10f(range_1m2 / r) + 10.0f * log10f(fmaxf(rcs, 1.0e-6f));
    if (m < 0.0f) return m;                                  /* nothing below can raise it: skip the terrain march */
    m -= 2.0f * viper_rf_path_db(e, radar, target, lambda);
    if (m < 0.0f) return m;
    if (viper_rf_in_clutter_notch(e, radar, target, target_vel)) m -= e->rf.clutter_db > 0.0f ? e->rf.clutter_db : VIPER_RF_CLUTTER_DB;
    if (m >= 0.0f && lambda < 0.5f * VIPER_RF_LAMBDA_VHF) {
        const float jn = viper_rf_jam_to_noise(e, team, radar, target);
        if (jn > 0.0f) m -= 10.0f * log10f(1.0f + jn);
    }
    return m;
}

float viper_rf_world_margin_db(const ViperWorld* w, const ViperRF* rf, Vec3 radar, float range_1m2, float lambda, Vec3 target,
                               Vec3 target_vel, float rcs) {
    const float r = v3len(v3sub(target, radar));
    if (r < 1.0f) return 100.0f;
    float m = 40.0f * log10f(range_1m2 / r) + 10.0f * log10f(fmaxf(rcs, 1.0e-6f));
    if (m < 0.0f) return m;
    m -= 2.0f * viper_rf_world_path_db(w, rf, radar, target, lambda);
    if (m < 0.0f) return m;
    if (viper_rf_world_notch(w, rf, radar, target, target_vel)) m -= rf->clutter_db > 0.0f ? rf->clutter_db : VIPER_RF_CLUTTER_DB;
    return m;
}

float viper_rf_rotor_margin_db(const ViperWorld* w, const ViperRF* rf, Vec3 radar, float range_1m2, float lambda, Vec3 hub,
                               Vec3 axis, float tip_speed, float rcs) {
    const Vec3 d = v3sub(hub, radar);
    const float r = v3len(d);
    if (r < 1.0f) return 100.0f;
    float m = 40.0f * log10f(range_1m2 / r) + 10.0f * log10f(fmaxf(rcs, 1.0e-6f));
    if (m < 0.0f) return m;
    m -= 2.0f * viper_rf_world_path_db(w, rf, radar, hub, lambda);
    if (m < 0.0f) return m;
    const float along = v3dot(axis, d) / (r * fmaxf(v3len(axis), 1.0e-6f));
    const float spread = tip_speed * sqrtf(fmaxf(1.0f - along * along, 0.0f));
    const float notch = rf->notch_ms > 0.0f ? rf->notch_ms : VIPER_RF_NOTCH_MS;
    if (spread < notch && viper_rf_world_notch(w, rf, radar, hub, v3(0, 0, 0)))
        m -= rf->clutter_db > 0.0f ? rf->clutter_db : VIPER_RF_CLUTTER_DB;
    return m;
}

float viper_rf_rotor_flash_share(float dwell_s, int blades, float tip_speed, float radius) {
    if (blades < 1 || radius <= 0.0f) return 0.0f;
    const float turns = tip_speed / (6.2831853f * radius);
    return vclampf(dwell_s * turns * (float)blades * (blades & 1 ? 2.0f : 1.0f), 0.0f, 1.0f);
}

int viper_rf_sam_sees(const ViperEnv* e, const SamState* sm, int jet, float lambda) {
    const JetState* j = &e->jets[jet];
    const float mult = (sm->range_mult > 0.0f ? sm->range_mult : 1.0f) * VIPER_UQ_M(e->uq.sam_radar_range_mult);
    const float r0 = lambda > 0.5f * VIPER_RF_LAMBDA_VHF ? VIPER_RF_R0_SAM_VHF : VIPER_RF_R0_SAM_FC;
    const Vec3 radar = v3add(sm->pos, v3(0, 0, -12.0f));
    return viper_rf_radar_margin_db(e, 1, radar, r0 * mult, lambda, j->rb.pos, j->rb.vel, viper_rf_jet_rcs(j, radar)) >= 0.0f;
}

int viper_rf_hears(const ViperEnv* e, Vec3 source, Vec3 listener, float reach, float lambda) {
    const float r = v3len(v3sub(source, listener));
    if (r > reach) return 0;                                 /* one way: signal falls as range^2 */
    if (r < 1.0f) return 1;
    return 20.0f * log10f(reach / r) >= viper_rf_path_db(e, source, listener, lambda);
}

float viper_rf_cloud_path_m(const ViperEnv* e, Vec3 a, Vec3 b) {
    const float base = e->rf.cloud_base_m > 0.0f ? e->rf.cloud_base_m : VIPER_RF_CLOUD_BASE;
    const float top = e->rf.cloud_top_m > 0.0f ? e->rf.cloud_top_m : VIPER_RF_CLOUD_TOP;
    const float ha = -a.z, hb = -b.z, len = v3len(v3sub(b, a));
    if (top <= base) return 0.0f;
    if (fabsf(hb - ha) < 1.0f) return ha > base && ha < top ? len : 0.0f;
    const float t0 = (base - ha) / (hb - ha), t1 = (top - ha) / (hb - ha);
    const float lo = vclampf(fminf(t0, t1), 0.0f, 1.0f), hi = vclampf(fmaxf(t0, t1), 0.0f, 1.0f);
    return (hi - lo) * len;
}

/* signal falls as exp(-beta d) / r^2, so the range of a threshold sensor shrinks by exp(-beta d / 2) */
float viper_rf_optic_factor(const ViperEnv* e, Vec3 a, Vec3 b) {
    if (!viper_rf_on(e, VIPER_RF_CLOUD)) return 1.0f;
    const float beta = e->rf.cloud_beta > 0.0f ? e->rf.cloud_beta : VIPER_RF_CLOUD_BETA;
    return expf(-0.5f * beta * viper_rf_cloud_path_m(e, a, b));
}

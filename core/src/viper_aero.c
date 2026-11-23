/* viper_aero.c - atmosphere, F-16 aerodynamics (table + analytic Mach layer), engine. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_f16_tables.h"

#define DEG2RAD 0.017453293f
#define RAD2DEG 57.29578f

void viper_atmosphere(float h, float* rho, float* T, float* a, float* p) {
    h = vclampf(h, -500.0f, 20000.0f);
    float t, pr;
    if (h < 11000.0f) {
        t = 288.15f - 0.0065f * h;
        pr = 101325.0f * powf(t / 288.15f, 5.25588f);
    } else {
        t = 216.65f;
        pr = 22632.1f * expf(-(h - 11000.0f) / 6341.62f);
    }
    if (rho) *rho = pr / (287.053f * t);
    if (T) *T = t;
    if (a) *a = 20.0468f * sqrtf(t);
    if (p) *p = pr;
}

static inline float tbl(const float* t, int n, float x0, float dx, float x) {
    float f = (x - x0) / dx;
    if (f <= 0.0f) return t[0];
    if (f >= (float)(n - 1)) return t[n - 1];
    int i = (int)f;
    float u = f - (float)i;
    return t[i] + (t[i + 1] - t[i]) * u;
}
#define DTBL(t, adeg) tbl((t), F16_D_N, F16_D_A0, F16_D_DA, (adeg))

float viper_aero_cl_table(float alpha) {
    return tbl(F16_CL, F16_CL_N, F16_CL_A0, F16_CL_DA, alpha * RAD2DEG);
}

/* Mach lift-slope scaling: Prandtl-Glauert (capped) below 0.85, Ackeret above 1.15, smooth between */
static float lift_mach_scale(float M) {
    const float cap = 1.40f;
    if (M < 0.85f) {
        float m = M > 0.85f ? 0.85f : M;
        float f = sqrtf(1.0f - 0.16f) / sqrtf(1.0f - m * m);
        return f < 1.0f ? 1.0f : (f > cap ? cap : f);
    }
    if (M <= 1.15f) {
        /* plateau with a mild transonic dip toward the middle */
        float u = vsmooth(0.85f, 1.15f, M);
        float dip = 0.08f * sinf(3.14159265f * u);
        return cap - dip;
    }
    float f = cap * sqrtf(1.15f * 1.15f - 1.0f) / sqrtf(M * M - 1.0f);
    return f < 0.35f ? 0.35f : f;
}

static float wave_drag(float M) {
    if (M <= F16_WAVE_M[0]) return 0.0f;
    if (M >= F16_WAVE_M[F16_WAVE_N - 1]) return F16_WAVE_CD[F16_WAVE_N - 1];
    for (int i = 0; i < F16_WAVE_N - 1; i++) {
        if (M < F16_WAVE_M[i + 1]) {
            float u = (M - F16_WAVE_M[i]) / (F16_WAVE_M[i + 1] - F16_WAVE_M[i]);
            return F16_WAVE_CD[i] + (F16_WAVE_CD[i + 1] - F16_WAVE_CD[i]) * u;
        }
    }
    return 0.0f;
}

/* pitching moment at zero elevator, alpha in rad (Mach correction applied by caller) */
float viper_aero_cm0(float alpha) {
    float ad = alpha * RAD2DEG;
    float a_eff;
    if (ad > 30.0f) a_eff = 30.0f + 0.3f * (ad - 30.0f);
    else if (ad < -30.0f) a_eff = -30.0f + 0.3f * (ad + 30.0f);
    else a_eff = ad;
    return F16_CM_A0 + F16_CM_SLOPE * a_eff;
}

void viper_aero_eval(const JetState* j, Vec3 vb, Vec3 om, float h_msl, float h_wing_agl,
                     const ViperWorld* w, ViperAeroOut* o) {
    float rho, T, a, p;
    viper_atmosphere(h_msl, &rho, &T, &a, &p);
    float V = v3len(vb);
    float Vs = V < 1.0f ? 1.0f : V;
    float alpha = atan2f(vb.z, vb.x);
    float beta = asinf(vclampf(vb.y / Vs, -1.0f, 1.0f));
    float mach = V / a;
    float qbar = 0.5f * rho * V * V;

    float ca = cosf(alpha), sa = sinf(alpha);
    float ad = vclampf(alpha * RAD2DEG, -20.0f, 90.0f);
    float bd = vclampf(beta * RAD2DEG, -30.0f, 30.0f);
    float sb = j->speedbrake, gp = j->gear_pos;

    /* rates nondimensionalised */
    float pb = om.x * F16_B / (2.0f * Vs);
    float qb = om.y * F16_CBAR / (2.0f * Vs);
    float rb = om.z * F16_B / (2.0f * Vs);

    /* ground effect (McCormick): reduces induced drag, adds modest lift near the ground */
    float ge_w = 1.0f - vclampf(h_wing_agl / F16_B, 0.0f, 1.0f);
    float hh = 16.0f * (h_wing_agl < 0.1f ? 0.1f : h_wing_agl) / F16_B;
    float phi = (hh * hh) / (1.0f + hh * hh);
    float ind_factor = 1.0f - ge_w * (1.0f - phi);

    /* lift */
    float gM = lift_mach_scale(mach);
    float cl = tbl(F16_CL, F16_CL_N, F16_CL_A0, F16_CL_DA, ad) * gM;
    cl += F16_CZQ * qb * (gM > 1.0f ? 1.0f : gM);
    cl *= 1.0f + 0.12f * ge_w * (1.0f - phi);

    /* drag */
    float k = vlerpf(0.12f, 0.22f, vsmooth(1.0f, 1.4f, mach));
    float sin2 = sa * sa;
    float cd_sep = 1.05f * sin2 * vsmooth(8.0f, 35.0f, fabsf(ad));
    float cd = F16_CD0 + wave_drag(mach) + k * cl * cl * ind_factor + cd_sep
             + 0.0030f * (float)j->n_stores + 0.020f * gp + 0.045f * sb;
    cd *= w->preset.drag_mult;

    float cx = -cd * ca + cl * sa;
    float cz = -cd * sa - cl * ca;

    /* lateral-directional */
    float dr30 = j->dr * RAD2DEG / 30.0f;
    float da20 = j->da * RAD2DEG / 20.0f;
    float de_deg = j->de * RAD2DEG;
    float cy = F16_CYB * bd + F16_CYDR * dr30 + DTBL(F16_CYP, ad) * pb + DTBL(F16_CYR, ad) * rb;
    float cl_r = DTBL(F16_CLB, ad) * bd + DTBL(F16_CLDA, ad) * da20 + DTBL(F16_CLDR, ad) * dr30
               + DTBL(F16_CLP, ad) * pb + DTBL(F16_CLR, ad) * rb;
    float cn = DTBL(F16_CNB, ad) * bd + DTBL(F16_CNDA, ad) * da20 + DTBL(F16_CNDR, ad) * dr30
             + DTBL(F16_CNP, ad) * pb + DTBL(F16_CNR, ad) * rb;

    /* pitch: aerodynamic centre moves aft supersonically (more stable, less elevator authority) */
    float sup = vsmooth(0.9f, 1.3f, mach);
    float cm0 = viper_aero_cm0(alpha);
    float cm = F16_CM_A0 + (cm0 - F16_CM_A0) * (1.0f + 0.6f * sup)
             + F16_CMDE * de_deg / (1.0f + 0.4f * sup)
             + DTBL(F16_CMQ, ad) * qb;

    float qS = qbar * F16_S;
    o->F = v3(qS * cx, qS * cy, qS * cz);
    o->M = v3(qS * F16_B * cl_r, qS * F16_CBAR * cm, qS * F16_B * cn);
    o->alpha = alpha; o->beta = beta; o->V = V; o->mach = mach; o->qbar = qbar; o->cl = cl; o->rho = rho;
}

/* ---- engine ---- */
static float thrust_dry(float sigma, float M) {
    float m = M > 2.2f ? 2.2f : M;
    return F16_T_MIL_SL * powf(sigma, 0.7f) * (1.0f - 0.25f * m + 0.35f * m * m);
}
static float thrust_wet(float sigma, float M) {
    float m = M > 2.2f ? 2.2f : M;
    return F16_T_AB_SL * powf(sigma, 0.75f) * (1.0f + 0.25f * m);
}

float viper_engine_thrust(const JetState* j, float rho, float mach, const ViperWorld* w) {
    float sigma = rho / 1.225f;
    float td = thrust_dry(sigma, mach);
    float tw = thrust_wet(sigma, mach);
    if (tw < td) tw = td;
    float dry = td * (0.06f + 0.94f * j->power);
    float t = dry + j->ab * (tw - dry);
    return t * w->preset.thrust_mult;
}

/* kg/s: TSFC ~ 22.7 mg/N/s dry, 54 mg/N/s wet */
float viper_engine_fuel_flow(const JetState* j, float t_dry, float t_wet) {
    (void)t_dry;
    float wet_part = j->ab * 54.0e-6f * t_wet;
    float dry_part = (1.0f - j->ab) * 22.7e-6f * t_wet;
    return wet_part + dry_part;
}

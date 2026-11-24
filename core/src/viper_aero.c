/* viper_aero.c - atmosphere, NASA TP-1538 F-16 aerodynamics, engine. */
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

typedef struct { int lo; float u; } TablePoint;

static TablePoint table_point(const float* axis, int count, float x) {
    TablePoint p;
    if (x <= axis[0]) { p.lo = 0; p.u = 0.0f; return p; }
    if (x >= axis[count - 1]) { p.lo = count - 2; p.u = 1.0f; return p; }
    /* axes are (nearly) uniform: jump to the expected cell, then correct locally - O(1) instead of a scan */
    int lo = (int)((x - axis[0]) * ((float)(count - 1) / (axis[count - 1] - axis[0])));
    if (lo > count - 2) lo = count - 2;
    while (lo > 0 && x < axis[lo]) lo--;
    while (lo < count - 2 && x > axis[lo + 1]) lo++;
    p.lo = lo;
    p.u = (x - axis[lo]) / (axis[lo + 1] - axis[lo]);
    return p;
}

static float table_lerp(float a, float b, float u) { return a + (b - a) * u; }

static float table_1d(const float* values, TablePoint x) {
    return table_lerp(values[x.lo], values[x.lo + 1], x.u);
}

/* Matrices are row-major [alpha][beta], or [alpha][deflection] for dCm_ds. */
static float table_2d(const float* values, int nx, TablePoint x, TablePoint y) {
    int i00 = y.lo * nx + x.lo;
    float a = table_lerp(values[i00], values[i00 + 1], x.u);
    float b = table_lerp(values[i00 + nx], values[i00 + nx + 1], x.u);
    return table_lerp(a, b, y.u);
}

/* Three-dimensional tables are row-major [deflection][alpha][beta]. */
static float table_3d(const float* values, int ny, int nx, TablePoint x, TablePoint y, TablePoint z) {
    int slice = ny * nx;
    int i00 = z.lo * slice + y.lo * nx + x.lo;
    float a = table_lerp(values[i00], values[i00 + 1], x.u);
    float b = table_lerp(values[i00 + nx], values[i00 + nx + 1], x.u);
    float c = table_lerp(values[i00 + slice], values[i00 + slice + 1], x.u);
    float d = table_lerp(values[i00 + slice + nx], values[i00 + slice + nx + 1], x.u);
    return table_lerp(table_lerp(a, b, y.u), table_lerp(c, d, y.u), z.u);
}

static float lef_norm_at(float alpha_deg, float qbar, float rho) {
    float density = fmaxf(rho, 1.0e-6f);
    float dlef = vclampf(1.38f * alpha_deg -
        9.05f * qbar * 1.225f / (101325.0f * density) + 1.45f, 0.0f, 25.0f);
    return 1.0f - dlef / 25.0f;
}

static float table_cm(float alpha_deg, float de_deg) {
    TablePoint alpha = table_point(F16_AERO_ALPHA1, 20, vclampf(alpha_deg, -20.0f, 90.0f));
    TablePoint beta0 = table_point(F16_AERO_BETA, 19, 0.0f);
    TablePoint de = table_point(F16_AERO_DE1, 5, vclampf(de_deg, -25.0f, 25.0f));
    TablePoint de0 = table_point(F16_AERO_DE1, 5, 0.0f);
    TablePoint de3_0 = table_point(F16_AERO_DE3, 7, 0.0f);
    float cm = table_3d(&F16_AERO_CM[0][0][0], 20, 19, beta0, alpha, de);
    cm += table_1d(F16_AERO_DCM, alpha);
    cm += table_2d(&F16_AERO_DCM_DS[0][0], 7, de3_0, alpha);
    (void)de0;
    return cm;
}

static float table_cm_state(float alpha_deg, float de_deg, float qbar, float rho) {
    TablePoint alpha = table_point(F16_AERO_ALPHA1, 20, vclampf(alpha_deg, -20.0f, 90.0f));
    TablePoint alpha_lef = table_point(F16_AERO_ALPHA2, 14, vclampf(alpha_deg, -20.0f, 45.0f));
    TablePoint beta0 = table_point(F16_AERO_BETA, 19, 0.0f);
    TablePoint de = table_point(F16_AERO_DE1, 5, vclampf(de_deg, -25.0f, 25.0f));
    TablePoint de0 = table_point(F16_AERO_DE1, 5, 0.0f);
    TablePoint de3 = table_point(F16_AERO_DE3, 7, vclampf(de_deg, -25.0f, 25.0f));
    float cm0 = table_3d(&F16_AERO_CM[0][0][0], 20, 19, beta0, alpha, de);
    float cm_de0 = table_3d(&F16_AERO_CM[0][0][0], 20, 19, beta0, alpha, de0);
    float cm_lef = table_2d(&F16_AERO_CM_LEF[0][0], 19, beta0, alpha_lef) - cm_de0;
    float cz0 = table_3d(&F16_AERO_CZ[0][0][0], 20, 19, beta0, alpha, de);
    float cz_de0 = table_3d(&F16_AERO_CZ[0][0][0], 20, 19, beta0, alpha, de0);
    float cz_lef = table_2d(&F16_AERO_CZ_LEF[0][0], 19, beta0, alpha_lef) - cz_de0;
    float lef_norm = lef_norm_at(alpha_deg, qbar, rho);
    float cz = cz0 + cz_lef * lef_norm;
    float cm = cm0 + cz * (0.35f - 0.35f) + cm_lef * lef_norm;
    cm += table_1d(F16_AERO_DCM, alpha);
    cm += table_2d(&F16_AERO_DCM_DS[0][0], 7, de3, alpha);
    return cm;
}

float viper_aero_cl_table(float alpha_rad) {
    float alpha_deg = vclampf(alpha_rad * RAD2DEG, -20.0f, 90.0f);
    TablePoint alpha = table_point(F16_AERO_ALPHA1, 20, alpha_deg);
    TablePoint beta0 = table_point(F16_AERO_BETA, 19, 0.0f);
    TablePoint de0 = table_point(F16_AERO_DE1, 5, 0.0f);
    float cx = table_3d(&F16_AERO_CX[0][0][0], 20, 19, beta0, alpha, de0);
    float cz = table_3d(&F16_AERO_CZ[0][0][0], 20, 19, beta0, alpha, de0);
    return cx * sinf(alpha_rad) - cz * cosf(alpha_rad);
}

float viper_aero_cl_at(float alpha_rad, float qbar, float rho) {
    float alpha_deg = vclampf(alpha_rad * RAD2DEG, -20.0f, 90.0f);
    float alpha_lef_deg = vclampf(alpha_deg, -20.0f, 45.0f);
    TablePoint alpha = table_point(F16_AERO_ALPHA1, 20, alpha_deg);
    TablePoint alpha_lef = table_point(F16_AERO_ALPHA2, 14, alpha_lef_deg);
    TablePoint beta0 = table_point(F16_AERO_BETA, 19, 0.0f);
    TablePoint de0 = table_point(F16_AERO_DE1, 5, 0.0f);
    float cx0 = table_3d(&F16_AERO_CX[0][0][0], 20, 19, beta0, alpha, de0);
    float cz0 = table_3d(&F16_AERO_CZ[0][0][0], 20, 19, beta0, alpha, de0);
    float cx_lef = table_2d(&F16_AERO_CX_LEF[0][0], 19, beta0, alpha_lef) - cx0;
    float cz_lef = table_2d(&F16_AERO_CZ_LEF[0][0], 19, beta0, alpha_lef) - cz0;
    float lef_norm = lef_norm_at(alpha_deg, qbar, rho);
    float cx = cx0 + cx_lef * lef_norm;
    float cz = cz0 + cz_lef * lef_norm;
    return cx * sinf(alpha_rad) - cz * cosf(alpha_rad);
}

float viper_aero_cm_at(float alpha_rad, float de_rad) {
    return table_cm(alpha_rad * RAD2DEG, de_rad * RAD2DEG);
}

float viper_aero_cm_at_state(float alpha_rad, float de_rad, float qbar, float rho) {
    return table_cm_state(alpha_rad * RAD2DEG, de_rad * RAD2DEG, qbar, rho);
}

float viper_aero_cm0(float alpha_rad) {
    return table_cm(alpha_rad * RAD2DEG, 0.0f);
}

void viper_aero_eval(const JetState* j, Vec3 vb, Vec3 om, float h_msl, float h_wing_agl,
                     const ViperWorld* w, ViperAeroOut* o) {
    float rho, T, a, p;
    viper_atmosphere(h_msl, &rho, &T, &a, &p);
    rho *= vclampf(w->preset.density_mult, 0.75f, 1.25f);
    float V = v3len(vb);
    float Vs = V < 1.0f ? 1.0f : V;
    float alpha = atan2f(vb.z, vb.x);
    float beta = asinf(vclampf(vb.y / Vs, -1.0f, 1.0f));
    float mach = V / a;
    float qbar = 0.5f * rho * V * V;
    float ad = vclampf(alpha * RAD2DEG, -20.0f, 90.0f);
    float bd = vclampf(beta * RAD2DEG, -30.0f, 30.0f);
    float de_deg = vclampf(j->de * RAD2DEG, -25.0f, 25.0f);
    float da20 = j->da * RAD2DEG / 21.5f;
    float dr30 = j->dr * RAD2DEG / 30.0f;

    TablePoint a1 = table_point(F16_AERO_ALPHA1, 20, ad);
    TablePoint a2 = table_point(F16_AERO_ALPHA2, 14, vclampf(ad, -20.0f, 45.0f));
    TablePoint b = table_point(F16_AERO_BETA, 19, bd);
    TablePoint d1 = table_point(F16_AERO_DE1, 5, de_deg);
    TablePoint d2 = table_point(F16_AERO_DE2, 3, de_deg);
    TablePoint d3 = table_point(F16_AERO_DE3, 7, de_deg);
    TablePoint d10 = table_point(F16_AERO_DE1, 5, 0.0f);
    TablePoint d20 = table_point(F16_AERO_DE2, 3, 0.0f);

    /* NASA's leading-edge-flap schedule and coefficient correction. */
    float q_ratio = qbar * 1.225f / (101325.0f * fmaxf(rho, 1.0e-6f));
    float dlef = vclampf(1.38f * ad - 9.05f * q_ratio + 1.45f, 0.0f, 25.0f);
    float lef_norm = 1.0f - dlef / 25.0f;

    float pb = om.x * F16_B / (2.0f * Vs);
    float qb = om.y * F16_CBAR / (2.0f * Vs);
    float rb = om.z * F16_B / (2.0f * Vs);

    float cx0 = table_3d(&F16_AERO_CX[0][0][0], 20, 19, b, a1, d1);
    float cx_de0 = table_3d(&F16_AERO_CX[0][0][0], 20, 19, b, a1, d10);
    float cx_lef = table_2d(&F16_AERO_CX_LEF[0][0], 19, b, a2) - cx_de0;
    float cxq = table_1d(F16_AERO_CXQ, a1) + table_1d(F16_AERO_DCXQ_LEF, a2) * lef_norm;
    float cx = cx0 + cx_lef * lef_norm + (F16_CBAR / (2.0f * Vs)) * cxq * qb;

    float cz0 = table_3d(&F16_AERO_CZ[0][0][0], 20, 19, b, a1, d1);
    float cz_de0 = table_3d(&F16_AERO_CZ[0][0][0], 20, 19, b, a1, d10);
    float cz_lef = table_2d(&F16_AERO_CZ_LEF[0][0], 19, b, a2) - cz_de0;
    float czq = table_1d(F16_AERO_CZQ, a1) + table_1d(F16_AERO_DCZQ_LEF, a2) * lef_norm;
    float cz = cz0 + cz_lef * lef_norm + (F16_CBAR / (2.0f * Vs)) * czq * qb;

    float cy0 = table_2d(&F16_AERO_CY[0][0], 19, b, a1);
    float cy_lef0 = table_2d(&F16_AERO_CY_LEF[0][0], 19, b, a2);
    float cy_da20 = table_2d(&F16_AERO_CY_DA20[0][0], 19, b, a1) - cy0;
    float cy_da20lef = table_2d(&F16_AERO_CY_DA20LEF[0][0], 19, b, a2) - cy_lef0 - cy_da20;
    float cy_dr30 = table_2d(&F16_AERO_CY_DR30[0][0], 19, b, a1) - cy0;
    float cy = cy0 + (cy_lef0 - cy0) * lef_norm
             + (cy_da20 + cy_da20lef * lef_norm) * da20 + cy_dr30 * dr30
             + (F16_B / (2.0f * Vs)) * (table_1d(F16_AERO_CYR, a1) + table_1d(F16_AERO_DCYR_LEF, a2) * lef_norm) * rb
             + (F16_B / (2.0f * Vs)) * (table_1d(F16_AERO_CYP, a1) + table_1d(F16_AERO_DCYP_LEF, a2) * lef_norm) * pb
             + 0.0025f * j->store_asym;

    float cm0 = table_3d(&F16_AERO_CM[0][0][0], 20, 19, b, a1, d1);
    float cm_de0 = table_3d(&F16_AERO_CM[0][0][0], 20, 19, b, a1, d10);
    float cm_lef = table_2d(&F16_AERO_CM_LEF[0][0], 19, b, a2) - cm_de0;
    float cm = cm0 + cm_lef * lef_norm
             + (F16_CBAR / (2.0f * Vs)) * (table_1d(F16_AERO_CMQ, a1) + table_1d(F16_AERO_DCMQ_LEF, a2) * lef_norm) * qb
             + table_1d(F16_AERO_DCM, a1)
             + table_2d(&F16_AERO_DCM_DS[0][0], 7, d3, a1);

    float cl0 = table_3d(&F16_AERO_CL[0][0][0], 20, 19, b, a1, d2);
    float cl_de0 = table_3d(&F16_AERO_CL[0][0][0], 20, 19, b, a1, d20);
    float cl_lef0 = table_2d(&F16_AERO_CL_LEF[0][0], 19, b, a2);
    float cl_da20 = table_2d(&F16_AERO_CL_DA20[0][0], 19, b, a1) - cl_de0;
    float cl_da20lef = table_2d(&F16_AERO_CL_DA20LEF[0][0], 19, b, a2) - cl_lef0 - cl_da20;
    float cl_dr30 = table_2d(&F16_AERO_CL_DR30[0][0], 19, b, a1) - cl_de0;
    float cl_roll = cl0 + (cl_lef0 - cl_de0) * lef_norm
                  + (cl_da20 + cl_da20lef * lef_norm) * da20 + cl_dr30 * dr30
                  + (F16_B / (2.0f * Vs)) * (table_1d(F16_AERO_CLR, a1) + table_1d(F16_AERO_DCLR_LEF, a2) * lef_norm) * rb
                  + (F16_B / (2.0f * Vs)) * (table_1d(F16_AERO_CLP, a1) + table_1d(F16_AERO_DCLP_LEF, a2) * lef_norm) * pb
                  + table_1d(F16_AERO_DCLBETA, a1) * bd;

    float cn0 = table_3d(&F16_AERO_CN[0][0][0], 20, 19, b, a1, d2);
    float cn_de0 = table_3d(&F16_AERO_CN[0][0][0], 20, 19, b, a1, d20);
    float cn_lef0 = table_2d(&F16_AERO_CN_LEF[0][0], 19, b, a2);
    float cn_da20 = table_2d(&F16_AERO_CN_DA20[0][0], 19, b, a1) - cn_de0;
    float cn_da20lef = table_2d(&F16_AERO_CN_DA20LEF[0][0], 19, b, a2) - cn_lef0 - cn_da20;
    float cn_dr30 = table_2d(&F16_AERO_CN_DR30[0][0], 19, b, a1) - cn_de0;
    float cn = cn0 + (cn_lef0 - cn_de0) * lef_norm
             - cy * (0.35f - 0.35f) * (F16_CBAR / F16_B)
             + (cn_da20 + cn_da20lef * lef_norm) * da20 + cn_dr30 * dr30
             + (F16_B / (2.0f * Vs)) * (table_1d(F16_AERO_CNR, a1) + table_1d(F16_AERO_DCNR_LEF, a2) * lef_norm) * rb
             + (F16_B / (2.0f * Vs)) * (table_1d(F16_AERO_CNP, a1) + table_1d(F16_AERO_DCNP_LEF, a2) * lef_norm) * pb
             + table_1d(F16_AERO_DCNBETA, a1) * bd + 0.012f * j->store_asym;

    /* Convert the tabulated body-axis force to wind axes for stores, gear,
       speedbrake, and the existing ground-effect layer. */
    float ca = cosf(alpha), sa = sinf(alpha);
    float cd = -cx * ca - cz * sa;
    float cl = cx * sa - cz * ca;
    float ge_w = 1.0f - vclampf(h_wing_agl / F16_B, 0.0f, 1.0f);
    float hh = 16.0f * fmaxf(h_wing_agl, 0.1f) / F16_B;
    float phi = (hh * hh) / (1.0f + hh * hh);
    float ind_factor = 1.0f - ge_w * (1.0f - phi);
    cd -= 0.12f * cl * cl * (1.0f - ind_factor);
    cl *= 1.0f + 0.12f * ge_w * (1.0f - phi);
    cd += 0.0030f * (float)j->n_stores * j->stores_drag_mult + 0.020f * j->gear_pos + 0.045f * j->speedbrake;
    cd *= w->preset.drag_mult;
    cx = -cd * ca + cl * sa;
    cz = -cd * sa - cl * ca;

    float qS = qbar * F16_S;
    cm += (j->cg_offset_m / F16_CBAR) * cl;
    o->F = v3(qS * cx, qS * cy, qS * cz);
    o->M = v3(qS * F16_B * cl_roll, qS * F16_CBAR * cm, qS * F16_B * cn);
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
    return t * w->preset.thrust_mult * j->thrust_health;
}

/* kg/s: TSFC ~ 22.7 mg/N/s dry, 54 mg/N/s wet */
float viper_engine_fuel_flow(const JetState* j, float t_dry, float t_wet) {
    (void)t_dry;
    float wet_part = j->ab * 54.0e-6f * t_wet;
    float dry_part = (1.0f - j->ab) * 22.7e-6f * t_wet;
    return wet_part + dry_part;
}

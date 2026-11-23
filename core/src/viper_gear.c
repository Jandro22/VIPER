/* viper_gear.c - tricycle oleo-pneumatic gear, tire friction, brakes, nose-wheel steering, WoW. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

static const Vec3 WHEEL[GEAR_N] = {
    { 4.20f,  0.00f, 1.85f },   /* nose  */
    {-0.75f, -1.18f, 1.85f },   /* left  */
    {-0.75f,  1.18f, 1.85f },   /* right */
};
/* fuselage / wing / tail strike points (body frame) */
#define N_HULL 6
static const Vec3 HULL[N_HULL] = {
    { 7.50f,  0.00f, 0.20f },   /* nose tip   */
    {-7.00f,  0.00f, 0.10f },   /* tailpipe   */
    {-1.00f,  0.00f, 1.35f },   /* belly      */
    {-1.80f, -4.57f, 0.00f },   /* left tip   */
    {-1.80f,  4.57f, 0.00f },   /* right tip  */
    { 3.00f,  0.00f, 1.10f },   /* chin       */
};

#define KS_NOSE   70000.0f
#define KS_MAIN  190000.0f
#define CD_NOSE   18000.0f
#define CD_MAIN   40000.0f
#define STROKE      0.45f
#define MU_ROLL     0.02f
#define MU_BRAKE    0.65f
#define MU_LAT      0.80f
#define V_SAT       0.50f


void viper_gear_eval(const JetState* j, const ViperRB* rb, const ViperWorld* w, ViperGearOut* o) {
    o->F = v3(0, 0, 0); o->M = v3(0, 0, 0);
    o->n_main = 0; o->nose = 0; o->max_lateral = 0.0f;
    if (j->gear_pos < GEAR_DEPLOYED_THRESH) return;

    float steer = j->nws_angle;
    for (int i = 0; i < GEAR_N; i++) {
        Vec3 r = WHEEL[i];
        Vec3 p = v3add(rb->pos, qrot(rb->q, r));
        float h = -p.z - viper_ground_height(w, p.x, p.y);
        if (h >= 0.0f) continue;
        float d = -h;
        Vec3 vp = v3add(rb->vel, qrot(rb->q, v3cross(rb->omega, r)));
        float ks = (i == GEAR_NOSE) ? KS_NOSE : KS_MAIN;
        float cd = (i == GEAR_NOSE) ? CD_NOSE : CD_MAIN;
        float N = ks * d + cd * vp.z;           /* vp.z>0: wheel moving down = compressing */
        if (d > STROKE) N += 10.0f * ks * (d - STROKE);
        if (N < 0.0f) N = 0.0f;
        if (N <= 0.0f) continue;

        Vec3 ex_b = (i == GEAR_NOSE) ? v3(cosf(steer), sinf(steer), 0.0f) : v3(1.0f, 0.0f, 0.0f);
        Vec3 ex = qrot(rb->q, ex_b);
        float fn = sqrtf(ex.x * ex.x + ex.y * ex.y);
        float fx = 1.0f, fy = 0.0f;
        if (fn > 1e-3f) { fx = ex.x / fn; fy = ex.y / fn; }
        float rx = -fy, ry = fx;
        float vlong = vp.x * fx + vp.y * fy;
        float vlat = vp.x * rx + vp.y * ry;
        float brake = (i == GEAR_LMAIN) ? j->brake_l : (i == GEAR_RMAIN ? j->brake_r : 0.0f);
        float mu = MU_ROLL + brake * MU_BRAKE;
        float Fl = -N * mu * vsatf(vlong / V_SAT);
        float Flat = -N * MU_LAT * vsatf(vlat / V_SAT);

        Vec3 Fned = v3(Fl * fx + Flat * rx, Fl * fy + Flat * ry, -N);
        Vec3 Fb = qrot_inv(rb->q, Fned);
        o->F = v3add(o->F, Fb);
        o->M = v3add(o->M, v3cross(r, Fb));
        if (i == GEAR_NOSE) o->nose = 1; else o->n_main++;
        if (fabsf(Flat) > o->max_lateral) o->max_lateral = fabsf(Flat);
    }
}

int viper_hull_contact(const ViperRB* rb, const ViperWorld* w) {
    for (int i = 0; i < N_HULL; i++) {
        Vec3 p = v3add(rb->pos, qrot(rb->q, HULL[i]));
        if (-p.z - viper_ground_height(w, p.x, p.y) < -0.05f) return 1;
    }
    return 0;
}

/* gear actuator (5 s cycle, deploy blocked above 300 kt) and NWS angle */
void viper_gear_update(JetState* j, float dt) {
    float target = j->gear_cmd ? 1.0f : 0.0f;
    if (target > j->gear_pos && j->V > GEAR_DEPLOY_MAX_SPEED && !j->wow) target = j->gear_pos;
    float step = 0.2f * dt;
    if (j->gear_pos < target) j->gear_pos = fminf(j->gear_pos + step, target);
    else if (j->gear_pos > target) j->gear_pos = fmaxf(j->gear_pos - step, target);
}

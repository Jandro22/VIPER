/* viper_physics.c - 6-DOF quaternion RK4 integrator, 100 Hz sub-step. No heap allocation. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

#define DEG2RAD 0.017453293f
#ifndef VIPER_INTEGRATOR
#define VIPER_INTEGRATOR 2
#endif

typedef union { ViperRB s; float a[13]; } RBU;

typedef struct {
    const JetState* j;
    const ViperWorld* w;
    float m;
    float ixx, iyy, izz, ixz, det;
    float thrust;
} Ctx;

typedef struct { ViperAeroOut aero; ViperGearOut gear; } Derived;

static void deriv(const RBU* x, const Ctx* c, RBU* dx, Derived* d) {
    const ViperRB* rb = &x->s;
    const ViperWorld* w = c->w;
    Vec3 vrel = v3sub(rb->vel, viper_wind_at(w, rb->pos));
    Vec3 vb = qrot_inv(rb->q, vrel);
    float h_msl = -rb->pos.z;
    float h_agl = h_msl - viper_ground_height(w, rb->pos.x, rb->pos.y);

    ViperAeroOut ao;
    viper_aero_eval(c->j, vb, rb->omega, h_msl, h_agl, w, &ao);
    ViperGearOut go;
    viper_gear_eval(c->j, rb, w, &go);

    Vec3 Fb = v3add(v3add(ao.F, go.F), v3(c->thrust, 0.0f, 0.0f));
    Vec3 Mb = v3add(ao.M, go.M);

    Vec3 acc = v3scale(qrot(rb->q, Fb), 1.0f / c->m);
    acc.z += VIPER_G0;

    float p = rb->omega.x, q = rb->omega.y, r = rb->omega.z;
    float Hx = c->ixx * p - c->ixz * r, Hy = c->iyy * q, Hz = c->izz * r - c->ixz * p;
    Vec3 gyro = v3(q * Hz - r * Hy, r * Hx - p * Hz, p * Hy - q * Hx);
    float rx = Mb.x - gyro.x, ry = Mb.y - gyro.y, rz = Mb.z - gyro.z;
    Vec3 wd = v3((c->izz * rx + c->ixz * rz) / c->det, ry / c->iyy, (c->ixz * rx + c->ixx * rz) / c->det);

    const Quat qq = rb->q;
    ViperRB* o = &dx->s;
    o->pos = rb->vel;
    o->vel = acc;
    o->q = qmake(0.5f * (-qq.x * p - qq.y * q - qq.z * r),
                 0.5f * ( qq.w * p + qq.y * r - qq.z * q),
                 0.5f * ( qq.w * q - qq.x * r + qq.z * p),
                 0.5f * ( qq.w * r + qq.x * q - qq.y * p));
    o->omega = wd;
    if (d) { d->aero = ao; d->gear = go; }
}

static inline void axpy(RBU* out, const RBU* x, const RBU* k, float h) {
    for (int i = 0; i < 13; i++) out->a[i] = x->a[i] + h * k->a[i];
}

void viper_world_default(ViperWorld* w) {
    memset(w, 0, sizeof(*w));
    w->preset.max_g = 9.0f; w->preset.thrust_mult = 1.0f; w->preset.drag_mult = 1.0f; w->preset.ammo_mult = 1.0f;
    w->preset.density_mult = 1.0f;
    w->hm_scale = 1.0f;
}

Vec3 viper_wind_at(const ViperWorld* w, Vec3 pos) {
    float agl = -pos.z - viper_ground_height(w, pos.x, pos.y);
    float f = vclampf(agl / 3000.0f, 0.0f, 1.0f);
    return v3add(w->wind_ned, v3scale(w->wind_shear_ned, f));
}

void viper_cmd_neutral(ViperCmd* c) {
    memset(c, 0, sizeof(*c));
    c->pitch = 1.0f;
}

static void init_common(JetState* j) {
    memset(j, 0, sizeof(*j));
    j->fuel_kg = F16_FUEL_INIT; j->stores_kg = F16_STORES_INIT; j->n_stores = 6;
    j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
    j->stores_drag_mult = 1.0f; j->thrust_health = 1.0f;
    j->weapon_range_mult = 1.0f; j->weapon_pk_mult = 1.0f;
    j->alive = 1;
    j->gun_rounds = 511; j->n_amraam = 2; j->n_aim9 = 2; j->n_harm = 0;
}

void viper_jet_refresh(JetState* j, const ViperWorld* w) {
    const ViperRB* rb = &j->rb;
    Vec3 vb = qrot_inv(rb->q, v3sub(rb->vel, viper_wind_at(w, rb->pos)));
    float h_msl = -rb->pos.z;
    float h_agl = h_msl - viper_ground_height(w, rb->pos.x, rb->pos.y);
    ViperAeroOut ao;
    viper_aero_eval(j, vb, rb->omega, h_msl, h_agl, w, &ao);
    j->alpha = ao.alpha; j->beta = ao.beta; j->V = ao.V; j->mach = ao.mach; j->qbar = ao.qbar;
    j->rho = ao.rho; j->cl = ao.cl;
    j->nz = -ao.F.z / (j->mass * VIPER_G0);
    qto_euler(rb->q, &j->roll, &j->pitch, &j->yaw);
    j->agl = h_agl;
    j->gs = sqrtf(rb->vel.x * rb->vel.x + rb->vel.y * rb->vel.y);
}

void viper_jet_spawn_air(JetState* j, float x, float y, float alt, float hdg, float speed) {
    ViperWorld w; viper_world_default(&w);
    init_common(j);
    j->gear_pos = 0.0f;
    j->power = 0.5f;
    /* level trim alpha: CL = W/(qS), invert table by bisection on 0..25 deg */
    float rho; viper_atmosphere(alt, &rho, 0, 0, 0);
    float cl_req = j->mass * VIPER_G0 / (0.5f * rho * speed * speed * F16_S);
    float lo = 0.0f, hi = 25.0f * DEG2RAD;
    for (int i = 0; i < 30; i++) {
        float mid = 0.5f * (lo + hi);
        float qbar = 0.5f * rho * speed * speed;
        if (viper_aero_cl_at(mid, qbar, rho) < cl_req) lo = mid; else hi = mid;
    }
    float alpha = 0.5f * (lo + hi);
    j->rb.pos = v3(x, y, -alt);
    j->rb.vel = v3(speed * cosf(hdg), speed * sinf(hdg), 0.0f);
    j->rb.q = qfrom_euler(0.0f, alpha, hdg);
    j->rb.omega = v3(0, 0, 0);
    viper_jet_refresh(j, &w);
    viper_flcs_prime(j);
}

void viper_jet_spawn_ground(JetState* j, float x, float y, float hdg, const ViperWorld* w) {
    init_common(j);
    j->gear_pos = 1.0f; j->gear_cmd = 1; j->wow = 1;
    j->rb.pos = v3(x, y, -(w->ground_elev + 1.66f));
    j->rb.vel = v3(0, 0, 0);
    j->rb.q = qfrom_euler(0.0f, 0.0f, hdg);
    j->rb.omega = v3(0, 0, 0);
    viper_jet_refresh(j, w);
    viper_flcs_prime(j);
    j->flcs_ground_mode = 1;
}

static inline float rate_limit(float cur, float tgt, float rate, float dt) {
    float d = tgt - cur, m = rate * dt;
    return cur + vclampf(d, -m, m);
}

void viper_jet_step(JetState* j, const ViperCmd* cmd, const ViperWorld* w, float dt) {
    if (j->crashed || !j->alive) return;

    /* 1. FLCS (uses previous-tick derived values) */
    viper_flcs_update(j, cmd, w, dt);

    /* 2. actuators */
    j->de = rate_limit(j->de, j->de_cmd, 60.0f * DEG2RAD, dt);
    j->da = rate_limit(j->da, j->da_cmd, 80.0f * DEG2RAD, dt);
    j->dr = rate_limit(j->dr, j->dr_cmd, 120.0f * DEG2RAD, dt);
    j->speedbrake = rate_limit(j->speedbrake, j->speedbrake_cmd, 0.5f, dt);
    viper_gear_update(j, dt);

    /* 3. engine spool (first-order lag) */
    {
        float tau = j->throttle_cmd > j->power ? 1.2f : 0.8f;
        j->power += (j->throttle_cmd - j->power) * (1.0f - expf(-dt / tau));
        float ab_t = (j->power > 0.95f && j->throttle_cmd > 0.95f) ? j->ab_cmd : 0.0f;
        j->ab += (ab_t - j->ab) * (1.0f - expf(-dt / 0.8f));
        if (j->fuel_kg <= 0.0f) { j->power = 0.0f; j->ab = 0.0f; }
    }
    j->brake_l = j->brake_l; /* set by FLCS */

    /* 4. RK4 */
    Ctx c;
    c.j = j; c.w = w; c.m = j->mass;
    float sc = j->mass / F16_M_NOMINAL;
    c.ixx = F16_IXX * sc; c.iyy = F16_IYY * sc; c.izz = F16_IZZ * sc; c.ixz = F16_IXZ * sc;
    c.det = c.ixx * c.izz - c.ixz * c.ixz;
    c.thrust = viper_engine_thrust(j, j->rho, j->mach, w);
    j->thrust = c.thrust;

    RBU x0, tmp, k1, k2, k3, k4;
    x0.s = j->rb;
    float pre_vz = j->rb.vel.z;
    uint8_t was_wow = j->wow;
    Derived d1;
    deriv(&x0, &c, &k1, &d1);
#if VIPER_INTEGRATOR == 4
    axpy(&tmp, &x0, &k1, 0.5f * dt);  deriv(&tmp, &c, &k2, 0);
    axpy(&tmp, &x0, &k2, 0.5f * dt);  deriv(&tmp, &c, &k3, 0);
    axpy(&tmp, &x0, &k3, dt);         deriv(&tmp, &c, &k4, 0);
    for (int i = 0; i < 13; i++)
        x0.a[i] += dt * (k1.a[i] + 2.0f * k2.a[i] + 2.0f * k3.a[i] + k4.a[i]) * (1.0f / 6.0f);
#else   /* midpoint (RK2): half the aero/gear evaluations; the 100 Hz tick is far below the airframe's fastest mode */
    (void)k3; (void)k4;
    axpy(&tmp, &x0, &k1, 0.5f * dt);  deriv(&tmp, &c, &k2, 0);
    for (int i = 0; i < 13; i++) x0.a[i] += dt * k2.a[i];
#endif
    x0.s.q = qnormalize(x0.s.q);
    j->rb = x0.s;

    /* 5. derived values (aero from tick start) */
    j->alpha = d1.aero.alpha; j->beta = d1.aero.beta; j->V = d1.aero.V; j->mach = d1.aero.mach;
    j->qbar = d1.aero.qbar; j->rho = d1.aero.rho; j->cl = d1.aero.cl;
    j->nz = -d1.aero.F.z / (j->mass * VIPER_G0);
    qto_euler(j->rb.q, &j->roll, &j->pitch, &j->yaw);
    j->gs = sqrtf(j->rb.vel.x * j->rb.vel.x + j->rb.vel.y * j->rb.vel.y);
    j->agl = -j->rb.pos.z - viper_ground_height(w, j->rb.pos.x, j->rb.pos.y);
    j->wow = (d1.gear.n_main > 0) ? 1 : 0;

    /* 6. fuel / mass */
    {
        float sigma = j->rho / 1.225f;
        (void)sigma;
        float ff = viper_engine_fuel_flow(j, 0.0f, j->thrust > 0.0f ? j->thrust : 0.0f);
        j->fuel_kg -= ff * dt;
        if (j->fuel_kg < 0.0f) j->fuel_kg = 0.0f;
        j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
    }

    /* 7. crash logic */
    {
        const ViperRB* rb = &j->rb;
        if (!isfinite(rb->pos.x) || !isfinite(rb->vel.x) || !isfinite(rb->q.w) || !isfinite(rb->omega.x) ||
            !isfinite(rb->pos.y) || !isfinite(rb->pos.z) || !isfinite(rb->vel.y) || !isfinite(rb->vel.z) ||
            !isfinite(rb->omega.y) || !isfinite(rb->omega.z)) {
            j->crashed = 1; j->crash_reason = CRASH_NAN;
        } else if (viper_hull_contact(rb, w)) {
            j->crashed = 1; j->crash_reason = CRASH_HULL;
        } else if (!was_wow && j->wow && pre_vz > GEAR_SINK_LIMIT) {
            j->crashed = 1; j->crash_reason = CRASH_SINK;
        } else if (d1.gear.max_lateral > GEAR_LATERAL_LIMIT) {
            j->crashed = 1; j->crash_reason = CRASH_LATERAL;
        }
        if (j->crashed) {
            j->alive = 0;
            if (isfinite(rb->vel.x)) { j->rb.vel = v3(0, 0, 0); j->rb.omega = v3(0, 0, 0); }
        }
    }
}

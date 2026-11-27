/* viper_fpec.c - Layer 2 flight-path executive.  Guidance (10 Hz) turns a desired flight-path direction into a turn
 * acceleration and a pull/push decision; the lift-vector tracker (physics rate) turns that into Nz and roll-rate stick
 * commands for the frozen FLCS.  Nz is a load factor everywhere (1 = level).  No heap, CUDA-safe. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_fpec.h"
#include "viper_iface.h"

#define FD2R 0.017453293f
#define FPI  3.14159265f

static const float FDAZ[VIPER_N_DAZ] = { -135.0f, -90.0f, -60.0f, -40.0f, -20.0f, -7.0f, 0.0f, 7.0f, 20.0f, 40.0f, 60.0f, 90.0f, 135.0f };
static const float FDEL[VIPER_N_DEL] = { -90.0f, -60.0f, -40.0f, -20.0f, -7.0f, 0.0f, 7.0f, 20.0f, 40.0f, 60.0f, 90.0f };
static const float FGFRAC[VIPER_N_GFRAC] = { 0.20f, 0.40f, 0.65f, 0.85f, 1.00f };
static const float FFLOOR[VIPER_N_FLOOR] = { 100.0f, 300.0f, 1000.0f, 3000.0f };
static const float FKEAS[VIPER_N_SPEED] = { 0.0f, 340.0f, 440.0f, 540.0f, 640.0f, 0.0f };
static const float FMACHCAP[VIPER_N_SPEED] = { 0.5f, 0.95f, 1.25f, 1.5f, 1.6f, 2.0f };

float viper_daz_rad(int i) { return FDAZ[i < 0 ? 0 : (i >= VIPER_N_DAZ ? VIPER_N_DAZ - 1 : i)] * FD2R; }
float viper_del_rad(int i) { return FDEL[i < 0 ? 0 : (i >= VIPER_N_DEL ? VIPER_N_DEL - 1 : i)] * FD2R; }
float viper_gfrac(int i) { return FGFRAC[i < 0 ? 0 : (i >= VIPER_N_GFRAC ? VIPER_N_GFRAC - 1 : i)]; }
float viper_floor_m(int i) { return FFLOOR[i < 0 ? 0 : (i >= VIPER_N_FLOOR ? VIPER_N_FLOOR - 1 : i)]; }
float viper_speed_keas(int i) { return FKEAS[i < 0 ? 0 : (i >= VIPER_N_SPEED ? VIPER_N_SPEED - 1 : i)]; }

static Vec3 fnorm(Vec3 a, Vec3 fallback) {
    float n = v3len(a);
    if (!(n > 1e-6f)) return fallback;
    return v3scale(a, 1.0f / n);
}
static int ffinite3(Vec3 a) { return isfinite(a.x) && isfinite(a.y) && isfinite(a.z); }
static float fwrap(float a) { while (a > FPI) a -= 2.0f * FPI; while (a < -FPI) a += 2.0f * FPI; return a; }
static Vec3 fperp(Vec3 a, Vec3 n) { return v3sub(a, v3scale(n, v3dot(a, n))); }

/* ---------------------------------------------------------------- read-only L0 queries */
float viper_g_avail(const JetState* j, const ViperWorld* w) {
    float n = j->qbar * F16_S * viper_aero_cl_at(23.0f * FD2R, j->qbar, j->rho) / (j->mass * VIPER_G0);
    float mx = fminf(w->preset.max_g, 14.0f);
    return vclampf(n, 0.0f, mx);
}
float viper_aoa_margin(const JetState* j) { return F16_ALPHA_LIM - j->alpha; }

/* Replica of the Auto-GCAS trigger inside viper_flcs_update (Layer 0 is frozen and does not export it).
 * tests/test_l0_golden.c checks that the two agree. */
int viper_gcas_predict(const JetState* j, const ViperWorld* w) {
    if (j->wow || !(j->gear_pos < 0.5f)) return 0;
    if (j->rb.vel.z > 1.0f) {
        float vz = j->rb.vel.z;
        float need = 1.4f * vz * vz / (2.0f * 5.0f * VIPER_G0) + 0.6f * vz + 80.0f;
        if (j->agl < need) return 1;
    }
    if (j->agl < 2600.0f && w->hm_n >= 2) {
        float h0 = viper_ground_height(w, j->rb.pos.x, j->rb.pos.y);
        for (int k = 0; k < 3; k++) {
            float tau = (k == 0) ? 1.5f : (k == 1 ? 3.0f : 5.0f);
            float rise = viper_ground_height(w, j->rb.pos.x + j->rb.vel.x * tau, j->rb.pos.y + j->rb.vel.y * tau) - h0;
            if (rise <= 0.0f) continue;
            float vn = fmaxf(j->rb.vel.z, 0.0f) + rise / tau;
            float need_r = 1.4f * vn * vn / (2.0f * 5.0f * VIPER_G0) + 0.6f * vn + 80.0f;
            if (j->agl - rise < need_r) return 1;
        }
    }
    return 0;
}

float viper_eas(const JetState* j) { return j->V * sqrtf(fmaxf(j->rho, 0.05f) / 1.225f); }
float viper_vref(const JetState* j, const ViperWorld* w) {
    float mfac = sqrtf(j->mass / 8500.0f / fmaxf(w->preset.density_mult, 0.5f));
    return 78.0f * fmaxf(mfac, 0.9f);
}

/* ---------------------------------------------------------------- frames */
Vec3 viper_lift_axis(const JetState* j, Vec3 vhat) {
    Vec3 up_b = qrot(j->rb.q, v3(0.0f, 0.0f, -1.0f));
    Vec3 l = fperp(up_b, vhat);
    if (v3len(l) < 0.05f) l = fperp(qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f)), vhat);
    return fnorm(l, v3(0.0f, 0.0f, -1.0f));
}

/* basis (r, right, up) of the deflection frame.  LIFT: up = lift axis projected normal to r.  HORIZON_BLEND: up = world up
 * projected normal to r, blending into LIFT by smoothstep over |r_z| 0.85 .. 0.98 (w_pole reports the blend weight). */
void viper_frame_basis(Vec3 r, Vec3 lift, int frame, Vec3* right, Vec3* up, float* w_pole) {
    Vec3 ul = fperp(lift, r);
    if (v3len(ul) < 0.05f) ul = fperp(v3(1.0f, 0.0f, 0.0f), r);
    ul = fnorm(ul, v3(0.0f, 0.0f, -1.0f));
    Vec3 u = ul; float wp = 1.0f;
    if (frame == FRAME_HORIZON_BLEND) {
        wp = vsmooth(0.85f, 0.98f, fabsf(r.z));
        if (wp < 1.0f) {
            Vec3 uh = fnorm(fperp(v3(0.0f, 0.0f, -1.0f), r), ul);
            /* blend as a rotation about r so the result stays continuous even when the two ups are opposed (inverted) */
            float sn = v3dot(v3cross(uh, ul), r), cs = v3dot(uh, ul);
            if (cs < 0.0f && fabsf(sn) < 2e-3f) sn = 2e-3f;                 /* exactly opposed ups: always rotate the same way */
            float ang = atan2f(sn, cs);
            float a = wp * ang;
            u = v3add(v3scale(uh, cosf(a)), v3scale(v3cross(r, uh), sinf(a)));
            u = fnorm(u, ul);
        }
    }
    *up = u;
    *right = v3scale(fnorm(v3cross(r, u), v3(0.0f, 1.0f, 0.0f)), (float)VIPER_DEFL_RIGHT_SIGN);   /* r x up = right in NED (north x up = east) */
    if (w_pole) *w_pole = (frame == FRAME_HORIZON_BLEND) ? wp : 0.0f;
}

Vec3 viper_deflect(Vec3 r, Vec3 lift, float az, float el, int frame, float* w_pole) {
    Vec3 right, up;
    viper_frame_basis(r, lift, frame, &right, &up, w_pole);
    float ce = cosf(el), se = sinf(el);
    Vec3 d = v3add(v3scale(v3add(v3scale(r, cosf(az)), v3scale(right, sinf(az))), ce), v3scale(up, se));
    return fnorm(d, r);
}

/* ---------------------------------------------------------------- state */
void viper_fpec_reset(FpecState* f, const JetState* j) {
    memset(f, 0, sizeof(*f));
    Vec3 vh = fnorm(j->rb.vel, qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f)));
    f->d_hat = vh; f->d_own = vh;
    f->n_latch = viper_lift_axis(j, vh);
    f->l_prev = f->n_latch;
    f->v_prev = vh;
    f->nz_ceiling = 1.0f; f->nz_prev = vclampf(j->nz, 1.0f, F16_NZ_MAX); f->g_lim = 1.0f;
    f->nz_meas = j->nz; f->p_meas = j->rb.omega.x;
    f->v_tgt = j->V; f->thr_i = 0.0f;
    f->gcas_age = 1000.0f; f->res_scale = 1.0f;
    f->cmd.tgt = VIPER_NONE_SLOT; f->cmd.ref = REF_OWN_VEL; f->cmd.daz = VIPER_DAZ_ZERO; f->cmd.del = VIPER_DEL_ZERO;
    f->cmd.gfrac = 2; f->cmd.speed = SPD_440; f->cmd.floor = 1;
    f->gear_cmd = (uint8_t)(j->gear_pos > 0.5f);
}

void viper_fpec_command(FpecState* f, const JetState* j, const FpecCmd* c, int frame) {
    f->cmd = *c;
    f->has_cmd = 1;
    Vec3 vh = fnorm(j->rb.vel, qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f)));
    float wp = 0.0f;
    f->d_own = viper_deflect(vh, viper_lift_axis(j, vh), viper_daz_rad(c->daz), viper_del_rad(c->del), frame, &wp);
    if (c->ref == REF_OWN_VEL) f->w_pole = wp;
}

/* ---------------------------------------------------------------- terrain floor filter */
/* predicted worst (agl - required) along the path that rotates from v towards d at rate om over 6 s.  The requirement
 * ramps from the present clearance towards the floor at 40 m/s so an aircraft already below it is climbed back gently. */
static float floor_margin(const ViperWorld* w, Vec3 pos, float V, Vec3 vh, Vec3 d, float om, float floor_m, float agl_now, float t_roll) {
    float worst = 1e9f;
    Vec3 p = pos;
    float th = acosf(vclampf(v3dot(vh, d), -1.0f, 1.0f));
    for (int k = 1; k <= 8; k++) {
        float t = 0.75f * (float)k;
        float tm = t - 0.375f;
        float u = th > 1e-4f ? vclampf(om * (tm - t_roll) / th, 0.0f, 1.0f) : 1.0f;
        Vec3 dir = v3add(v3scale(vh, 1.0f - u), v3scale(d, u));
        /* while the lift vector is still being rolled into place the path sags under gravity */
        dir.z += VIPER_G0 * fminf(tm, t_roll) / V * (1.0f - u);
        dir = fnorm(dir, v3(0.0f, 0.0f, -1.0f));
        p = v3add(p, v3scale(dir, V * 0.75f));
        float agl = -p.z - viper_ground_height(w, p.x, p.y);
        float req = fminf(floor_m, fmaxf(agl_now, 30.0f) + 40.0f * t);
        float m = agl - req;
        if (m < worst) worst = m;
    }
    return worst;
}

static Vec3 raise_dir(Vec3 d, Vec3 vh, float lam) {   /* blend d towards a 45 deg climb on the CURRENT flight-path heading */
    float h = sqrtf(vh.x * vh.x + vh.y * vh.y);
    Vec3 hh = h > 0.1f ? v3(vh.x / h, vh.y / h, 0.0f) : fnorm(v3(d.x, d.y, 0.0f), v3(1.0f, 0.0f, 0.0f));
    float top = 45.0f * FD2R;
    Vec3 t = v3(hh.x * cosf(top), hh.y * cosf(top), -sinf(top));
    if (-d.z >= -t.z) return d;
    return fnorm(v3add(v3scale(d, 1.0f - lam), v3scale(t, lam)), t);
}

static Vec3 floor_filter(const ViperWorld* w, const JetState* j, Vec3 vh, Vec3 d, float g_lim, float floor_m, uint8_t* active) {
    /* time to roll the lift vector towards the climb side */
    Vec3 lift = viper_lift_axis(j, vh), upv = fnorm(fperp(v3(0.0f, 0.0f, -1.0f), vh), lift);
    float t_roll = vclampf(acosf(vclampf(v3dot(lift, upv), -1.0f, 1.0f)) / 1.6f - 0.3f, 0.0f, 2.0f);
    *active = 0;
    float V = fmaxf(j->V, 80.0f);
    if (j->agl > floor_m + V * 6.0f + 3000.0f) return d;                 /* nothing within reach */
    float om = fmaxf(g_lim - 1.0f, 0.8f) * VIPER_G0 / V;
    Vec3 base = d;
    if (floor_margin(w, j->rb.pos, V, vh, base, om, floor_m, j->agl, t_roll) >= 0.0f) return d;
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 6; it++) {
        float mid = 0.5f * (lo + hi);
        Vec3 c = raise_dir(base, vh, mid);
        if (floor_margin(w, j->rb.pos, V, vh, c, om, floor_m, j->agl, t_roll) >= 0.0f) hi = mid; else lo = mid;
    }
    *active = 1;
    return raise_dir(base, vh, hi);
}


/* Relative-motion protection uses the same geometry for every team. Select the
 * most imminent conflict so simultaneous threats cannot cancel each other. */
static Vec3 avoid_aircraft(const JetState* self, const JetState* aircraft, int count,
                           Vec3 vh, Vec3 desired, int* hard_break, int* active) {
    float earliest = 4.0f;
    Vec3 result = desired;
    *hard_break = 0;
    *active = 0;
    if (!aircraft || self->wow || !self->alive) return desired;
    for (int i = 0; i < count; i++) {
        const JetState* other = &aircraft[i];
        if (other == self || !other->alive || other->wow) continue;
        Vec3 r = v3sub(other->rb.pos, self->rb.pos);
        float range = v3len(r);
        if (!(range > 0.01f && range < 1500.0f)) continue;
        Vec3 relative_velocity = v3sub(other->rb.vel, self->rb.vel);
        float closing = -v3dot(r, relative_velocity) / range;
        if (closing <= 0.0f) continue;
        float time = vclampf(-v3dot(r, relative_velocity) /
                            fmaxf(v3dot(relative_velocity, relative_velocity), 1e-3f), 0.0f, 3.0f);
        Vec3 miss = v3add(r, v3scale(relative_velocity, time));
        float distance = v3len(miss);
        int hard = time < 1.3f && distance < 75.0f && range < 600.0f;
        int soft = time < 2.2f && closing > 120.0f && distance < 130.0f;
        if ((!hard && !soft) || time >= earliest) continue;
        Vec3 right = fnorm(v3cross(vh, v3(0.0f, 0.0f, -1.0f)),
                          qrot(self->rb.q, v3(0.0f, 1.0f, 0.0f)));
        Vec3 away = fnorm(fperp(v3scale(miss, -1.0f), vh), right);
        if (distance < 15.0f) {
            away = right;
            if (self->agl > 300.0f)
                away = fnorm(v3add(away, v3(0.0f, 0.0f, -0.15f)), right);
        }
        float offset = (130.0f - distance) / (fmaxf(self->V, 40.0f) * fmaxf(time, 0.5f));
        offset *= 1.0f - vsmooth(1.2f, 2.2f, time);
        result = hard ? fnorm(v3add(vh, v3scale(away, 1.5f)), vh) :
                        fnorm(v3add(desired, v3scale(away, offset)), desired);
        earliest = time;
        *hard_break = hard;
        *active = 1;
    }
    return result;
}

/* ---------------------------------------------------------------- guidance */
static float satshape(float x) {            /* linear to 0.5, quadratic blend to 1 at 1.5, flat beyond (C1) */
    if (x <= 0.5f) return x;
    if (x >= 1.5f) return 1.0f;
    float u = 1.5f - x;
    return 1.0f - 0.5f * u * u;
}

void viper_fpec_guidance_aircraft(FpecState* f, const JetState* j, const ViperWorld* w, const Airfield* rw, const FpecRef* ref,
                         int frame, float smooth_tau, float dt, const JetState* aircraft, int count) {
    (void)rw;
    f->gcas_active = (uint8_t)viper_gcas_predict(j, w);
    if (f->gcas_active) f->gcas_age = 0.0f; else f->gcas_age = fminf(f->gcas_age + dt, 1000.0f);
    Vec3 xb = qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f));
    Vec3 vh = fnorm(j->rb.vel, xb);
    float V = fmaxf(j->V, 40.0f);
    Vec3 lift = viper_lift_axis(j, vh);
    f->push_timer = fmaxf(f->push_timer - dt, 0.0f);
    f->fallback = 0; f->cue_invalid = 0;

    /* ---- 1. desired direction from the reference */
    int rid = f->cmd.ref;
    float az = viper_daz_rad(f->cmd.daz), el = viper_del_rad(f->cmd.del);
    Vec3 d = f->d_own, rdot = v3(0.0f, 0.0f, 0.0f);
    if (rid != REF_OWN_VEL) {
        if (!ref || !ref->valid) {                          /* masked / undefined reference: fall back to OWN_VEL, visibly */
            f->fallback = 1; d = f->d_own;
        } else if (!ffinite3(ref->r) || !(v3len(ref->r) > 0.5f)) {
            f->cue_invalid = 1; d = f->d_hat;               /* NaN / Inf cue: reject, hold the previous command */
        } else {
            Vec3 rn = fnorm(ref->r, vh);
            d = viper_deflect(rn, lift, az, el, frame, &f->w_pole);
            if (ffinite3(ref->rdot)) rdot = ref->rdot;
        }
    }
    if (!ffinite3(d)) { f->cue_invalid = 1; d = f->d_hat; }
    if (!ffinite3(d)) d = vh;
    if (f->gcas_active) {                                   /* GCAS owns the aircraft: hold the latches, resume afterwards */
        f->v_prev = vh;
        return;
    }
    if (smooth_tau > 0.0f) {
        float a = 1.0f - expf(-dt / smooth_tau);
        d = fnorm(v3add(v3scale(f->d_hat, 1.0f - a), v3scale(d, a)), d);
    }

    int hard_break, acas_active;
    d = avoid_aircraft(j, aircraft, count, vh, d, &hard_break, &acas_active);
    if (acas_active) rdot = v3(0.0f, 0.0f, 0.0f);

    float g_av = viper_g_avail(j, w);
    float g_nz = (hard_break ? 1.0f : viper_gfrac(f->cmd.gfrac)) * F16_NZ_MAX;
    float g_lim = fminf(fminf(g_nz, FPEC_GAVAIL_MARGIN * g_av), fminf(w->preset.max_g, 14.0f));

    int gear_mode = !j->wow && j->gear_pos > 0.5f;
    f->terminal = (uint8_t)(rid == REF_ILS && ref && ref->valid);

    /* ---- 2. terrain floor (soft constraint, below GCAS); never in the terminal phase */
    f->floor_active = 0;
    if (!f->terminal && !j->wow && !gear_mode) d = floor_filter(w, j, vh, d, fmaxf(g_lim, 2.0f), viper_floor_m(f->cmd.floor), &f->floor_active);

    /* ---- 3. energy protection (above the floor filter in the authority order) */
    f->energy_protect = 0;
    if (!j->wow && !gear_mode && !f->terminal) {
        float eas = viper_eas(j);
        float k = 1.0f - vsmooth(FPEC_VMIN, FPEC_VMIN + FPEC_VMIN_MARGIN, eas);
        if (k > 0.02f) {
            f->energy_protect = 1;
            float h = sqrtf(vh.x * vh.x + vh.y * vh.y);
            Vec3 hh = h > 1e-3f ? v3(vh.x / h, vh.y / h, 0.0f) : fnorm(v3(lift.x, lift.y, 0.0f), v3(1.0f, 0.0f, 0.0f));
            float gam = (j->agl > viper_floor_m(f->cmd.floor) + 200.0f) ? -12.0f * FD2R : 0.0f;
            Vec3 rec = v3(hh.x * cosf(gam), hh.y * cosf(gam), -sinf(gam));
            if (-d.z > -rec.z) {                             /* only pull the command DOWN towards the recovery path */
                d = fnorm(v3add(v3scale(d, 1.0f - k), v3scale(rec, k)), rec);
            }
            g_lim *= 1.0f - 0.5f * k;
        }
    }
    if (!j->wow && !gear_mode && !f->terminal) {                  /* overspeed: bring a dive up to level before the structural speed */
        float k = vsmooth(FPEC_EAS_MAX - 25.0f, FPEC_EAS_MAX, viper_eas(j));
        float h = sqrtf(d.x * d.x + d.y * d.y);
        if (k > 0.0f && d.z > 0.0f && h > 1e-3f) {
            Vec3 level = v3(d.x / h, d.y / h, 0.0f);
            d = fnorm(v3add(v3scale(d, 1.0f - k), v3scale(level, k)), level);
        }
    }
    g_lim = fmaxf(g_lim, 0.8f);
    f->d_hat = d;
    f->g_lim = g_lim;

    /* ---- 4. angle-based turn law with a latched turn plane */
    float c = vclampf(v3dot(vh, d), -1.0f, 1.0f);
    float theta = acosf(c);
    f->theta = theta;
    Vec3 nraw = fperp(d, vh);
    float nl = v3len(nraw);
    if (!f->n_valid) { f->n_latch = lift; f->n_valid = 1; }
    if (nl > 1e-3f && theta < 150.0f * FD2R) f->n_latch = v3scale(nraw, 1.0f / nl);
    else if (nl <= 1e-3f && theta < 90.0f * FD2R) f->n_latch = lift;
    /* theta >= 150 deg keeps the latch; an exact reversal therefore pulls through the current lift plane.  A terrain-floor
     * recovery never inherits a latch that points at the ground. */
    if (f->floor_active && (theta >= 150.0f * FD2R || v3dot(f->n_latch, v3(0.0f, 0.0f, -1.0f)) < -0.5f) && theta > 30.0f * FD2R)
        f->n_latch = fnorm(fperp(v3(0.0f, 0.0f, -1.0f), vh), lift);
    f->n_latch = fnorm(fperp(f->n_latch, vh), lift);
    Vec3 nhat = f->n_latch;

    float theta_sat = vclampf(g_lim * VIPER_G0 / (V * FPEC_K_TURN), 0.04f, 0.6f);
    float shp = satshape(theta / theta_sat);
    Vec3 a_turn = v3scale(nhat, g_lim * VIPER_G0 * shp);

    Vec3 om_ach = v3(0.0f, 0.0f, 0.0f);
    if (f->v_valid) om_ach = fperp(v3scale(v3sub(vh, f->v_prev), 1.0f / fmaxf(dt, 1e-3f)), vh);
    f->v_prev = vh; f->v_valid = 1;
    Vec3 rd = fperp(rdot, vh);
    float rl = v3len(rd);
    if (rl > 0.35f) rd = v3scale(rd, 0.35f / rl);
    a_turn = v3add(a_turn, v3scale(rd, V));                                           /* reference-rate feedforward */
    a_turn = v3sub(a_turn, v3scale(v3sub(om_ach, rd), FPEC_KD * V * (1.0f - shp)));  /* damping in the linear region */
    a_turn = fperp(a_turn, vh);

    /* load-factor limit: keep gravity compensation, scale the turn part so |f_perp| <= g_lim */
    Vec3 gup = fperp(v3(0.0f, 0.0f, -VIPER_G0), vh);
    float G = g_lim * VIPER_G0;
    Vec3 fp = v3add(gup, a_turn);
    if (v3len(fp) > G) {
        float aa = v3dot(a_turn, a_turn), ga = v3dot(gup, a_turn), gg = v3dot(gup, gup);
        float disc = ga * ga - aa * (gg - G * G);
        if (aa > 1e-6f && disc > 0.0f && gg < G * G) {
            float s = vclampf((-ga + sqrtf(disc)) / aa, 0.0f, 1.0f);
            a_turn = v3scale(a_turn, s);
        } else {
            Vec3 fl = v3scale(fp, G / fmaxf(v3len(fp), 1e-3f));
            a_turn = v3sub(fl, gup);
        }
    }
    f->a_turn = a_turn;

    /* ---- 5. pull vs push by roll cost, latched */
    fp = v3add(gup, a_turn);
    float fm = v3len(fp);
    Vec3 Lp = fnorm(fp, lift);
    float ang_pull = atan2f(v3dot(v3cross(lift, Lp), vh), v3dot(lift, Lp));
    float ang_push = fwrap(ang_pull + FPI);
    float fg = fm / VIPER_G0;
    float w_push = 1.0f - vsmooth(FPEC_PUSH_FADE_G, FPEC_PUSH_MAX_G, fg);
    int want = f->push;
    if (fg > FPEC_PUSH_MAX_G) { want = 0; f->push = 0; }          /* hard rule: never push harder than 0.8 g */
    else {
        float cost_pull = fabsf(ang_pull) / FPEC_P_MAX;
        float cost_push = w_push > 1e-3f ? fabsf(ang_push) / FPEC_P_MAX + FPEC_LAMBDA_NEG * fg + 0.5f * (1.0f / w_push - 1.0f) : 1e9f;
        want = cost_push < cost_pull ? 1 : 0;
        if (want != f->push && f->push_timer <= 0.0f) { f->push = (uint8_t)want; f->push_timer = FPEC_PUSH_LATCH_S; }
    }

    /* ---- 6. speed target and automatic configuration */
    int sp = f->cmd.speed;
    float sigma = fmaxf(j->rho, 0.05f) / 1.225f;
    float a_snd = j->V / fmaxf(j->mach, 0.02f);
    if (!(a_snd > 200.0f && a_snd < 400.0f)) a_snd = 320.0f;
    if (sp == SPD_VREF) f->v_tgt = gear_mode || f->terminal ? viper_vref(j, w) * (j->gear_pos > 0.5f ? 1.0f : 1.4f) : viper_vref(j, w) * 1.4f;
    else if (sp == SPD_MAXAB) f->v_tgt = 2.0f * a_snd;
    else f->v_tgt = fminf(viper_speed_keas(sp) * FPEC_KT / sqrtf(sigma), FMACHCAP[sp] * a_snd);

    int gear = f->gear_cmd;
    if (j->wow) gear = 1;
    else if (f->terminal) {
        if (f->v_valid && j->agl < 1500.0f && j->V < 150.0f && sp == SPD_VREF) gear = 1;
        if (sp >= SPD_640) gear = 0;                                   /* go-around power: clean up */
    } else if (gear) {
        if (j->agl > 15.0f && (sp >= SPD_440 || j->agl > 150.0f)) gear = 0;
    }
    f->gear_cmd = (uint8_t)gear;
}

/* Existing callers without traffic retain their isolated-aircraft behavior. */
void viper_fpec_guidance(FpecState* f, const JetState* j, const ViperWorld* w, const Airfield* rw, const FpecRef* ref,
                         int frame, float smooth_tau, float dt) {
    viper_fpec_guidance_aircraft(f, j, w, rw, ref, frame, smooth_tau, dt, NULL, 0);
}

/* ---------------------------------------------------------------- tracker */
static void speed_control(FpecState* f, const JetState* j, ViperCmd* out, float dt, int terminal_laws) {
    if (f->cmd.speed == SPD_MAXAB && viper_eas(j) <= FPEC_EAS_MAX) { out->throttle = 1.0f; out->ab = 1.0f; f->ab_on = 1; f->brake_on = 0; return; }
    float ev = f->v_tgt - j->V;
    if (terminal_laws) {
        out->throttle = vclampf(0.35f + 0.06f * ev, 0.0f, 1.0f);
        out->ab = (ev > 40.0f) ? 1.0f : 0.0f;
        if (out->ab > 0.0f) out->throttle = 1.0f;
        if (ev < -15.0f) { out->speedbrake = 1.0f; out->throttle = 0.0f; }
        if (j->agl < 6.0f) out->throttle = 0.0f;
        return;
    }
    /* PI on speed with a climb-angle feedforward (specific-energy rate) */
    float sg = vclampf(-j->rb.vel.z / fmaxf(j->V, 50.0f), -1.0f, 1.0f);
    float u = 0.45f + 0.06f * ev + 0.55f * sg + f->thr_i;
    if (u < 1.6f && u > -0.2f) f->thr_i = vclampf(f->thr_i + 0.008f * ev * dt, -0.35f, 0.6f);
    if (!f->ab_on && u > 1.15f) f->ab_on = 1;
    if (f->ab_on && u < 0.95f) f->ab_on = 0;
    if (f->cmd.speed == SPD_640) f->ab_on = 0;              /* bin 4 is a military-power bin: no afterburner */
    if (f->energy_protect) { u = 2.0f; f->ab_on = 1; }
    out->throttle = vclampf(u, 0.0f, 1.0f);
    out->ab = f->ab_on ? vclampf((u - 0.95f) / 0.55f, 0.1f, 1.0f) : 0.0f;
    if (f->ab_on) out->throttle = 1.0f;
    if (!f->brake_on && ev < -25.0f && u < 0.15f) f->brake_on = 1;
    if (f->brake_on && ev > -8.0f) f->brake_on = 0;
    out->speedbrake = f->brake_on ? 1.0f : 0.0f;
    /* overspeed protection: past the structural speed the frozen FLCS pitch loop diverges, so power comes off and the brake out */
    float eas = viper_eas(j);
    if (eas > FPEC_EAS_MAX) { out->ab = 0.0f; f->ab_on = 0; out->throttle = vclampf(1.0f - (eas - FPEC_EAS_MAX) / 20.0f, 0.0f, 1.0f); }
    if (eas > FPEC_EAS_MAX + 15.0f) out->speedbrake = 1.0f;
}

void viper_fpec_track(FpecState* f, const JetState* j, const ViperWorld* w, const Airfield* rw, ViperCmd* out, float dt) {
    viper_cmd_neutral(out);
    Vec3 xb = qrot(j->rb.q, v3(1.0f, 0.0f, 0.0f));
    Vec3 vh = fnorm(j->rb.vel, xb);
    f->limiter_active = 0;

    if (j->wow) {                                           /* ground operations: take-off roll or roll-out / hold */
        float along = (j->rb.pos.x - rw->threshold.x) * cosf(rw->heading) + (j->rb.pos.y - rw->threshold.y) * sinf(rw->heading);
        float cross = -(j->rb.pos.x - rw->threshold.x) * sinf(rw->heading) + (j->rb.pos.y - rw->threshold.y) * cosf(rw->heading);
        (void)along;
        float psi = fwrap(j->yaw - rw->heading);
        out->nws = vsatf(-0.03f * cross - 2.0f * psi);
        out->gear = 1;
        if (f->cmd.speed >= SPD_640 && !f->terminal) {      /* take-off power (military or more) selected */
            out->throttle = 1.0f; out->ab = 1.0f;
            out->roll = 2.0f * (0.0f - j->roll);
            float th = (j->V > 72.0f) ? 12.0f * FD2R : 0.0f;
            out->pitch = vclampf(1.2f * (th - j->pitch), -0.1f, 0.2f);
        } else {
            out->throttle = 0.0f;
            out->pitch = (j->pitch > 1.0f * FD2R) ? -0.08f : 0.0f;
            float b = (j->pitch < 3.0f * FD2R) ? 1.0f : 0.0f;
            out->brake_l = out->brake_r = b;
        }
        return;
    }

    if (j->gear_pos > 0.5f) {                               /* gear down airborne: the FLCS takes pitch / bank attitude targets */
        Vec3 d = f->d_hat;
        out->gear = f->gear_cmd;
        /* go-around / departure = a non-ILS reference with military power or more; anything else flies d_hat in the landing
         * configuration */
        if (f->terminal || (f->gear_cmd && f->cmd.speed < SPD_640)) {
            float gam = asinf(vclampf(-d.z, -1.0f, 1.0f));
            float herr = fwrap(atan2f(d.y, d.x) - j->yaw);
            out->roll = vclampf(2.5f * herr, -0.30f, 0.30f);
            /* attitude = flight-path command + measured AoA, closed on the flight-path error (a scheduled AoA floats the flare) */
            float gnow = atan2f(-j->rb.vel.z, fmaxf(j->gs, 20.0f));
            out->pitch = vclampf(j->alpha + gam + 0.9f * (gam - gnow), -2.0f * FD2R, 13.0f * FD2R);
            speed_control(f, j, out, dt, 1);
        } else {                                            /* departure / go-around transition: fixed climb attitude */
            out->pitch = 14.0f * FD2R; out->roll = 0.0f; out->throttle = 1.0f; out->ab = 1.0f;
        }
        return;
    }

    Vec3 lift = viper_lift_axis(j, vh);
    Vec3 fp = v3add(fperp(v3(0.0f, 0.0f, -VIPER_G0), vh), fperp(f->a_turn, vh));
    float fm = v3len(fp);
    Vec3 L = fm > 0.5f ? v3scale(fp, 1.0f / fm) : fnorm(fperp(f->l_prev, vh), lift);
    /* roll deadband: for negligible turn demands steer the lift vector to plain "up" instead of chasing command noise */
    float am = v3len(f->a_turn);
    Vec3 up = fnorm(fperp(v3(0.0f, 0.0f, -1.0f), vh), L);
    if (am < 1.5f && fm > 0.3f * VIPER_G0) {
        float k = vsmooth(0.5f, 1.5f, am);
        L = fnorm(v3add(v3scale(up, 1.0f - k), v3scale(L, k)), up);
    }
    Vec3 Lr = f->push ? v3scale(L, -1.0f) : L;
    float be = atan2f(v3dot(v3cross(lift, Lr), vh), v3dot(lift, Lr));
    /* exact opposition: pick the sign of the current roll rate so the tracker never dithers at 180 deg */
    if (fabsf(be) > 175.0f * FD2R && fabsf(j->rb.omega.x) > 0.1f) be = copysignf(fabsf(be), j->rb.omega.x);
    f->bank_err = be;
    float groll = vsmooth(0.08f, 0.20f, fm / VIPER_G0);
    /* departure prevention: sustained full-rate rolls at low dynamic pressure or high AoA couple into the pitch and yaw axes
     * faster than the frozen FLCS can hold them, so the roll-rate authority is scheduled on EAS, AoA and sideslip */
    /* the schedule is steeper below about 200 m/s, where the airframe takes the faster roll; above it the same slope overshoots */
    float eas_now = viper_eas(j);
    float full_eas = FPEC_ROLL_LOW_FULL + (FPEC_ROLL_FULL_EAS - FPEC_ROLL_LOW_FULL) * vsmooth(FPEC_ROLL_BLEND_LO, FPEC_ROLL_BLEND_HI, eas_now);
    float p_lim = FPEC_P_MAX * vclampf((eas_now - 60.0f) / (full_eas - 60.0f), FPEC_ROLL_MIN_FRAC, 1.0f);
    p_lim *= 1.0f - FPEC_ROLL_AOA_CUT * vsmooth(9.0f * FD2R, 18.0f * FD2R, fabsf(j->alpha));
    p_lim *= 1.0f - 0.8f * vsmooth(4.0f * FD2R, 10.0f * FD2R, fabsf(j->beta));
    /* near 1 g the FLCS roll loop is at its most lively and overshoots a fast command: cap it there */
    p_lim = fminf(p_lim, FPEC_P_LOWG + (FPEC_P_MAX - FPEC_P_LOWG) * vsmooth(2.0f, 4.0f, fm / VIPER_G0));
    /* lead compensation: the FLCS slews its roll command at 12 rad/s^2 behind actuator and airframe lags, so steer on the bank
     * error predicted FPEC_ROLL_LEAD seconds ahead (otherwise the loop limit-cycles) */
    float be_p = be;
    if (fabsf(be) < 150.0f * FD2R) be_p = be - j->rb.omega.x * FPEC_ROLL_LEAD;
    float kphi = FPEC_K_PHI * (FPEC_K_PHI_LOWG + (1.0f - FPEC_K_PHI_LOWG) * vsmooth(1.2f, 2.5f, fm / VIPER_G0));
    float mag = fminf(fminf(kphi * fabsf(be_p), sqrtf(2.0f * FPEC_A_ROLL * fabsf(be_p))), p_lim);
    float pc = copysignf(mag, be_p) * groll;
    if (f->l_valid) {
        Vec3 lprev = fnorm(fperp(f->l_prev, vh), Lr);
        float dl = atan2f(v3dot(v3cross(lprev, Lr), vh), v3dot(lprev, Lr)) / fmaxf(dt, 1e-3f);
        if (fabsf(dl) < 1.0f) pc += FPEC_K_FF * dl * groll;        /* smooth reference motion only, never command steps */
    }
    f->l_prev = Lr; f->l_valid = 1;
    /* the frozen FLCS levels the wings when |roll cmd| < 0.05 and |bank| < 15 deg: keep a shallow commanded bank alive */
    if (fabsf(pc) < 0.052f && fabsf(j->roll) < 16.0f * FD2R && groll > 0.5f) {
        float tilt = acosf(vclampf(v3dot(Lr, up), -1.0f, 1.0f));
        if (tilt > 1.0f * FD2R) pc = (be >= 0.0f) ? 0.052f : -0.052f;
    }
    pc += f->res_roll * f->res_scale * FPEC_RES_MAX;
    /* slew limit: abrupt full-authority reversals excite roll overshoot and pitch coupling in the frozen FLCS */
    f->p_cmd += vclampf(vclampf(pc, -p_lim, p_lim) - f->p_cmd, -FPEC_ROLL_SLEW * dt, FPEC_ROLL_SLEW * dt);
    out->roll = f->p_cmd;
    if (fabsf(pc) <= 0.052f) { out->roll = pc; f->p_cmd = pc; }
    /* roll-rate guard: the FLCS can overshoot its roll command badly near 1 g, so oppose a measured excess directly */
    float prate = (j->rb.omega.x - f->p_meas) / fmaxf(dt, 1e-3f);
    f->p_meas = j->rb.omega.x;
    f->p_rate += (prate - f->p_rate) * vclampf(dt / FPEC_P_RATE_TAU, 0.0f, 1.0f);
    float p_pred = j->rb.omega.x + FPEC_P_LEAD * (f->p_rate * j->rb.omega.x > 0.0f ? f->p_rate : 0.0f);   /* only while it is building */
    float pex = fabsf(p_pred) - FPEC_P_SOFT;
    if (pex > 0.0f) out->roll = vclampf(out->roll - copysignf(FPEC_P_KD * pex, j->rb.omega.x), -FPEC_P_MAX, FPEC_P_MAX);

    /* thrust carries part of the path-normal force at high AoA; the FLCS regulates the aerodynamic load factor only */
    float tz = j->thrust * sinf(vclampf(j->alpha, -0.5f, 0.5f)) / (j->mass * VIPER_G0);
    float nz_need = fm / VIPER_G0;
    float nz;
    if (f->push) {
        float cw = vclampf(cosf(be), 0.0f, 1.0f);
        nz = -(fminf(nz_need, FPEC_PUSH_MAX_G) + tz) * cw * cw;
    } else {
        float cw = vclampf(cosf(be), 0.0f, 1.0f);
        float wbank = powf(cw, FPEC_NZ_BANK_P);               /* bank before pull */
        /* keep some pull through moderate bank errors (rolling and pulling together); fades out by 120 deg */
        wbank = fmaxf(wbank, FPEC_NZ_BANK_FLOOR * (1.0f - vsmooth(FPEC_BF_LO * FD2R, FPEC_BF_HI * FD2R, fabsf(be))));
        /* g_lim bounds the aerodynamic load factor: when the turn is saturated the thrust component is a bonus, not a debit */
        float ceil_nz = (nz_need > f->g_lim - 0.1f) ? f->g_lim : fminf(nz_need - tz, f->g_lim);
        nz = fmaxf(FPEC_PULL_MIN_NZ, ceil_nz * wbank);
    }
    /* onset limit; an AoA excursion outside the FLCS envelope restarts the pull from 1 g so the limit cycle damps out */
    if (!f->push) {
        if (j->alpha > 26.0f * FD2R || (j->alpha < FPEC_COOL_ALPHA * FD2R && j->rb.omega.y < -FPEC_COOL_Q && f->nz_prev > 3.0f)) { f->cool_t = FPEC_COOL_S; f->nz_prev = fminf(f->nz_prev, 1.0f); }
        float onset = FPEC_NZ_ONSET + (FPEC_NZ_ONSET_HI - FPEC_NZ_ONSET) * vsmooth(FPEC_ONSET_EAS_LO, FPEC_ONSET_EAS_HI, viper_eas(j));
        nz = fminf(nz, fmaxf(fmaxf(f->nz_prev, 0.0f) + onset * dt, FPEC_ONSET_FREE_G));
        if (f->cool_t > 0.0f) nz = fminf(nz, fmaxf(1.0f, FPEC_COOL_FRAC * viper_g_avail(j, w)));
    }
    f->cool_t = fmaxf(f->cool_t - dt, 0.0f);
    f->nz_prev = nz;
    /* load governor: act on the predicted measured load factor, whatever the size of the command */
    float rate = (j->nz - f->nz_meas) / fmaxf(dt, 1e-3f);
    f->nz_meas = j->nz;
    f->nz_rate += (rate - f->nz_rate) * vclampf(dt / 0.05f, 0.0f, 1.0f);
    float over = j->nz + FPEC_NZ_LEAD * fmaxf(f->nz_rate, 0.0f) - FPEC_NZ_SOFT;
    f->nz_trim = vclampf(f->nz_trim + (over > 0.0f ? FPEC_NZ_TRIM_KI * over : -FPEC_NZ_TRIM_REL) * dt, 0.0f, FPEC_NZ_TRIM_MAX);
    if (!f->push && (f->nz_trim > 0.0f || over > 0.0f))
        nz = fmaxf(fminf(nz, F16_NZ_MAX - 0.45f) - f->nz_trim - FPEC_NZ_TRIM_KP * fmaxf(over, 0.0f), FPEC_PULL_MIN_NZ);
    /* pitch damper: a pitch rate far from the steady value for the present load is the start of the FLCS limit cycle */
    float nz_level = -qrot(j->rb.q, v3(0.0f, 0.0f, -1.0f)).z;
    float dq = j->rb.omega.y - VIPER_G0 * (j->nz - nz_level) / fmaxf(j->V, 80.0f);
    if (fabsf(dq) > FPEC_Q_DEAD) nz -= FPEC_Q_KD * (dq - copysignf(FPEC_Q_DEAD, dq));
    /* angle-of-attack guard */
    float adeg = j->alpha / FD2R;
    if (adeg > FPEC_AOA_HI) nz = fminf(nz, fmaxf(j->nz - FPEC_AOA_K * (adeg - FPEC_AOA_HI), 0.0f));
    if (!f->push && adeg < FPEC_AOA_LO) nz = fmaxf(nz, 1.0f);
    f->nz_ceiling = nz;
    nz += f->res_pitch * f->res_scale * FPEC_RES_MAX;
    f->limiter_active = (uint8_t)(j->alpha > 17.0f * FD2R || nz > j->flcs_nz_hi + 0.05f);
    out->pitch = vclampf(nz, F16_NZ_MIN, F16_NZ_MAX);
    speed_control(f, j, out, dt, 0);
    out->gear = f->gear_cmd;
}

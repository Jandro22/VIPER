/* viper_mouseaim.c - mouse-aim instructor (see viper_mouseaim.h).  NED world frame, body x nose / y right / z belly. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_fpec.h"
#include "viper_dynamics.h"
#include "viper_mouseaim.h"

#define D2R 0.017453293f

static Vec3 unit(Vec3 v, Vec3 fallback) { float n = v3len(v); return n > 1e-6f ? v3scale(v, 1.0f / n) : fallback; }
static float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static float smooth01(float x) { x = clampf(x, 0.0f, 1.0f); return x * x * (3.0f - 2.0f * x); }
static float wrap(float a) { return atan2f(sinf(a), cosf(a)); }

void viper_mouseaim_reset(ViperMouseAim* m, const JetState* j) {
    uint8_t en = m->enabled;
    memset(m, 0, sizeof(*m));
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0));
    m->aim = m->aim_f = unit(j->rb.vel, nose);
    m->throttle = j->ab > 0.05f ? 1.0f + 0.5f * j->ab : fmaxf(j->power, 0.85f);
    m->nz_prev = 1.0f; m->rudder_sign = -1.0f; m->gear = j->gear_pos > 0.5f; m->enabled = en; m->initialised = 1;
}

void viper_mouseaim_orbit(ViperMouseAim* m, Vec3 r, Vec3 u, float yaw, float pitch) {
    /* small rotations about the camera axes; keep the aim a unit vector */
    Vec3 a = m->aim;
    a = v3add(a, v3scale(r, yaw));
    a = v3add(a, v3scale(u, pitch));
    m->aim = unit(a, m->aim);
}

void viper_mouseaim_cmd(ViperMouseAim* m, const JetState* j, const ViperWorld* w, ViperCmd* out, float dt) {
    if (!m->initialised) viper_mouseaim_reset(m, j);
    viper_cmd_neutral(out);
    float th = clampf(m->throttle, 0.0f, 1.5f);
    out->throttle = fminf(th, 1.0f); out->ab = th > 1.0f ? (th - 1.0f) * 2.0f : 0.0f;
    out->speedbrake = m->speedbrake ? 1.0f : 0.0f; out->gear = m->gear;
    out->brake_l = out->brake_r = m->brake ? 1.0f : 0.0f;

    /* filtered set-point (kills mouse DPI steps) */
    float k = 1.0f - expf(-dt / VMA_AIM_TAU);
    m->aim_f = unit(v3add(m->aim_f, v3scale(v3sub(m->aim, m->aim_f), k)), m->aim);
    Vec3 d = m->aim_f;
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0)), right = qrot(j->rb.q, v3(0, 1, 0)), lift = v3scale(qrot(j->rb.q, v3(0, 0, 1)), -1.0f);

    if (j->wow) {                                     /* on the runway: pitch rate toward the aim elevation, steer by yaw */
        float el_err = asinf(clampf(-d.z, -1, 1)) - j->pitch;
        out->pitch = clampf(1.5f * el_err, -0.15f, 0.15f);
        out->roll = 0.0f;
        float az_err = wrap(atan2f(d.y, d.x) - j->yaw);
        out->nws = clampf(2.0f * az_err, -1, 1); out->rudder = out->nws;
        m->theta = acosf(clampf(v3dot(nose, d), -1, 1)); m->blend = 0.0f; m->nz_prev = 1.0f;
        goto overrides_ground;
    }
    {
        Vec3 vhat = unit(j->rb.vel, nose);
        float c = clampf(v3dot(vhat, d), -1.0f, 1.0f);
        float theta = acosf(c);
        Vec3 perp = unit(v3sub(d, v3scale(vhat, c)), lift);
        float V = fmaxf(j->V, 60.0f);
        float gav = viper_g_avail(j, w);
        float blend = smooth01((theta / D2R - VMA_PRECISION_DEG) / (VMA_MANOEUVRE_DEG - VMA_PRECISION_DEG));
        float rate = (1.0f + (VMA_TURN_GAIN - 1.0f) * blend) * fminf(theta, 1.2f);  /* rad/s path rate wanted */
        float a_max = fmaxf(gav - 0.5f, 1.0f) * VIPER_G0;
        Vec3 a_turn = v3scale(perp, fminf(V * rate, a_max));
        {   /* precision regime: at most ~30 deg of bank for lateral corrections (the rudder does the fine aim) */
            Vec3 side = unit(v3cross(v3(0, 0, -1), vhat), right);
            float lat = v3dot(a_turn, side), cap = VIPER_G0 * (0.58f + 8.0f * blend);
            if (fabsf(lat) > cap) a_turn = v3add(a_turn, v3scale(side, (lat > 0 ? cap : -cap) - lat));
        }
        Vec3 g = v3(0, 0, VIPER_G0);
        Vec3 g_perp = v3sub(g, v3scale(vhat, v3dot(g, vhat)));
        Vec3 L = v3sub(a_turn, g_perp);                                           /* lift acceleration needed */
        float Lmag = v3len(L);
        Vec3 la = unit(v3sub(lift, v3scale(vhat, v3dot(lift, vhat))), lift);
        Vec3 Ld = unit(L, la);
        float phi = atan2f(v3dot(v3cross(la, Ld), vhat), v3dot(la, Ld));        /* bank error, + = roll right */

        /* One law for both regimes.  The wanted lift L = turn acceleration - gravity, so for a small error L points almost
         * straight up and the wings stay near level by themselves; the roll gain is high in the manoeuvre regime and low in
         * the precision regime, where the pull is the exact projection of L on the current lift axis (no rolling for
         * small corrections, no wing rocking). */
        /* roll: proportional on the bank error with a strong roll-rate derivative term, and a smooth tanh limit instead of a
         * hard clamp, so small corrections never whip the wings; the precision regime uses a much lower gain */
        float k_roll = VMA_ROLL_GAIN * (0.22f + 0.78f * blend);
        float kd = 0.16f + 0.10f * (1.0f - blend);
        float p_lim = VMA_P_MAX * (0.35f + 0.65f * blend);
        float p = p_lim * tanhf(k_roll * (phi - kd * j->rb.omega.x) / p_lim);
        float cphi = cosf(phi);
        float nz_man = fabsf(phi) > 100.0f * D2R ? 1.0f : (Lmag / VIPER_G0) * clampf(cphi, 0.3f, 1.0f);
        float nz_pre = (Lmag / VIPER_G0) * cphi;
        float nz = blend * nz_man + (1.0f - blend) * nz_pre;
        float bank = j->roll;
        (void)right;
        nz = clampf(nz, VMA_NZ_MIN, gav * 0.98f);
        float slew = VMA_NZ_SLEW * dt;
        {   /* coordinated rudder for the fine lateral aim (precision regime only) */
            float yaw_err = v3dot(v3sub(d, vhat), right);
            out->rudder = clampf(m->rudder_sign * (5.0f * yaw_err - 1.5f * j->rb.omega.z) * (1.0f - blend), -0.5f, 0.5f);
        }
        nz = clampf(nz, m->nz_prev - slew, m->nz_prev + slew);
        out->pitch = nz; out->roll = p;
        m->theta = theta; m->blend = blend;
        if (m->gear) { out->pitch = 0.0f; out->roll = clampf(bank + p * 0.5f, -1.0f, 1.0f); }   /* gear down: attitude targets */
        /* keyboard overrides replace their channel */
        if (m->pitch_ovr) out->pitch = m->pitch_ovr > 0 ? gav * 0.98f : VMA_NZ_MIN;
        if (m->roll_ovr) out->roll = (float)m->roll_ovr * VMA_P_MAX;
        if (m->yaw_ovr) out->rudder = (float)m->yaw_ovr;
        if (m->pitch_ovr) out->pitch = clampf(out->pitch, m->nz_prev - slew, m->nz_prev + slew);
        m->nz_prev = out->pitch; m->roll_prev = out->roll;
        return;
    }
overrides_ground:
    if (m->yaw_ovr) { out->nws = (float)m->yaw_ovr; out->rudder = (float)m->yaw_ovr; }
    if (m->pitch_ovr) out->pitch = 0.15f * (float)m->pitch_ovr;
}

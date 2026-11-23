/* viper_flcs.c - 100 Hz F-16 style fly-by-wire inner loop.
 *  Combat mode (gear up, airborne): pitch stick = Nz command, AoA/Nz limiter, roll-rate command,
 *     yaw damper + sideslip auto-coordination.
 *  Takeoff/landing mode (gear down or WoW): pitch stick = pitch-rate command with integrator,
 *     NWS below 60 kt blending into aero rudder above. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

#define DEG2RAD 0.017453293f
#define RAD2DEG 57.29578f

/* gains */
#define K_NZ    0.025f   /* rad per G */
#define KI_NZ   0.040f   /* rad per G per s */
#define K_Q     0.080f   /* rad per rad/s (q damping, combat mode) */
#define K_QR    0.120f   /* rad per rad/s (rate-command mode, P) */
#define KI_QR   0.150f   /* rad per rad/s per s */
#define K_P     0.300f   /* rad per rad/s (roll rate) at reference qbar */
#define K_BETA  2.000f   /* rudder per rad sideslip */
#define K_R     0.300f   /* yaw damper */
#define QREF    24500.0f

static float sched(float qbar) { return vclampf(QREF / (qbar < 1.0f ? 1.0f : qbar), 0.25f, 6.0f); }

void viper_flcs_prime(JetState* j) {
    /* de = -(P + I) with P ~ 0  ->  I = -de_trim ; de_trim = Cm0/0.0165 deg  */
    float cm0 = viper_aero_cm0(j->alpha);
    float de_trim = (cm0 / 0.0165f) * DEG2RAD;
    j->flcs_integ = -vclampf(de_trim, -F16_DE_MAX, F16_DE_MAX);
    j->de_cmd = vclampf(de_trim, -F16_DE_MAX, F16_DE_MAX);
    j->de = j->de_cmd;
    j->r_wash = j->rb.omega.z;
}

void viper_flcs_update(JetState* j, const ViperCmd* c, const ViperWorld* w, float dt) {
    const float q = j->rb.omega.y, p = j->rb.omega.x, r = j->rb.omega.z;
    int ground = (j->wow || j->gear_pos > 0.5f) ? 1 : 0;
    if (ground != j->flcs_ground_mode) {            /* bumpless transfer */
        j->flcs_integ = -j->de_cmd;
        j->flcs_ground_mode = (uint8_t)ground;
    }
    float s = sched(j->qbar);
    float de;

    if (!ground) {
        float nzmax = fminf(w->preset.max_g, F16_NZ_MAX);
        float nz_cmd = vclampf(c->pitch, F16_NZ_MIN, nzmax);
        /* AoA limiter: never command more Nz than the limit alpha can generate */
        float W = j->mass * VIPER_G0;
        float nz_hi = j->qbar * F16_S * viper_aero_cl_table(F16_ALPHA_LIM) / W;
        float nz_lo = j->qbar * F16_S * viper_aero_cl_table(-12.0f * DEG2RAD) / W;
        nz_cmd = vclampf(nz_cmd, fminf(nz_lo, 0.0f), fmaxf(nz_hi, 0.0f));
        float err = nz_cmd - j->nz;
        de = -(K_NZ * s * err + j->flcs_integ) + K_Q * s * q;
        if (fabsf(de) < F16_DE_MAX || (de > 0.0f) == (err > 0.0f))
            j->flcs_integ += KI_NZ * s * err * dt;
        j->flcs_integ = vclampf(j->flcs_integ, -F16_DE_MAX, F16_DE_MAX);
    } else {
        float q_cmd = c->pitch;
        /* AoA protection in gear-down mode */
        float a_lim = F16_ALPHA_LIM;
        if (j->alpha > a_lim) q_cmd = fminf(q_cmd, -2.0f * (j->alpha - a_lim));
        float err = q_cmd - q;
        de = -(K_QR * s * err + j->flcs_integ);
        if (fabsf(de) < F16_DE_MAX || (de > 0.0f) == (err > 0.0f))
            j->flcs_integ += KI_QR * s * err * dt;
        j->flcs_integ = vclampf(j->flcs_integ, -F16_DE_MAX, F16_DE_MAX);
    }
    j->de_cmd = vclampf(de, -F16_DE_MAX, F16_DE_MAX);

    /* roll rate */
    float p_cmd = vclampf(c->roll, -3.84f, 3.84f);
    float sr = QREF / vclampf(j->qbar, 6000.0f, 100000.0f);
    j->da_cmd = vclampf(K_P * sr * (p_cmd - p), -F16_DA_MAX, F16_DA_MAX);

    /* yaw: damper + auto-coordination (zero beta), pedal passes through */
    j->r_wash += (r - j->r_wash) * (dt / 1.0f);
    float gs = j->gs;
    float nws_gain = 1.0f - vsmooth(25.7f, 36.0f, gs);      /* 50 kt full -> 70 kt zero */
    float rud_pedal = c->rudder + c->nws * (1.0f - nws_gain);
    float dr = 0.0f;
    if (j->V > 20.0f) dr = K_BETA * j->beta * 0.5f * (ground ? 0.0f : 1.0f) * s - K_R * s * (r - j->r_wash);
    dr += vsatf(rud_pedal) * F16_DR_MAX;
    j->dr_cmd = vclampf(dr, -F16_DR_MAX, F16_DR_MAX);

    /* nose wheel + brakes (ground only) */
    j->nws_angle = j->wow ? vsatf(c->nws) * NWS_MAX_ANGLE * nws_gain : 0.0f;
    j->brake_l = j->wow ? vclampf(c->brake_l, 0.0f, 1.0f) : 0.0f;
    j->brake_r = j->wow ? vclampf(c->brake_r, 0.0f, 1.0f) : 0.0f;

    j->throttle_cmd = vclampf(c->throttle, 0.0f, 1.0f);
    j->ab_cmd = vclampf(c->ab, 0.0f, 1.0f);
    j->speedbrake_cmd = vclampf(c->speedbrake, 0.0f, 1.0f);
    j->gear_cmd = c->gear ? 1 : 0;
}

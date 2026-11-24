/* viper_flcs.c - 100 Hz F-16 style fly-by-wire inner loop.
 *  Combat mode (gear up, airborne): pitch stick = Nz command, AoA/Nz limiter, roll-rate command,
 *     yaw damper + sideslip auto-coordination.
 *  Landing mode (gear down airborne): pitch and roll sticks = self-centering attitude targets.
 *  Weight-on-wheels keeps takeoff pitch-rate control and NWS. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

#define DEG2RAD 0.017453293f
#define RAD2DEG 57.29578f

/* gains */
#define K_NZ    0.050f   /* rad per G (direct normal-acceleration feedback) */
#define KI_NZ   0.020f   /* rad per G per s */
#define K_Q     0.080f   /* rad per rad/s (q damping, combat mode) */
#define K_QR    0.350f   /* rad per rad/s (rate-command mode, P) */
#define KI_QR   0.040f   /* rad per rad/s per s */
#define K_P     0.300f   /* rad per rad/s (roll rate) at reference qbar */
#define K_BETA  1.000f   /* rudder per rad sideslip; lower low-qbar loop gain avoids approach oscillation */
#define K_R     0.300f   /* yaw damper */
#define QREF    24500.0f
#ifndef VIPER_CRUISE_STAB
#define VIPER_CRUISE_STAB 1
#endif

static float sched(float qbar) { return vclampf(QREF / (qbar < 1.0f ? 1.0f : qbar), 0.25f, 6.0f); }

static float trim_elevator(float alpha, float qbar, float rho) {
    float lo = -F16_DE_MAX, hi = F16_DE_MAX;
    float cm_lo = viper_aero_cm_at_state(alpha, lo, qbar, rho);
    float cm_hi = viper_aero_cm_at_state(alpha, hi, qbar, rho);
    if (cm_lo * cm_hi > 0.0f)
        return fabsf(cm_lo) < fabsf(cm_hi) ? lo : hi;
    for (int i = 0; i < 12; i++) {
        float mid = 0.5f * (lo + hi);
        float cm_mid = viper_aero_cm_at_state(alpha, mid, qbar, rho);
        if ((cm_mid > 0.0f) == (cm_lo > 0.0f)) lo = mid;
        else hi = mid;
    }
    return 0.5f * (lo + hi);
}

void viper_flcs_prime(JetState* j) {
    /* Solve the tabulated zero-rate pitching moment for a bumpless trim. */
    float de_trim = trim_elevator(j->alpha, j->qbar, j->rho);
    j->flcs_integ = -de_trim;
    j->flcs_cache_age = 0;
    j->de_cmd = de_trim;
    j->de = j->de_cmd;
    j->r_wash = j->rb.omega.z;
}

void viper_flcs_update(JetState* j, const ViperCmd* c, const ViperWorld* w, float dt) {
    const float q = j->rb.omega.y, p = j->rb.omega.x, r = j->rb.omega.z;
    int ground = (j->wow || j->gear_pos > 0.5f) ? 1 : 0;
    int gear_air = !j->wow && j->gear_pos > 0.5f;
    /* Auto-GCAS (clean airborne only): predicted ground impact within 3.5 s below 900 m AGL -> level the wings and pull */
    int gcas = 0;
    if (!j->wow && j->gear_pos < 0.5f && j->rb.vel.z > 1.0f) {
        /* trigger on the predicted pull-out: altitude lost in a 6 G recovery from sink rate vz is vz^2 / (2*5*g); add margin + roll/latency */
        float vz = j->rb.vel.z;
        float need = 1.4f * vz * vz / (2.0f * 5.0f * VIPER_G0) + 0.6f * vz + 80.0f;
        if (j->agl < need) gcas = 1;
    }
    if (ground != j->flcs_ground_mode) {            /* bumpless transfer */
        j->flcs_integ = -j->de_cmd;
        j->flcs_ground_mode = (uint8_t)ground;
        j->flcs_cache_age = 0;
    }
    float s = sched(j->qbar);
    float de;
    float q_cmd;

    if (!ground) {
        float nzmax = fminf(w->preset.max_g, 14.0f);
        float nz_cmd = vclampf(c->pitch, F16_NZ_MIN, nzmax);
        if (gcas) nz_cmd = (cosf(j->roll) > 0.3f) ? fminf(6.0f, nzmax) : 1.0f;     /* Auto-GCAS: pull only once the lift vector is up */
        /* 100 Hz alpha / q-bar envelope protection (gear-up): lift-limited G ceiling at CL 1.15, and an AoA taper 15 -> 20 deg to 1 G,
           0 G beyond 22 deg, so the jet cannot be driven into the deep-stall bucket */
        if (!gcas) {
            float nz_q = fmaxf(1.0f, j->qbar * F16_S * 1.15f / (j->mass * VIPER_G0));
            nz_cmd = fminf(nz_cmd, nz_q);
            float aoa = j->alpha / DEG2RAD;
            if (aoa > 15.0f) nz_cmd = fminf(nz_cmd, 1.0f + (nz_cmd - 1.0f) * vclampf((20.0f - aoa) / 5.0f, 0.0f, 1.0f));
            if (aoa > 22.0f) nz_cmd = fminf(nz_cmd, 0.0f);
        }
        /* AoA limiter: never command more Nz than the limit alpha can generate */
        /* The AoA/Nz envelope and the tabulated trim elevator vary slowly: refresh them at 25 Hz, not 100 Hz
           (each refresh costs ~14 tabulated-aero evaluations). */
        if (j->flcs_cache_age == 0 || j->flcs_cache_age >= 4 || ground != j->flcs_ground_mode) {
            float W = j->mass * VIPER_G0;
            j->flcs_nz_hi = j->qbar * F16_S * viper_aero_cl_at(F16_ALPHA_LIM, j->qbar, j->rho) / W;
            j->flcs_nz_lo = j->qbar * F16_S * viper_aero_cl_at(-12.0f * DEG2RAD, j->qbar, j->rho) / W;
            j->flcs_de_trim = trim_elevator(j->alpha, j->qbar, j->rho);
            j->flcs_cache_age = 0;
        }
        j->flcs_cache_age++;
        float nz_hi = j->flcs_nz_hi, nz_lo = j->flcs_nz_lo;
        nz_cmd = vclampf(nz_cmd, fminf(nz_lo, 0.0f), fmaxf(nz_hi, 0.0f));
        float err = nz_cmd - j->nz;
        float de_trim = j->flcs_de_trim;
        de = de_trim - (K_NZ * s * err + j->flcs_integ) + K_Q * s * q;
        /* The measured AoA guard unloads before the high-alpha tables enter
           their post-stall region; the normal-G loop remains the primary command. */
        const float alpha_warn = 20.0f * DEG2RAD;
        if (j->alpha > alpha_warn)
            de = fmaxf(de, de_trim + 3.0f * (j->alpha - alpha_warn));
        if (j->alpha > F16_ALPHA_LIM)
            de = fmaxf(de, F16_DE_MAX);
        if (fabsf(de) < F16_DE_MAX || (de > 0.0f) == (err > 0.0f))
            j->flcs_integ += KI_NZ * s * err * dt;
    } else {
        q_cmd = gear_air ? vclampf(2.0f * (c->pitch - j->pitch) - 0.5f * q, -0.07f, 0.07f) : c->pitch;
        /* Keep the landing/takeoff attitude inside the gear-down tail-clearance envelope. */
        const float alpha_warn = 12.0f * DEG2RAD;
        const float alpha_limit = 13.0f * DEG2RAD;
        const float pitch_warn = 11.0f * DEG2RAD;
        const float pitch_limit = 12.0f * DEG2RAD;
        if (j->alpha > alpha_warn) q_cmd = fminf(q_cmd, 3.0f * (alpha_limit - j->alpha));
        if (j->alpha > alpha_limit) q_cmd = fminf(q_cmd, -4.0f * (j->alpha - alpha_limit));
        if (j->pitch > pitch_warn) q_cmd = fminf(q_cmd, 3.0f * (pitch_limit - j->pitch));
        if (j->pitch > pitch_limit) q_cmd = fminf(q_cmd, -4.0f * (j->pitch - pitch_limit));
        float q_err = q_cmd - q;
        de = -(K_QR * s * q_err + j->flcs_integ);
        if (fabsf(de) < F16_DE_MAX || (de > 0.0f) == (q_err > 0.0f))
            j->flcs_integ += KI_QR * s * q_err * dt;
    }
    j->flcs_integ = vclampf(j->flcs_integ, -F16_DE_MAX, F16_DE_MAX);
    j->de_cmd = vclampf(de, -F16_DE_MAX, F16_DE_MAX);

    /* Gear-down flight commands a bank target; the centered action bin
       returns to wings level and damps residual roll rate. */
    float p_cmd = gear_air ? vclampf(2.0f * (c->roll - j->roll) - 0.7f * p, -0.8f, 0.8f) :
                  (j->wow ? 0.0f : vclampf(c->roll, -3.84f, 3.84f));
    /* neutral-stick cruise stabiliser (clean airborne only): a centred roll command with a small bank levels the wings,
       so a one-bin quantisation error in a cruise leg cannot ratchet into a spiral */
    if (VIPER_CRUISE_STAB && !gear_air && !j->wow && fabsf(c->roll) < 0.05f && fabsf(j->roll) < 15.0f * DEG2RAD)
        p_cmd = vclampf(-1.2f * j->roll - 0.5f * p, -0.6f, 0.6f);
    if (gcas) p_cmd = vclampf(-2.5f * j->roll - 0.5f * p, -2.0f, 2.0f);
    if (!ground && !gcas) {   /* high-AoA roll washout: 100% at 15 deg -> 20% at 22 deg */
        float aoa = j->alpha / DEG2RAD;
        p_cmd *= 1.0f - 0.8f * vclampf((aoa - 15.0f) / 7.0f, 0.0f, 1.0f);
    }
    float sr = vclampf(QREF / vclampf(j->qbar, 6000.0f, 100000.0f), 0.25f, 2.5f);
    /* NASA table delta-a sign produces negative Cl for positive deflection. */
    j->da_cmd = vclampf(-K_P * sr * (p_cmd - p), -F16_DA_MAX, F16_DA_MAX);

    /* yaw: damper + auto-coordination (zero beta), pedal passes through */
    j->r_wash += (r - j->r_wash) * (dt / 1.0f);
    float gs = j->gs;
    float nws_gain = 1.0f - vsmooth(25.7f, 36.0f, gs);      /* 50 kt full -> 70 kt zero */
    float rud_pedal = c->rudder + c->nws * (1.0f - nws_gain);
    float dr = 0.0f;
    /* The yaw damper and beta coordination remain active in flight with gear
       down; only disable beta coordination while weight-on-wheels. */
    float sy = vclampf(s, 0.25f, 2.0f);
    if (j->V > 20.0f) dr = K_BETA * j->beta * 0.5f * (j->wow ? 0.0f : 1.0f) * sy - K_R * sy * (r - j->r_wash);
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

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
#define K_NZ    0.035f   /* rad per G (direct normal-acceleration feedback) */
#define KI_NZ   0.020f   /* rad per G per s */
#define K_Q     0.220f   /* rad per rad/s (q damping, combat mode: the F-16 pitch axis is unstable, rate feedback must dominate) */
#define K_QR    0.350f   /* rad per rad/s (rate-command mode, P) */
#define KI_QR   0.040f   /* rad per rad/s per s */
#define K_P     0.300f   /* rad per rad/s (roll rate) at reference qbar */
#define K_BETA  1.000f   /* rudder per rad sideslip; lower low-qbar loop gain avoids approach oscillation */
#define K_R     0.300f   /* yaw damper */
#ifndef K_BETA_AIR
#define K_BETA_AIR -0.30f  /* NASA-table rudder sign: positive deflection yaws the nose LEFT, so feedback gains are negative in this form */
#endif
#ifndef K_R_AIR
#define K_R_AIR -0.80f
#endif
#ifndef GD_KB
#define GD_KB -0.25f
#endif
#ifndef GD_KR
#define GD_KR -0.3f
#endif
#define QREF    24500.0f
#define AOA_SOFT (23.0f * DEG2RAD)   /* lift ceiling is computed at this alpha */
#define AOA_HARD (25.0f * DEG2RAD)   /* hard nose-down backstop */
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
    /* Terrain look-ahead (cycle 7): the check above only sees the nadir AGL and the jet's own sink rate, so a level jet closing on a rising ridge face
       was never protected. Sample the terrain along the velocity vector (1.5 / 3 / 5 s): a rise of dh over tau seconds is an extra closure dh/tau, and the
       same pull-out formula is applied to the clearance that is left. On flat terrain rise == 0 and this reduces exactly to the legacy test. */
    if (!gcas && !j->wow && j->gear_pos < 0.5f && j->agl < 2600.0f && w->hm_n >= 2) {
        float h0 = viper_ground_height(w, j->rb.pos.x, j->rb.pos.y);
        for (int k = 0; k < 3 && !gcas; k++) {
            float tau = (k == 0) ? 1.5f : (k == 1 ? 3.0f : 5.0f);
            float rise = viper_ground_height(w, j->rb.pos.x + j->rb.vel.x * tau, j->rb.pos.y + j->rb.vel.y * tau) - h0;
            if (rise <= 0.0f) continue;
            float vn = fmaxf(j->rb.vel.z, 0.0f) + rise / tau;                       /* closure rate on the terrain, m/s */
            float need_r = 1.4f * vn * vn / (2.0f * 5.0f * VIPER_G0) + 0.6f * vn + 80.0f;
            if (j->agl - rise < need_r) gcas = 1;
        }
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
        /* The AoA/Nz envelope and the tabulated trim elevator vary slowly: refresh them at 25 Hz, not 100 Hz
           (each refresh costs ~14 tabulated-aero evaluations). They are only used as feed-forward / ceilings; the
           alpha protection below runs every tick on the measured state. */
        if (j->flcs_cache_age == 0 || j->flcs_cache_age >= 4 || ground != j->flcs_ground_mode) {
            float W = j->mass * VIPER_G0;
            j->flcs_nz_hi = j->qbar * F16_S * viper_aero_cl_at(AOA_SOFT, j->qbar, j->rho) / W;          /* lift available at the SOFT alpha limit */
            j->flcs_nz_lo = j->qbar * F16_S * viper_aero_cl_at(-11.0f * DEG2RAD, j->qbar, j->rho) / W;
            j->flcs_de_trim = trim_elevator(j->alpha, j->qbar, j->rho);
            j->flcs_cache_age = 0;
        }
        j->flcs_cache_age++;
        float nz_hi = j->flcs_nz_hi, nz_lo = j->flcs_nz_lo;
        nz_cmd = vclampf(nz_cmd, fminf(nz_lo, 0.0f), fmaxf(nz_hi, 0.0f));
        /* predictive alpha protection, symmetric: alpha_p = alpha + tau*q looks ahead of the airframe response, then a smooth
           proportional pitch-over (positive side 14 -> 22 deg, negative side -4 -> -10 deg); no step discontinuities */
        float alpha_p = j->alpha + 0.12f * q;
        if (!gcas) {
            /* bounded taper (never a large opposing command): positive side the commanded G shrinks to 1 G at alpha_p = 23 deg and to
               0 G at 25 deg; negative side a negative-G request fades to +1 G between alpha_p = -3 and -9 deg */
            if (alpha_p > 17.0f * DEG2RAD) {
                float t = vclampf((23.0f * DEG2RAD - alpha_p) / (6.0f * DEG2RAD), 0.0f, 1.0f);
                float cap = 1.0f + (nz_cmd - 1.0f) * t;
                if (alpha_p > 23.0f * DEG2RAD) cap = fminf(cap, 1.0f - 1.0f * vclampf((alpha_p - 23.0f * DEG2RAD) / (2.0f * DEG2RAD), 0.0f, 1.0f));
                nz_cmd = fminf(nz_cmd, cap);
            }
            if (alpha_p < -6.0f * DEG2RAD) {          /* inverted level flight needs alpha of about -3..-6 deg at combat speeds: the taper starts below that */
                float t = vclampf((alpha_p + 12.0f * DEG2RAD) / (6.0f * DEG2RAD), 0.0f, 1.0f);
                float floor_ = 1.0f + (fminf(nz_cmd, 1.0f) - 1.0f) * t;
                nz_cmd = fmaxf(nz_cmd, floor_);
                if (alpha_p < -12.0f * DEG2RAD) nz_cmd = fmaxf(nz_cmd, 1.0f);
            }
        }
        /* command slew limit: a step stick input must not slam the elevator against its stop */
        if (j->flcs_nzc == 0.0f) j->flcs_nzc = j->nz;
        float dn = nz_cmd - j->flcs_nzc, lim = (dn > 0.0f ? 30.0f : 45.0f) * dt;
        j->flcs_nzc += vclampf(dn, -lim, lim);
        float nzc = j->flcs_nzc;
        float err = nzc - j->nz;
        float de_trim = j->flcs_de_trim;
        de = de_trim - (K_NZ * s * err + j->flcs_integ) + K_Q * s * q;
        /* hard backstop deep in the stall region: full nose-down authority, and the integrator is dumped */
        if (j->alpha > AOA_HARD) { de = fmaxf(de, de_trim + 4.0f * (j->alpha - AOA_HARD) + 0.25f); j->flcs_integ *= 0.98f; }
        if (j->alpha < -0.55f * AOA_HARD) { de = fminf(de, de_trim - 4.0f * (-0.55f * AOA_HARD - j->alpha) - 0.15f); j->flcs_integ *= 0.98f; }
        /* conditional integration (anti-windup): only near the command, only unsaturated, never while the alpha protection is active */
        int prot = (alpha_p > 17.0f * DEG2RAD) || (alpha_p < -6.0f * DEG2RAD);
        if (fabsf(err) < 1.5f && fabsf(de) < F16_DE_MAX && !prot)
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
    if (!ground && !gcas) {   /* roll-rate cap shrinks smoothly with |alpha| (15 -> 24 deg) and |beta| (6 -> 14 deg) so rolling never feeds a departure */
        float aoa = fabsf(j->alpha) / DEG2RAD, bet = fabsf(j->beta) / DEG2RAD;
        p_cmd *= (1.0f - 0.85f * vclampf((aoa - 15.0f) / 9.0f, 0.0f, 1.0f)) * (1.0f - 0.7f * vclampf((bet - 6.0f) / 8.0f, 0.0f, 1.0f));
        /* G-dependent roll limiter: full 220 dps below 3 G, shrinking to 35% at 8 G+, so a max-pull + max-roll command cannot create inertial coupling */
        float gl = fmaxf(j->nz, j->flcs_nzc);
        p_cmd *= 1.0f - 0.65f * vclampf((gl - 3.0f) / 5.0f, 0.0f, 1.0f);
    }
    if (!ground) {                /* roll-acceleration limit: a full-rate reversal takes ~0.6 s, so bin flips cannot slam the ailerons into overshoot */
        float dpc = p_cmd - j->flcs_pc, lim = 12.0f * dt;
        j->flcs_pc += vclampf(dpc, -lim, lim);
        p_cmd = j->flcs_pc;
    } else j->flcs_pc = p;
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
    if (!ground && j->V > 20.0f) {
        /* stability-axis roll coordination: a body-axis roll rate p at angle of attack alpha needs yaw rate r = p*tan(alpha) to keep
           beta at zero; the yaw damper works on the DEVIATION from that, plus sideslip feedback (inertial-coupling / dutch-roll damping) */
        float r_stab = vclampf(p * tanf(vclampf(j->alpha, -0.45f, 0.45f)), -1.0f, 1.0f);
        dr = K_BETA_AIR * j->beta * sy - K_R_AIR * sy * (r - r_stab - j->r_wash);
    } else if (j->V > 20.0f) {
        if (j->wow) dr = -K_R * sy * (r - j->r_wash);                                   /* ground roll: legacy yaw damper (nose-wheel steering dominates) */
        else dr = GD_KB * j->beta * sy - GD_KR * sy * (r - j->r_wash);                  /* gear-down flight: same NASA-table rudder sign as the clean air-mode loop */
    }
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

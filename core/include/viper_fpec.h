/* viper_fpec.h - Layer 2: two-rate flight-path executive control (design doc section 5) and the read-only Layer 0 queries
 * it needs (g available, AoA margin, a replica of the frozen Auto-GCAS predicate). */
#ifndef VIPER_FPEC_H
#define VIPER_FPEC_H
#include "viper_types.h"
#include "viper_iface.h"
#include "viper_dynamics.h"

/* guidance law */
#ifndef FPEC_K_TURN
#define FPEC_K_TURN        1.4f     /* 1/s: path-angle gain inside the linear region */
#endif
#define FPEC_KD            0.25f    /* damping on the achieved path rate (linear region only) */
#ifndef FPEC_GAVAIL_MARGIN
#define FPEC_GAVAIL_MARGIN 0.985f   /* share of g_avail the guidance may demand */
#endif
#define FPEC_PUSH_MAX_G    0.8f     /* push allowed only for |f_perp| <= this (g) */
#define FPEC_PUSH_FADE_G   0.6f
#define FPEC_PUSH_LATCH_S  0.5f
#define FPEC_LAMBDA_NEG    0.5f
#define FPEC_PULL_MIN_NZ   0.2f
#ifndef FPEC_NZ_BANK_FLOOR
#define FPEC_NZ_BANK_FLOOR 0.85f   /* share of the pull kept while rolling through bank errors below 80 deg (fades out by 120) */
#endif
#ifndef FPEC_BF_LO
#define FPEC_BF_LO         90.0f    /* deg of bank error where the floor starts / finishes fading */
#define FPEC_BF_HI         135.0f
#endif
/* lift-vector tracker */
#define FPEC_P_MAX         3.84f    /* rad/s, FLCS roll command limit */
#ifndef FPEC_K_PHI
#define FPEC_K_PHI         6.0f     /* 1/s */
#endif
#ifndef FPEC_ROLL_LEAD
#define FPEC_ROLL_LEAD     0.08f    /* s of roll-rate lead */
#endif
#ifndef FPEC_A_ROLL
#define FPEC_A_ROLL        7.0f
#endif
#ifndef FPEC_ROLL_AOA_CUT
#define FPEC_ROLL_AOA_CUT  0.3f     /* share of roll authority removed between 9 and 18 deg AoA */
#endif
#ifndef FPEC_ROLL_SLEW
#define FPEC_ROLL_SLEW     7.0f     /* rad/s^2 */
#endif     /* rad/s^2 used for the stopping profile (FLCS slews at 12) */
#ifndef FPEC_K_PHI_LOWG
#define FPEC_K_PHI_LOWG    0.35f    /* share of the bank gain kept near 1 g, where the roll loop is prone to a limit cycle */
#endif
#ifndef FPEC_COOL_S
#define FPEC_COOL_S        2.5f     /* after a pitch excursion: seconds under a reduced Nz ceiling so the FLCS limit cycle damps */
#define FPEC_COOL_FRAC     0.65f    /* share of g_avail allowed during that time */
#ifndef FPEC_COOL_ALPHA
#define FPEC_COOL_ALPHA    2.0f     /* deg: low AoA with the nose dropping while a pull is commanded = the oscillation */
#define FPEC_COOL_Q        0.05f    /* rad/s of nose-down pitch rate */
#endif
#endif
#ifndef FPEC_NZ_ONSET_HI
#define FPEC_NZ_ONSET_HI   30.0f    /* g/s at high EAS, where the pitch loop is stiff enough (30 = the FLCS's own slew) */
#define FPEC_ONSET_EAS_LO  185.0f   /* m/s: onset limit blends from NZ_ONSET to NZ_ONSET_HI across this EAS band */
#define FPEC_ONSET_EAS_HI  225.0f
#endif
#ifndef FPEC_ONSET_FREE_G
#define FPEC_ONSET_FREE_G  2.5f     /* g: commands up to here are never onset limited (gentle tracking, bomb runs) */
#endif
/* Measured-state protections.  The frozen FLCS settles above its Nz command, overshoots in roll and can limit-cycle in
 * pitch; each protection watches the measured state and pulls the command back before the excursion. */
#ifndef FPEC_NZ_SOFT
#define FPEC_NZ_SOFT       8.6f     /* g: predicted measured load factor above this trims the command */
#endif
#ifndef FPEC_NZ_TRIM_KI
#define FPEC_NZ_TRIM_KI    8.0f     /* 1/s: trim build-up per g of excess */
#endif
#ifndef FPEC_NZ_TRIM_REL
#define FPEC_NZ_TRIM_REL   1.0f     /* g/s: trim release */
#endif
#ifndef FPEC_NZ_TRIM_KP
#define FPEC_NZ_TRIM_KP    0.8f     /* proportional trim per g of excess */
#endif
#ifndef FPEC_NZ_TRIM_MAX
#define FPEC_NZ_TRIM_MAX   6.0f     /* g */
#endif
#ifndef FPEC_NZ_LEAD
#define FPEC_NZ_LEAD       0.12f    /* s: load-rate lead of the prediction */
#endif
#ifndef FPEC_P_SOFT
#define FPEC_P_SOFT        3.8f     /* rad/s predicted roll rate above which a counter-command is added */
#endif
#ifndef FPEC_P_KD
#define FPEC_P_KD          4.0f     /* counter-command per rad/s of excess */
#endif
#ifndef FPEC_P_LEAD
#define FPEC_P_LEAD        0.30f    /* s: roll-rate lead of the prediction */
#endif
#ifndef FPEC_P_RATE_TAU
#define FPEC_P_RATE_TAU    0.04f    /* s: filter on the measured roll acceleration */
#endif
#ifndef FPEC_Q_DEAD
#define FPEC_Q_DEAD        0.20f    /* rad/s: pitch rate away from the steady value for the load before damping starts */
#endif
#ifndef FPEC_Q_KD
#define FPEC_Q_KD          8.0f     /* g of command per rad/s beyond the deadband */
#endif
#ifndef FPEC_P_LOWG
#define FPEC_P_LOWG        2.8f     /* rad/s: roll command ceiling while little load is demanded */
#endif
#ifndef FPEC_AOA_HI
#define FPEC_AOA_HI        23.5f    /* deg: above this the command is pulled below the measured load */
#define FPEC_AOA_K         0.8f     /* g per deg */
#endif
#ifndef FPEC_AOA_LO
#define FPEC_AOA_LO        -6.0f    /* deg: below this (outside a push) the command is held at 1 g or more */
#endif
#define FPEC_K_FF          0.6f
#ifndef FPEC_NZ_ONSET
#define FPEC_NZ_ONSET      12.0f     /* g/s: Nz onset limit; large steps excite a pitch limit cycle in the frozen FLCS */
#endif
#ifndef FPEC_NZ_BANK_P
#define FPEC_NZ_BANK_P     1.5f
#endif
#ifndef FPEC_ROLL_FULL_EAS
#define FPEC_ROLL_FULL_EAS 275.0f   /* EAS (m/s) at which full roll rate is available */
#endif
#ifndef FPEC_ROLL_LOW_FULL
#define FPEC_ROLL_LOW_FULL 200.0f   /* the same figure used below FPEC_ROLL_BLEND_LO, blending to the one above by _HI */
#define FPEC_ROLL_BLEND_LO 182.0f
#define FPEC_ROLL_BLEND_HI 195.0f
#endif
#ifndef FPEC_ROLL_MIN_FRAC
#define FPEC_ROLL_MIN_FRAC 0.20f
#endif
#ifndef FPEC_EAS_MAX
#define FPEC_EAS_MAX       360.0f   /* m/s EAS (about 700 KEAS): overspeed protection */
#endif
/* energy protection (equivalent airspeed, m/s) */
#define FPEC_VMIN          80.0f
#define FPEC_VMIN_MARGIN   25.0f
/* residual hook (zero in Sprint 1) */
#define FPEC_RES_MAX       1.0f
#define FPEC_KT            0.514444f

#ifdef __cplusplus
extern "C" {
#endif

float viper_daz_rad(int i);
float viper_del_rad(int i);
float viper_gfrac(int i);
float viper_floor_m(int i);
float viper_speed_keas(int i);               /* 0 for VREF / MAXAB */

/* read-only Layer 0 queries */
float viper_g_avail(const JetState* j, const ViperWorld* w);     /* load factor available at the FLCS soft AoA limit */
float viper_aoa_margin(const JetState* j);                       /* rad to the FLCS hard AoA limit */
int   viper_gcas_predict(const JetState* j, const ViperWorld* w);/* same predicate as viper_flcs_update */
float viper_eas(const JetState* j);
float viper_vref(const JetState* j, const ViperWorld* w);

/* deflection frame */
Vec3  viper_lift_axis(const JetState* j, Vec3 vhat);             /* body lift axis projected normal to vhat (unit) */
Vec3  viper_deflect(Vec3 r, Vec3 lift, float az, float el, int frame, float* w_pole);
void  viper_frame_basis(Vec3 r, Vec3 lift, int frame, Vec3* right, Vec3* up, float* w_pole);

void  viper_fpec_reset(FpecState* f, const JetState* j);
/* brain tick: store the command; OWN_VEL is latched here */
void  viper_fpec_command(FpecState* f, const JetState* j, const FpecCmd* c, int frame);
/* guidance (10 Hz) */
void  viper_fpec_guidance(FpecState* f, const JetState* j, const ViperWorld* w, const Airfield* rw, const FpecRef* ref,
                          int frame, float smooth_tau, float dt);
/* Guidance with symmetric CPA aircraft avoidance, below Auto-GCAS authority. */
void viper_fpec_guidance_aircraft(FpecState* f, const JetState* j, const ViperWorld* w, const Airfield* rw, const FpecRef* ref,
                                 int frame, float smooth_tau, float dt, const JetState* aircraft, int count);
/* lift-vector tracker (physics rate): produces the FLCS stick command */
void  viper_fpec_track(FpecState* f, const JetState* j, const ViperWorld* w, const Airfield* rw, ViperCmd* out, float dt);

#ifdef __cplusplus
}
#endif
#endif

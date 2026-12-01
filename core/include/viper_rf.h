/* viper_rf.h - optional sensor physics: knife-edge terrain diffraction, radar-equation detection with aspect-dependent
 * cross-section and a look-down clutter notch, noise jamming, one-way warning receivers and a cloud deck for optical
 * sensors.  Everything is off unless ViperEnv.rf.flags is set.  The equations, their sources and which numbers are this
 * simulator's own assumptions are listed in docs/PHYSICS_SOURCES.md. */
#ifndef VIPER_RF_H
#define VIPER_RF_H

#include "viper_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VIPER_RF_DIFFRACTION 1u  /* radio paths lose power over terrain instead of being blocked outright */
#define VIPER_RF_RADAR       2u  /* radar equation, aspect cross-section, clutter notch, search + fire-control SAM radars,
                                    one-way warning receivers */
#define VIPER_RF_JAMMING     4u  /* noise jamming raises victim noise floors (switches VIPER_RF_RADAR on) */
#define VIPER_RF_CLOUD       8u  /* the cloud deck attenuates infrared and visual sensors */
#define VIPER_RF_ALL         15u

/* wavelengths, m */
#define VIPER_RF_LAMBDA_VHF   1.5f     /* about 200 MHz: ground surveillance radar */
#define VIPER_RF_LAMBDA_L     0.30f    /* about 1 GHz: datalink */
#define VIPER_RF_LAMBDA_X     0.03f    /* about 10 GHz: fighter and fire-control radar, jammers */

/* detection ranges against 1 m^2 with no loss, clutter or jamming, m */
#define VIPER_RF_R0_JET       45000.0f /* the simulator's original fighter-radar figure */
#define VIPER_RF_R0_SAM_FC    31820.0f /* 45 km against the original model's 4 m^2 */
#define VIPER_RF_R0_SAM_VHF   47730.0f /* 1.5 x fire control: the search radar sees first */

/* fighter cross-section lobes, m^2 */
#define VIPER_RF_RCS_NOSE     3.0f
#define VIPER_RF_RCS_BEAM     15.0f
#define VIPER_RF_RCS_TAIL     3.5f

#define VIPER_RF_NOTCH_MS     38.0f
#define VIPER_RF_CLUTTER_DB   20.0f
#define VIPER_RF_CLUTTER_REACH 40000.0f /* m beyond the target in which ground behind it counts as clutter */

#define VIPER_RF_RWR_FACTOR   2.0f     /* warning-receiver range over the emitter's own range against a jet */
#define VIPER_RF_LINK_MARGIN_DB 20.0f  /* extra path loss the datalink survives */

/* noise jamming */
#define VIPER_RF_NOISE_DBW_HZ (-199.0f) /* receiver noise density kT0 F with a 5 dB noise figure */
#define VIPER_RF_JAM_BW_HZ    1.0e9f    /* the jammer's power is spread over this bandwidth */
#define VIPER_RF_GAIN_DBI     34.0f     /* victim main-lobe gain (about a 3 degree beam) */
#define VIPER_RF_BEAM_HALF    0.02618f  /* rad: half of that beam */
#define VIPER_RF_SIDELOBE_DB  30.0f
#define VIPER_RF_ECCM_DB      20.0f     /* calibrated so fire control burns through 1 kW at 12-22 km (PHYSICS_SOURCES.md) */

#define VIPER_RF_CLOUD_BASE   6000.0f
#define VIPER_RF_CLOUD_TOP    7800.0f
#define VIPER_RF_CLOUD_BETA   0.01f
#define VIPER_RF_IR_LOSS      3.0f      /* optical depth at which an infrared seeker loses its target */

#define VIPER_RF_BLOCKED_DB   1000.0f   /* path loss of a masked path when diffraction is off */

static inline int viper_rf_on(const ViperEnv* e, uint32_t bit) {
    uint32_t f = e->rf.flags;
    if (f & VIPER_RF_JAMMING) f |= VIPER_RF_RADAR;
    return (f & bit) != 0;
}

/* ITU-R P.526 single knife edge: one-way loss (dB) at diffraction parameter nu */
float viper_rf_knife_edge_db(float nu);
/* one-way terrain loss (dB) of the path a -> b at wavelength lambda over a 4/3 Earth: the single worst knife edge */
float viper_rf_diffraction_db(const ViperWorld* w, Vec3 a, Vec3 b, float lambda);
/* one-way terrain loss under the env's flags: diffraction, or 0 / VIPER_RF_BLOCKED_DB from the line-of-sight check */
float viper_rf_path_db(const ViperEnv* e, Vec3 a, Vec3 b, float lambda);
/* radar cross-section (m^2) of a jet seen from `from` */
float viper_rf_jet_rcs(const JetState* t, Vec3 from);
/* 1 if terrain or sea lies behind the target within reach and the target's radial ground speed is inside the notch */
int viper_rf_in_clutter_notch(const ViperEnv* e, Vec3 radar, Vec3 target, Vec3 target_vel);
/* jammer-to-noise ratio (linear) at a radar of `team` at `radar` looking at `target`, from every opposing jamming jet */
float viper_rf_jam_to_noise(const ViperEnv* e, int team, Vec3 radar, Vec3 target);
/* detection margin (dB, detected when >= 0) of an X-band or VHF radar: range_1m2 is its range against 1 m^2 */
float viper_rf_radar_margin_db(const ViperEnv* e, int team, Vec3 radar, float range_1m2, float lambda, Vec3 target,
                               Vec3 target_vel, float rcs);
/* a SAM site's fire-control (lambda X) or search (lambda VHF) radar against jet k */
int viper_rf_sam_sees(const ViperEnv* e, const SamState* sm, int jet, float lambda);
/* the same terrain loss, clutter notch and radar equation (without jamming) for a caller that has only a world and the
 * sensor-physics settings */
float viper_rf_world_path_db(const ViperWorld* w, const ViperRF* rf, Vec3 a, Vec3 b, float lambda);
int   viper_rf_world_notch(const ViperWorld* w, const ViperRF* rf, Vec3 radar, Vec3 target, Vec3 target_vel);
float viper_rf_world_margin_db(const ViperWorld* w, const ViperRF* rf, Vec3 radar, float range_1m2, float lambda, Vec3 target,
                               Vec3 target_vel, float rcs);
/* A helicopter rotor's blade flash: a blade broadside to the line of sight returns a short echo whose Doppler spreads up to
 * the tip speed times the sine of the angle between the line of sight and the rotor axis.  It therefore stands clear of the
 * ground clutter that hides a hovering airframe, except seen along the axis.  Detection margin (dB) of a flash of cross-
 * section rcs at the hub: radar equation, terrain loss, clutter where the spread is inside the notch. */
float viper_rf_rotor_margin_db(const ViperWorld* w, const ViperRF* rf, Vec3 radar, float range_1m2, float lambda, Vec3 hub,
                               Vec3 axis, float tip_speed, float rcs);
/* chance that a dwell of dwell_s seconds holds a flash: blades flash once each per turn (twice with an odd number) */
float viper_rf_rotor_flash_share(float dwell_s, int blades, float tip_speed, float radius);
/* a passive receiver at `listener` hears an emitter at `source` whose one-way range is `reach` (free space) */
int viper_rf_hears(const ViperEnv* e, Vec3 source, Vec3 listener, float reach, float lambda);
/* metres of the segment a -> b inside the cloud deck */
float viper_rf_cloud_path_m(const ViperEnv* e, Vec3 a, Vec3 b);
/* factor on the range of an infrared or visual sensor looking along a -> b (1 with clouds off) */
float viper_rf_optic_factor(const ViperEnv* e, Vec3 a, Vec3 b);

#ifdef __cplusplus
}
#endif
#endif

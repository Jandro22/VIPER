/* viper_helo.h - a generic helicopter: 6 degree-of-freedom rigid body with a main rotor (momentum and blade-element
 * thrust, tip-path-plane flapping, ground effect, vortex-ring thrust loss, power limit), tail rotor and fuselage drag, flown
 * by an inner stability-augmentation loop so that a slow decision maker (5 Hz) commands plain velocity, climb rate and
 * heading.  Also what a sensor or a pilot needs near the ground: tree canopy over the real terrain, the radar return of the
 * airframe and of the rotor's blade flash, and an egocentric terrain / canopy / exposure patch.
 *
 * Opt-in and standalone: ViperEnv does not contain a helicopter and nothing else calls this module.  CPU only.  Every
 * airframe figure is this simulator's own assumption for a generic light helicopter, not data of any real type; the rules
 * are listed in docs/PHYSICS_SOURCES.md. */
#ifndef VIPER_HELO_H
#define VIPER_HELO_H

#include "viper_types.h"
#include "viper_iface.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float mass, ixx, iyy, izz;                  /* kg, kg m^2 */
    float radius, tip_speed, solidity, lift_slope, cd0;   /* main rotor: m, m/s, -, per rad, profile drag */
    int   blades;
    float hub_height, hub_stiffness;            /* hub above the centre of mass, m; hub moment per rad of disc tilt, N m */
    float flap_max, flap_tau, flap_damp;        /* disc tilt at full cyclic, rad; its lag and rate damping, s */
    float tail_arm, tail_height, tail_max, tail_damp;     /* m, m, tail thrust at full pedal N, side-velocity damping N s/m */
    float drag_x, drag_y, drag_z;               /* flat-plate drag areas in body axes, m^2 */
    float stabilizer;                           /* pitching moment per (forward x downward airspeed), N s^2/m */
    float damp_p, damp_q, damp_r;               /* airframe rate damping, N m s */
    float power_max;                            /* W at sea-level density */
    float collective_max;                       /* rad */
    float gear_height;                          /* centre of mass above the skids, m */
    float ring_loss;                            /* largest share of thrust lost in the vortex ring state */
    float rcs_nose, rcs_beam, rcs_tail, rcs_flash;        /* radar cross-sections, m^2 (flash: one blade broadside) */
} ViperHeloParams;

typedef struct {
    ViperRB rb;                                 /* NED position and velocity, body-to-NED attitude, body rates */
    float a1, b1;                               /* rotor disc tilt forward and right, rad */
    float inflow;                               /* induced velocity through the disc, m/s */
    float collective, lon, lat, pedal;          /* controls: rad, then -1..1 (forward, right, tail thrust) */
    float azimuth;                              /* rotor angle, rad */
    float thrust, power;                        /* last step: N, W */
    float i_fwd, i_right, i_climb, i_p, i_q, i_r;         /* the inner loop's integrators */
    uint8_t crashed, on_ground, power_limited;
} ViperHelo;

/* what a decision maker asks for; held between decisions.  Speeds are over the ground in the heading frame. */
typedef struct {
    float forward, right, climb;                /* m/s: -15..75, -15..15, -8..12 */
    float heading;                              /* rad, 0 north */
} ViperHeloCmd;

#define VIPER_HELO_DT 0.01f                     /* physics and inner-loop step, s */

void  viper_helo_params_default(ViperHeloParams* p);
/* level, trimmed collective and pedal, moving at `speed` m/s along `heading` */
void  viper_helo_reset(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, Vec3 pos, float heading, float speed);
/* advance `seconds` (in VIPER_HELO_DT steps) holding one command */
void  viper_helo_step(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, const ViperHeloCmd* cmd, float seconds);

/* tree canopy (or town roofline) height at (x, y), m: forest and built-up cells of a loaded surface map, else 0 */
float viper_helo_canopy(const ViperWorld* w, float x, float y);
/* skids above the ground, m (negative below it); canopy is not subtracted */
float viper_helo_agl(const ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w);
/* 1 if no tree canopy stands in the way from a to b (terrain is the radar model's business) */
int   viper_helo_canopy_clear(const ViperWorld* w, Vec3 a, Vec3 b);
/* 1 if neither terrain nor canopy blocks the sight line */
int   viper_helo_sight(const ViperWorld* w, Vec3 a, Vec3 b);
/* nap-of-the-earth helper: the climb rate that keeps the skids `clearance` m above ground and canopy along the next
 * `lookahead_s` seconds of the present track */
float viper_helo_noe_climb(const ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, float clearance, float lookahead_s);

typedef struct {
    float body_db, rotor_db;                    /* detection margins of the airframe and of a blade flash, dB (>= 0 seen) */
    float flash_share;                          /* chance a dwell of that length holds a blade flash, 0..1 */
    uint8_t body, rotor;                        /* detected: margin >= 0, canopy clear (rotor: and the dwell holds a flash) */
} ViperHeloLook;
/* one radar dwell on the helicopter from `radar`; range_1m2 is the radar's range against 1 m^2, rf the sensor-physics
 * settings (terrain diffraction, notch width and clutter depth; no jamming here) */
void  viper_helo_radar_look(const ViperWorld* w, const ViperRF* rf, Vec3 radar, float range_1m2, float lambda, const ViperHelo* h,
                            const ViperHeloParams* p, float dwell_s, ViperHeloLook* out);

/* VIPER_HELO_PATCH (11) cells per side, VIPER_HELO_CHANNELS (3), from viper_iface.h: ground height relative to below the
 * helicopter / 200 m; canopy / 30 m; share of the emitters that would see it there at its present height (an emitter
 * farther than VIPER_HELO_PATCH_REACH sees nothing; the canopy is sampled every 80 m for this channel). */
#define VIPER_HELO_PATCH_REACH 12000.0f
/* out[channel][row][column], row 0 farthest behind and row 10 farthest ahead, column 0 farthest left, cells `spacing` m
 * apart and aligned with the heading */
void  viper_helo_patch(const ViperWorld* w, const ViperHelo* h, const ViperHeloParams* p, const Vec3* emitters, int n_emitters,
                       float spacing, float* out);

#ifdef __cplusplus
}
#endif
#endif

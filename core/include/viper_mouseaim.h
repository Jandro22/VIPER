/* viper_mouseaim.h - War Thunder style "mouse aim" for a human-flown jet.
 *
 * The player steers a world-space aim direction (the mouse circle); an instructor turns it into FLCS commands (Nz and roll
 * rate) every physics tick, with two regimes:
 *   * manoeuvre (angle to aim > 12 deg): bank-to-turn, the lift vector is rolled into the turn plane and the pull follows
 *     the required turn rate up to the g available (the FLCS keeps its own AoA / g limits and Auto-GCAS);
 *   * precision (< 8 deg): no rolling toward the error; pitch and coordinated rudder put the nose on the aim while the wings
 *     ease toward the current bank or level - this removes the classic wing-rocking "wobble" on gun shots.
 * Keyboard overrides (pitch, roll, yaw) replace the matching channel while held; the aim is kept, so releasing a key hands
 * control back to the mouse.  Usage: set e->player_jet, call viper_mouseaim_reset(&e->player_aim, jet), set enabled = 1,
 * then update aim / overrides / throttle each frame; viper_env_substep calls viper_mouseaim_cmd itself. */
#ifndef VIPER_MOUSEAIM_H
#define VIPER_MOUSEAIM_H
#include "viper_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VMA_PRECISION_DEG   12.0f     /* below: precision regime (pitch + coordinated yaw, roll strongly damped) */
#define VMA_MANOEUVRE_DEG   18.0f     /* above: aggressive bank-to-turn */
#define VMA_AIM_TAU         0.025f    /* s, low-pass of the aim set-point */
#define VMA_TURN_GAIN       2.2f      /* 1/s: commanded path rate per rad of aim error */
#define VMA_ROLL_GAIN       6.0f      /* 1/s: roll rate per rad of bank error (manoeuvre) */
#define VMA_P_MAX           3.84f     /* rad/s, FLCS roll command limit */
#define VMA_NZ_SLEW         25.0f     /* g/s */
#define VMA_NZ_MIN          (-2.0f)

void viper_mouseaim_reset(ViperMouseAim* m, const JetState* j);       /* aim along the velocity, throttle at military */
/* rotate the aim by mouse deltas (radians) about the camera's right and up axes (NED unit vectors) */
void viper_mouseaim_orbit(ViperMouseAim* m, Vec3 cam_right, Vec3 cam_up, float yaw_rad, float pitch_rad);
/* one physics tick: aim + overrides -> FLCS command */
void viper_mouseaim_cmd(ViperMouseAim* m, const JetState* j, const ViperWorld* w, ViperCmd* out, float dt);

#ifdef __cplusplus
}
#endif
#endif

/* viper_fcc.h - Layer 1 fire control computer (design doc section 4): sensor/track model, per-entity and ownship cues,
 * reference directions for the FPEC, the fire-control state machine and the conditional hard masks. */
#ifndef VIPER_FCC_H
#define VIPER_FCC_H
#include "viper_types.h"
#include "viper_iface.h"

#define FCC_DWELL_S      0.4f      /* simulated seconds of dwell before a launch */
#define FCC_TMAX_AGE     10.0f     /* s a memory track survives */
#define FCC_ARM_TIMEOUT  20.0f     /* s a bomb stays armed */
#define FCC_RIPPLE_M     50.0f     /* ground spacing of a bomb ripple */
#define FCC_CROSS_TOL    20.0f     /* cross-track miss that still releases the first bomb */
#define FCC_SAM_RANGE    35000.0f  /* nominal SAM lethal radius */
#define FCC_HARM_RANGE   60000.0f
#define FCC_BOMB_RANGE   15000.0f
#define FCC_IR_RANGE     12000.0f
#define FCC_GUN_RANGE    1500.0f
#define FCC_AAM_ACTIVE_M 15000.0f
#define FCC_WASTE_PK     0.10f     /* a launch below this Pk counts as wasted */
#define FCC_KILLBOX      95.0f     /* corner speed, KEAS = 440 -> m/s EAS 226 */

#ifdef __cplusplus
extern "C" {
#endif

void viper_fcc_reset(ViperEnv* e, int i);
void viper_fcc_update(ViperEnv* e, int i, float dt);                       /* 10 Hz: tracks, cues, masks */
void viper_fcc_ref(const ViperEnv* e, int i, int ref, int slot, FpecRef* out);
void viper_fcc_masks(const ViperEnv* e, int i, int legacy, unsigned char* m);  /* VIPER_MASK_DIM bytes; legacy = slots of the 289 obs */
void viper_fcc_request(ViperEnv* e, int i, int code, int wpn);             /* brain tick; code = entity code (< 0 cancels) */
void viper_fcc_fire_step(ViperEnv* e, int i, float dt);                    /* 10 Hz state machine */
void viper_fcc_substep(ViperEnv* e, int i, float dt);                      /* scheduled bomb release at physics rate */
int  viper_fcc_wpn_ok(const ViperEnv* e, int i, int code, int wpn);        /* current legality of (entity, weapon) */
int  viper_fcc_slot_of(const ViperEnv* e, int i, int code);                /* -1 if not in the track table */
int  viper_fcc_ccip(const ViperEnv* e, const JetState* j, float* x, float* y);   /* bomb impact point (own-position ground height) */
int  viper_fcc_ccrp(const ViperEnv* e, const JetState* j, float tgt_z, float* x, float* y);   /* ... at a target elevation (NED z) */

#ifdef __cplusplus
}
#endif
#endif

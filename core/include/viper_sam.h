/* viper_sam.h - ground-defence sites as agents: external actions, their observation and masks, the scripted operator
 * expressed in the same actions, and a hook for a brain exported with the ground-defence schema.  The interface constants
 * are in viper_iface.h.  Everything is off unless ViperEnv.sam_external is set; the original scripted sites
 * (viper_weapons.c) are untouched.
 *
 * An action is held until the next one (one decision per second is intended).  Each 10 Hz tick of an external site:
 *   shutdown length > 0   the radar goes off for that long, whatever the mode says (the request is used up)
 *   radar off             silent: no track, no guidance, nothing emitted
 *   radar search          emits; a designated target the site can detect builds acquisition time, nothing is tracked
 *   radar track           the fire-control radar works the target: 2 s to track, 2 s more to be ready to fire.  A new target
 *                         starts over.  A target only the search radar holds cannot be tracked yet
 *   launch                one interceptor at the target as soon as the site is ready within the decision (used up)
 * The same missile, motor, guidance, coast, handoff and sensor physics apply as for scripted sites. */
#ifndef VIPER_SAM_H
#define VIPER_SAM_H

#include "viper_types.h"
#include "viper_iface.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VIPER_SAM_LAUNCH_COST 0.05f   /* reward per interceptor fired */
#define VIPER_SAM_KILL_BONUS  0.5f    /* on top of the health removed */
#define VIPER_SAM_LOSS        1.0f    /* reward lost when the site is destroyed */
/* reward lost when the whole defended asset (the armoured vehicles of a ground-attack episode's convoy) is destroyed, in
 * proportion per vehicle; shared equally by the episode's sites, dead ones included (a team result: a site's share does not
 * end with the site) */
#define VIPER_SAM_ASSET_LOSS  3.0f

/* put every site's held action back to the start state (search, no target) */
void viper_sam_reset_actions(ViperEnv* e);
/* one 10 Hz tick of an externally controlled site (called by viper_defenses_step) */
void viper_sam_external_site(ViperEnv* e, int s, float dt);
/* what site s knows: 0 nothing of jet k, 1 search radar only, 2 fire-control radar */
int  viper_sam_detects(const ViperEnv* e, int s, int k);
/* does the site's passive electro-optical tracker (ViperEnv.sam_eo_m) hold jet k?  Needs range, a clear sight line and,
 * with the cloud physics on, no cloud in the way; it works with the radar off and gives nothing away */
int  viper_sam_optical(const ViperEnv* e, int s, int k);
/* observation [VIPER_SAM_OBS_DIM] and action mask [VIPER_SAM_MASK_DIM] of site s (zeros and only-holding masks if dead) */
void viper_sam_write_obs(const ViperEnv* e, int s, float* obs, unsigned char* mask);
/* the scripted operator's decision for site s in the same actions [VIPER_SAM_BRANCHES]; reads the state, changes nothing */
void viper_sam_script_action(const ViperEnv* e, int s, int32_t* act);
/* set one site's held action */
void viper_sam_set_action(ViperEnv* e, int s, const int32_t* act);

#if !defined(__CUDACC__)
struct ViperNN;
/* decide for every living site with a ground-defence brain (viper_nn_is_sam); h [VIPER_SAM_AGENTS x hidden] is the
 * caller's memory, zeroed at episode start.  Returns 0 without deciding if the brain is a pilot's. */
int  viper_sam_think(ViperEnv* e, const struct ViperNN* nn, float* h);
#endif

#ifdef __cplusplus
}
#endif
#endif

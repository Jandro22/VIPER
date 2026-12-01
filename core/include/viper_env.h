/* viper_env.h - public C ABI of the VIPER environment (v2 interface; the contract itself is viper_iface.h). */
#ifndef VIPER_ENV_H
#define VIPER_ENV_H

#include "viper_types.h"
#include "viper_iface.h"
#include "viper_dynamics.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VIPER_METRICS 27
enum { VM_SUCCESS = 0, VM_SURVIVED, VM_CRASH_REASON, VM_GCAS, VM_SHOTS, VM_WASTE, VM_DUP_HARM, VM_FALLBACK, VM_AAM_KILLS,
       VM_MSL_IN, VM_MSL_DEFEATED, VM_SAM_TIME, VM_CCIP_ERR, VM_MIN_AGL, VM_FIRST_SHOT, VM_FUEL_END,
       VM_SCEN, VM_SAM_KILLS, VM_SAM_TOTAL, VM_ARMOR_KILLS, VM_ARMOR_TOTAL, VM_RED_SHOT, VM_BLUE_LOST, VM_HARM_SHOTS,
       VM_DEPART, VM_NZ_HOLD, VM_NZ_PEAK };
/* departure (any jet, airborne, judged every physics tick) and structural load limit used by VM_DEPART / VM_NZ_HOLD */
#define VIPER_DEP_ALPHA_HI  (30.0f * 0.017453293f)
#define VIPER_DEP_ALPHA_LO  (-16.0f * 0.017453293f)
#define VIPER_DEP_BETA      (25.0f * 0.017453293f)
#define VIPER_DEP_P         5.5f       /* rad/s */
#define VIPER_NZ_LIMIT      9.0f       /* g */
#define VIPER_NZ_SUSTAIN_S  0.5f       /* s: longer than this above the limit is an overload */

/* Initialise (once) and reset. n_agents = RL-controlled blue jets (1..4); scenario = SCEN_*; curriculum 0..10.
 * Host buffers (set before init): observations [n_agents, VIPER_OBS_DIM], actions [n_agents, VIPER_ACT_BRANCHES], rewards,
 * terminals, truncations; optional masks [n_agents, VIPER_MASK_DIM], final_observations, final_masks, final_privileged. */
void viper_env_init(ViperEnv* e, uint32_t seed, int n_agents, int scenario, int curriculum);
void viper_env_reset(ViperEnv* e);
void viper_env_step(ViperEnv* e);                 /* one brain decision = e->substeps physics ticks (default 20 = 5 Hz) */
void viper_env_write_obs(ViperEnv* e);            /* refresh observation + mask buffers (after reset / config change) */
void viper_env_write_obs_agent(ViperEnv* e, int jet, int legacy, float* out, unsigned char* mask);   /* any jet */
void viper_env_privileged(const ViperEnv* e, int agent, float* out);   /* VIPER_PRIV_DIM, critic only (truth) */
void viper_env_auxiliary(const ViperEnv* e, int agent, float* out);    /* VIPER_AUX_DIM belief targets */
void viper_env_privx(const ViperEnv* e, int agent, float* out);        /* VIPER_PRIVX_DIM, critic only (truth) */
void viper_env_metrics(const ViperEnv* e, float* out);                 /* VIPER_METRICS of the last finished episode */
void viper_env_apply_action(ViperEnv* e, int jet, const int32_t* act, int legacy);  /* decode + mask + FCC / FPEC command */
void viper_env_tick(ViperEnv* e);                 /* one 10 Hz FCC tick (10 physics ticks) of every jet = begin + 10 substeps + end */
void viper_env_tick_begin(ViperEnv* e);           /* fire control + FPEC guidance */
void viper_env_substep(ViperEnv* e, int k);       /* physics tick k */
void viper_env_tick_end(ViperEnv* e);             /* traffic, defences, sensors, FCC tracks and cues */

/* scripted tactician: acts ONLY through the discrete interface and reads ONLY the v2 observation and the masks.
 * profile: 0 default, 1 high-altitude sniper, 2 terrain hugger, 3 knife fighter. */
void viper_tactician(const float* obs, const unsigned char* mask, int profile, int32_t* act);
void viper_autopilot_action(ViperEnv* e, int jet, int32_t* act);       /* tactician on the jet's current observation */

/* arcade / ace-combat preset */
void viper_env_set_preset(ViperEnv* e, const ViperPhysicsPreset* p);

#ifdef __cplusplus
}
#endif
#endif

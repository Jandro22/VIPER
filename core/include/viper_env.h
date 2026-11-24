/* viper_env.h - public C ABI for the VIPER RL environment (PufferLib / Godot consume this). */
#ifndef VIPER_ENV_H
#define VIPER_ENV_H

#include "viper_types.h"
#include "viper_dynamics.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VIPER_OWN_DIM     49
#define VIPER_INTENT_DIM  16
#define VIPER_SLOTS       16
#define VIPER_SLOT_DIM    14
#define VIPER_OBS_DIM     (VIPER_OWN_DIM + VIPER_INTENT_DIM + VIPER_SLOTS * VIPER_SLOT_DIM)   /* 289 */
#define VIPER_PRIV_DIM    16
#define VIPER_ACT_BRANCHES 7

/* bins per MultiDiscrete branch: pitch, roll/NWS, throttle, rudder/brake, gear, weapon, CM/radar */
extern const int VIPER_BRANCH_BINS[VIPER_ACT_BRANCHES];

/* Initialise (once) and reset. n_agents = RL-controlled blue jets (1..4); scenario = SCEN_*;
 * curriculum 0..10. Buffers (observations/actions/rewards/terminals/truncations) must be set by the host
 * before the first step: observations, actions, rewards, terminals, truncations, and optional terminal-state
 * observation/privileged buffers for correct time-limit bootstrap before auto-reset. */
void viper_env_init(ViperEnv* e, uint32_t seed, int n_agents, int scenario, int curriculum);
void viper_env_reset(ViperEnv* e);
void viper_env_step(ViperEnv* e);                 /* one 10 Hz decision = 10 physics sub-steps */
void viper_env_write_obs_agent(ViperEnv* e, int jet, float* out);   /* obs for ANY jet (red policy / live AI) */
void viper_env_write_obs(ViperEnv* e);            /* refresh observation buffer (after reset) */
void viper_env_privileged(const ViperEnv* e, int agent, float* out);   /* CTDE critic-only state */
void viper_env_auxiliary(const ViperEnv* e, int agent, float* out);    /* training-only belief targets */

/* action <-> physical command (shared by env, autopilot/BC, and the Godot runtime) */
void viper_action_to_cmd(const JetState* j, const int32_t* act, ViperCmd* c, int* weapon, int* cm);
void viper_cmd_to_action(const JetState* j, const ViperCmd* c, int weapon, int cm, int32_t* act);

/* scripted pilot: produces a physical command (and weapon/CM choice) for any jet */
void viper_autopilot_cmd(ViperEnv* e, int jet, ViperCmd* c, int* weapon, int* cm);
void viper_autopilot_action(ViperEnv* e, int jet, int32_t* act);

/* arcade / ace-combat preset */
void viper_env_set_preset(ViperEnv* e, const ViperPhysicsPreset* p);

#ifdef __cplusplus
}
#endif
#endif

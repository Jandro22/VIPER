/* viper_sim.h - internal interfaces for traffic / sensors / weapons / scenarios (M2). */
#ifndef VIPER_SIM_H
#define VIPER_SIM_H
#include "viper_types.h"
#include "viper_env.h"

#ifdef __cplusplus
extern "C" {
#endif

/* rng */
static inline uint32_t viper_rnd(ViperEnv* e) {
    uint32_t x = e->rng_state; x ^= x << 13; x ^= x >> 17; x ^= x << 5; e->rng_state = x ? x : 0x9E3779B9u; return e->rng_state;
}
static inline float viper_rndf(ViperEnv* e, float lo, float hi) {
    return lo + (hi - lo) * ((viper_rnd(e) >> 8) * (1.0f / 16777216.0f));
}

/* entity view (jets, SAMs, ground, traffic, missiles) */
enum { EK_NONE = 0, EK_ALLY_JET = 1, EK_ENEMY_JET = 2, EK_TRAFFIC = 3, EK_MISSILE = 4, EK_SAM = 5,
       EK_HOSTILE_GND = 6, EK_FRIENDLY_GND = 7 };
int  viper_entity(const ViperEnv* e, int code, int viewer_team, Vec3* pos, Vec3* vel, float* rcs, int* kind);

/* terrain */
/* (declared in viper_dynamics.h) */

/* traffic */
void viper_airfield_init(Airfield* a, int left_pattern);
void viper_traffic_spawn(ViperEnv* e, int n);
void viper_traffic_step(ViperEnv* e, float dt);
void viper_atc_update(ViperEnv* e, int agent);
/* returns 0 ok, 1 separation violation, 2 collision */
int  viper_separation_check(const ViperEnv* e, int jet);
void viper_runway_frame(const Airfield* a, Vec3 p, float* along, float* cross, float* h);

/* sensors */
void viper_sensors_update(ViperEnv* e);
int  viper_radar_sees(const ViperEnv* e, int jet, Vec3 tpos, Vec3 tvel, float rcs);

/* weapons */
enum { WPN_NONE = 0, WPN_GUN, WPN_AMRAAM, WPN_AIM9X, WPN_HARM_BOMB };
void viper_weapon_fire(ViperEnv* e, int jet, int weapon);
#define VIPER_HARM_MEMORY     3.0f      /* s a silenced emitter stays targetable */
#define VIPER_HARM_OFFAXIS    0.785f    /* 45 deg launch cone */
#define VIPER_HARM_LOFT_SLOPE 0.35f     /* loft height per metre of remaining ground range beyond the terminal distance */
#define VIPER_HARM_LOFT_MAX   6000.0f
#define VIPER_HARM_TERMINAL   1500.0f
int viper_harm_eligible(const ViperEnv* e, int jet, int s);
int viper_harm_in_flight(const ViperEnv* e, int team, int s);
void viper_sead_phase_update(ViperEnv* e, int i);   /* attack / egress latch of a SEAD agent */
void viper_sead_evade_update(ViperEnv* e, int i);   /* missile-break direction latch of a SEAD agent */
#define VIPER_LAUNCH_DWELL 0.4f   /* s of continuous weapon selection before a missile leaves the rail (training env; live/human path fires on request) */
void viper_weapons_step(ViperEnv* e, float dt);      /* missiles, bombs */
void viper_defenses_step(ViperEnv* e, float dt);      /* SAM state machines, AAA (10 Hz) */
void viper_jet_damage(ViperEnv* e, int jet, float dmg, int shooter);

/* scenarios */
void viper_scenario_generate(ViperEnv* e);

#ifdef __cplusplus
}
#endif
#endif

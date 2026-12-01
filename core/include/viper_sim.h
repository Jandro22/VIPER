/* viper_sim.h - internal interfaces for traffic / sensors / weapons / scenarios (M2). */
#ifndef VIPER_SIM_H
#define VIPER_SIM_H
#include <math.h>
#include "viper_types.h"
#include "viper_env.h"
#include "viper_iface.h"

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

/* kill-chain telemetry: append one event to this episode's log (silently full at VIPER_KC_MAX) */
static inline int viper_kc_pos(const ViperEnv* e, int code, Vec3* p) {             /* entity code -> position */
    if (code >= 0 && code < VIPER_MAX_JETS) { *p = e->jets[code].rb.pos; return 1; }
    if (code >= ENT_SAM0 && code < ENT_SAM0 + VIPER_MAX_SAMS) { *p = e->sams[code - ENT_SAM0].pos; return 1; }
    if (code >= ENT_GROUND0 && code < ENT_GROUND0 + VIPER_MAX_GROUND) { *p = e->ground[code - ENT_GROUND0].pos; return 1; }
    return 0;
}
static inline void viper_kc_log(ViperEnv* e, int kind, int actor, int subject, int weapon) {
    if (e->kc_n >= VIPER_KC_MAX) return;
    ViperKcEvent* k = &e->kc[e->kc_n++];
    k->t = e->time_s; k->kind = (uint8_t)kind;
    k->actor = (uint8_t)(actor < 0 ? 255 : actor); k->subject = (uint8_t)(subject < 0 ? 255 : subject); k->weapon = (uint8_t)(weapon < 0 ? 255 : weapon);
    k->side = (uint8_t)(actor >= 0 && actor < VIPER_MAX_JETS ? (e->jets[actor].team ? 1 : 0) : actor >= VIPER_KC_SAM_ACTOR && actor < 255 ? 2 : 255);
    /* range from the actor to the subject; a release with no target entity (bombs) measures to the actor's briefed point */
    Vec3 a, b; int have = 0;
    if (actor >= 0 && actor < VIPER_MAX_JETS) { a = e->jets[actor].rb.pos; have = 1; }
    else if (actor >= VIPER_KC_SAM_ACTOR && actor < VIPER_KC_SAM_ACTOR + VIPER_MAX_SAMS) { a = e->sams[actor - VIPER_KC_SAM_ACTOR].pos; have = 1; }
    if (have) {
        if (viper_kc_pos(e, subject, &b)) have = 1;
        else if (subject < 0 && actor < VIPER_MAX_JETS) { b = e->agent[actor].intent.wp; b.z = a.z; have = 1; }   /* horizontal */
        else have = 0;
    }
    k->range = have ? sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z)) : -1.0f;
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

/* weapons: `weapon` is a VWPN_* code (viper_iface.h); guided rounds go at jets[jet].target only.  Returns 1 if something was released. */
int  viper_weapon_fire(ViperEnv* e, int jet, int weapon);
#define VIPER_HARM_MEMORY     3.0f      /* s a silenced emitter stays targetable */
#define VIPER_HARM_OFFAXIS    0.785f    /* 45 deg launch cone */
#define VIPER_HARM_LOFT_SLOPE 0.35f     /* loft height per metre of remaining ground range beyond the terminal distance */
#define VIPER_HARM_LOFT_MAX   6000.0f
#define VIPER_HARM_TERMINAL   1500.0f
int viper_harm_eligible(const ViperEnv* e, int jet, int s);
int viper_harm_in_flight(const ViperEnv* e, int team, int s);
void viper_weapons_step(ViperEnv* e, float dt);      /* missiles, bombs */
void viper_defenses_step(ViperEnv* e, float dt);      /* SAM state machines, AAA (10 Hz) */
void viper_jet_damage(ViperEnv* e, int jet, float dmg, int shooter);
/* ground-to-air missile: the sites' longest launch range (also what the fire control tells the pilots), times a site's
 * own range multiplier; and the motor / seeker figures of a missile just launched */
static inline float viper_sam_launch_range(const ViperEnv* e) { return (e->sam_doctrine & VIPER_SAM_REACH) ? 40000.0f : 35000.0f; }
void viper_sam_launch_setup(const ViperEnv* e, MissileState* m);
/* shared by the scripted and the external sites: one launch at jet tgt (0 if no missile slot is free); the scripted
 * discipline's kinematic envelope; terrain-diffraction detection without the radar equation */
int  viper_sam_fire(ViperEnv* e, int s, int tgt);
int  viper_sam_in_envelope(const ViperEnv* e, const SamState* sm, const JetState* j, float r);
int  viper_sam_sees_over_terrain(const ViperEnv* e, const SamState* sm, Vec3 target_pos);

/* scenarios */
void viper_scenario_generate(ViperEnv* e);

#ifdef __cplusplus
}
#endif
#endif

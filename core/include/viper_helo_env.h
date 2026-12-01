/* viper_helo_env.h - the anti-armour helicopter mission: one helicopter (viper_helo.h) flies in from 9 to 12 km against a
 * convoy of four armoured vehicles defended by short-range air-defence teams, over the Isle of Man or flat ground.
 *
 *   air defence  passive optical / infrared teams: they see along a clear line of sight (terrain and canopy), hear a
 *                helicopter before it unmasks (a cue that shortens their acquisition), and fire a heat-seeking missile that
 *                loses a target it cannot see
 *   cueing radar from level 2: its pulse-Doppler return from the airframe or the rotor's blade flash cues every team
 *   missiles     generic anti-armour missiles with semi-active laser homing, 0.5 to 8 km: the helicopter must keep sight of
 *                the target while the missile closes the last 2 km (it may launch without sight, onto a lofted path)
 *
 * One decision every 0.2 s: a target pointer, forward and sideways speed, a height mode (nap of the earth or a climb rate),
 * a turn relative to the pointed target (or the present heading) and fire / hold.  The interface constants are in
 * viper_iface.h.  Standalone: ViperEnv is not involved.  Compiled for the CPU and, through gen_device_src.py, for CUDA.
 * Every figure is this simulator's own assumption (docs/PHYSICS_SOURCES.md). */
#ifndef VIPER_HELO_ENV_H
#define VIPER_HELO_ENV_H

#include "viper_helo.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HELO_ARMOUR    4
#define HELO_SHORADS   3
#define HELO_MISSILES  6
#define HELO_ATGMS     4          /* missiles carried */
#define HELO_DECISION_S 0.2f
#define HELO_TIME_S    300.0f

/* reward */
#define HELO_R_ARMOUR  1.0f       /* per vehicle destroyed */
#define HELO_R_TEAM    0.3f       /* per air-defence team or radar destroyed */
#define HELO_R_ALL     2.0f       /* the whole convoy destroyed */
#define HELO_R_LOST    3.0f       /* subtracted: shot down or crashed */
#define HELO_R_MISSILE 0.05f      /* subtracted per missile fired */
#define HELO_R_TIME    0.002f     /* subtracted per decision */
#define HELO_R_APPROACH 0.3f      /* per 3 km closed on the convoy from farther than 6 km (and lost again on leaving) */

/* weapons and defences */
#define HELO_ATGM_MIN_M     500.0f
#define HELO_ATGM_MAX_M     8000.0f
#define HELO_ATGM_DIRECT_M  7100.0f   /* with sight at launch inside this range: a flat path; otherwise lofted */
#define HELO_ATGM_TERMINAL_M 2000.0f  /* the laser is needed from here in */
#define HELO_ATGM_BLIND_S   1.5f      /* total time without the laser the terminal phase survives */
#define HELO_ATGM_PK        0.85f
#define HELO_SAM_MIN_M      400.0f
#define HELO_SAM_MAX_M      5000.0f
#define HELO_OPTIC_M        5000.0f   /* a team's optical detection range; 6,000 when cued */
#define HELO_OPTIC_CUED_M   6000.0f
#define HELO_HEAR_M         2500.0f   /* acoustic cue radius at full power */
#define HELO_TRACK_S        4.5f      /* sight needed before a launch; 2 s when cued */
#define HELO_TRACK_CUED_S   2.0f
#define HELO_SAM_BLIND_S    1.0f      /* the heat seeker gives up after this long without sight */
#define HELO_SAM_PK         0.75f
#define HELO_RADAR_R0_M     14000.0f  /* the cueing radar's range against 1 m^2 */

typedef struct { Vec3 pos; uint8_t alive; } HeloUnit;
typedef struct { Vec3 pos; uint8_t alive, known, missiles, tracking; float track_s, cool, cue_s; } HeloTeam;
typedef struct { Vec3 pos, vel; uint8_t active, kind, lofted, lost; int8_t target; float age, blind_s; } HeloShot;
enum { HELO_ATGM = 0, HELO_IR = 1 };
enum { HELO_END_NONE = 0, HELO_END_SHOT, HELO_END_CRASH, HELO_END_SUCCESS, HELO_END_WINCHESTER, HELO_END_TIME };

/* the outcome of an episode */
typedef struct {
    float time_s, ret, min_range;          /* length, summed reward, closest approach to the convoy */
    float exposed_s;                       /* time any air-defence team held sight of the helicopter */
    uint8_t end, armour, teams, fired, hits, seekers, success;
} HeloResult;

typedef struct {
    ViperWorld world;
    ViperRF rf;
    ViperHeloParams params;
    ViperHelo heli;
    HeloUnit armour[HELO_ARMOUR];
    HeloTeam team[HELO_SHORADS];
    HeloTeam radar;                        /* alive 0 without one; known: its position has been seen */
    HeloShot shot[HELO_MISSILES];
    Vec3 objective;                        /* the briefed convoy position */
    uint32_t rng, episodes;
    uint8_t level, island;
    float time_s, cmd_heading, radar_warn, fire_cool;
    uint8_t atgm_left;
    int32_t last_act[VIPER_HELO_BRANCHES];
    float patch[VIPER_HELO_PATCH_DIM];
    HeloResult now, last;                  /* this episode so far / the last finished one */
    float script_s; int8_t script_side;    /* memory of the scripted baseline */
    float*         observations;           /* [VIPER_HELO_OBS_DIM] */
    unsigned char* masks;                  /* [VIPER_HELO_MASK_DIM] */
    int32_t*       actions;                /* [VIPER_HELO_BRANCHES] */
    float*         rewards;
    unsigned char* terminals;
    unsigned char* truncations;
} ViperHeloEnv;

/* level 0 no air defence, 1 one team, 2 one or two teams and the radar, 3 one to three teams and the radar.  island: on
 * the loaded Isle of Man terrain (viper_vmap_load first), else flat ground.  Set the six buffer pointers before the call. */
void viper_helo_env_init(ViperHeloEnv* e, uint32_t seed, int level, int island);
void viper_helo_env_reset(ViperHeloEnv* e);                /* a new episode from the env's random state; writes obs */
void viper_helo_env_step(ViperHeloEnv* e);                 /* one decision; a finished episode restarts itself */
void viper_helo_env_write_obs(ViperHeloEnv* e);
/* what only a critic sees: the true state of each air-defence team, the radar and the convoy [VIPER_HELO_PRIV_DIM] */
#define VIPER_HELO_PRIV_DIM 40
void viper_helo_env_privileged(const ViperHeloEnv* e, float* out);
/* scripted baselines, from the observation, the mask and the env's small script memory:
 * 0 do nothing (hover where it is), 1 fly in high and fire when it can, 2 nap-of-the-earth approach and pop-up attack */
enum { HELO_SCRIPT_IDLE = 0, HELO_SCRIPT_HIGH = 1, HELO_SCRIPT_POPUP = 2 };
void viper_helo_env_script(ViperHeloEnv* e, int kind, int32_t* act);

#if !defined(__CUDACC__)
struct ViperNN;
/* decide with a helicopter brain (viper_nn_is_helo) from the env's observation; h [hidden] is the caller's memory */
int  viper_helo_think(ViperHeloEnv* e, const struct ViperNN* nn, float* h);
#endif

#ifdef __cplusplus
}
#endif
#endif

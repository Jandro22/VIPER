/* viper_types.h - cache-aligned POD structs, constants, enums for libviper.
 * Pure C99, zero external dependencies. Frame: NED inertial, body X nose / Y right / Z belly. */
#ifndef VIPER_TYPES_H
#define VIPER_TYPES_H

#include <stdint.h>
#include <stddef.h>

#if defined(_MSC_VER)
#define VIPER_ALIGN_PRE  __declspec(align(64))
#define VIPER_ALIGN_POST
#else
#define VIPER_ALIGN_PRE
#define VIPER_ALIGN_POST __attribute__((aligned(64)))
#endif

/* ---- capacities (fixed arenas, zero malloc in step/reset) ---- */
#define VIPER_MAX_JETS     8
#define VIPER_MAX_MISSILES 24
#define VIPER_MAX_SAMS     6
#define VIPER_MAX_GROUND   16
#define VIPER_MAX_TRAFFIC  8
#define VIPER_TERRAIN_N    65
#define VIPER_TERRAIN_POOL 64      /* shared read-only terrain pool: slot 0 flat, 1..63 mountain/valley maps */

/* ---- timing ---- */
#define VIPER_PHYS_DT      0.01f   /* 100 Hz physics + FLCS + FPEC lift-vector tracker */
#define VIPER_SUBSTEPS     10      /* physics ticks per 10 Hz FCC / FPEC-guidance tick */
#define VIPER_AI_DT        0.1f    /* FCC / FPEC-guidance period (the brain runs every e->substeps physics ticks) */

/* ---- F-16 constants (Stevens & Lewis / NASA TP-1538 class) ---- */
#define VIPER_G0           9.80665f
#define F16_S              27.87f      /* wing area m^2 */
#define F16_B              9.144f      /* span m */
#define F16_CBAR           3.45f       /* MAC m */
#define F16_AR             (F16_B * F16_B / F16_S)
#define F16_IXX            12875.0f
#define F16_IYY            75674.0f
#define F16_IZZ            85552.0f
#define F16_IXZ            1331.0f
#define F16_M_NOMINAL      9295.0f     /* nominal combat mass; inertias scale with mass/this */
#define F16_M_EMPTY        6000.0f     /* airframe + pilot + oil */
#define F16_FUEL_INIT      2300.0f
#define F16_STORES_INIT    995.0f
#define F16_T_MIL_SL       76000.0f    /* N, dry */
#define F16_T_AB_SL        129000.0f   /* N, wet */
#define F16_ALPHA_LIM      (25.0f * 0.017453293f)
#define F16_NZ_MIN         (-3.0f)
#define F16_NZ_MAX         9.0f
#define F16_DE_MAX         (25.0f * 0.017453293f)
#define F16_DA_MAX         (21.5f * 0.017453293f)
#define F16_DR_MAX         (30.0f * 0.017453293f)

/* ---- landing gear (body frame, m) ---- */
#define GEAR_NOSE   0
#define GEAR_LMAIN  1
#define GEAR_RMAIN  2
#define GEAR_N      3
#define GEAR_DEPLOYED_THRESH 0.95f
#define GEAR_SINK_LIMIT     4.5f       /* m/s, structural collapse above this */
#define GEAR_LATERAL_LIMIT  150000.0f  /* N per wheel */
#define GEAR_DEPLOY_MAX_SPEED 154.3f   /* 300 kt */
#define NWS_MAX_ANGLE       (32.0f * 0.017453293f)

/* ---- math primitives ---- */
typedef struct { float x, y, z; } Vec3;
typedef struct { float w, x, y, z; } Quat;

/* Rigid-body state integrated by RK4 (13 contiguous floats). */
typedef struct {
    Vec3 pos;     /* NED m (z down; altitude = -z + ground datum) */
    Vec3 vel;     /* NED m/s */
    Quat q;       /* body -> NED */
    Vec3 omega;   /* body rates p,q,r rad/s */
} ViperRB;

/* ---- physics preset (arcade / ace-combat tuning, same brain) ---- */
typedef struct {
    float max_g;        /* default 9 */
    float thrust_mult;  /* default 1 */
    float drag_mult;    /* default 1 */
    float ammo_mult;    /* default 1 */
    float density_mult; /* episode atmosphere perturbation */
} ViperPhysicsPreset;

/* ---- world environment shared across jets (read-only during step) ---- */
typedef struct {
    float ground_elev;      /* flat-ground MSL elevation (m) when no heightmap */
    const float* heightmap; /* optional hm_n x hm_n grid, row = x (north), col = y (east) */
    int   hm_n;
    float hm_cell, hm_x0, hm_y0;
    float hm_scale;         /* elevation scale applied to the heightmap (0 = treated as 1) */
    int   terrain_id;       /* >0: shared pool slot (viper_terrain_slot), VIPER_TERRAIN_REAL: the loaded real-world terrain,
                               0: use `heightmap` / flat */
    Vec3  wind_ned;         /* m/s */
    Vec3  wind_shear_ned;   /* additional wind at 3 km AGL */
    ViperPhysicsPreset preset;
    uint8_t los_mode;       /* terrain line of sight: 0 the original 32-sample check; 1 sampled at the grid's resolution (with
                               a max-elevation pyramid on real terrain) and over a curved Earth (4/3 radius for radar,
                               7/6 for the eye) */
} ViperWorld;
#define VIPER_TERRAIN_REAL (-1)

/* the real-world terrain (viper_vmap.c loads it on the host; the CUDA build mirrors it into device memory) */
typedef struct {
    const float* h;         /* n x n heights, m, row = x (north) */
    const float* hmax;      /* mn x mn maxima over blocks of mb x mb cells (the corners included) */
    int   n, mb, mn;
    float cell, x0, y0, top;
    const uint8_t* surface; /* n x n surface classes (viper_vmap.h, low nibble), NULL if the file has none */
} ViperRealTerrain;

/* ---- FLCS pilot command (physical units) ---- */
typedef struct {
    float pitch;      /* gear-up: Nz (G); gear-down airborne: pitch target (rad); WoW: pitch rate (rad/s) */
    float roll;       /* gear-down airborne: bank target (rad); otherwise roll rate (rad/s) */
    float nws;        /* nose-wheel steering -1..1 (ground) */
    float rudder;     /* pedal -1..1 */
    float throttle;   /* 0 idle .. 1 military */
    float ab;         /* 0..1 afterburner level (needs throttle ~ 1) */
    float brake_l;    /* 0..1 */
    float brake_r;    /* 0..1 */
    float speedbrake; /* 0..1 */
    uint8_t gear;     /* 1 = deploy, 0 = retract */
} ViperCmd;

enum { CRASH_NONE = 0, CRASH_HULL = 1, CRASH_SINK = 2, CRASH_LATERAL = 3, CRASH_NAN = 4, CRASH_SHOT = 5, CRASH_TRAFFIC = 6, CRASH_FRIENDLY = 7 };

/* ---- jet state ---- */
typedef VIPER_ALIGN_PRE struct {
    ViperRB rb;
    /* mass properties */
    float fuel_kg, stores_kg, mass;
    float cg_offset_m, stores_drag_mult, store_asym;
    float thrust_health, weapon_range_mult, weapon_pk_mult;
    uint8_t n_stores;
    /* effectors (actual) */
    float power, ab, gear_pos, speedbrake, nws_angle, brake_l, brake_r;
    float de, da, dr;             /* rad actual surface deflections (de +TED, da +right roll, dr +nose right) */
    /* effectors (FLCS targets) */
    float de_cmd, da_cmd, dr_cmd;
    float throttle_cmd, ab_cmd, speedbrake_cmd;
    uint8_t gear_cmd;
    /* FLCS memory */
    float flcs_integ, r_wash;
    uint8_t flcs_ground_mode, flcs_cache_age;
    float flcs_de_trim, flcs_nz_hi, flcs_nz_lo;   /* slowly varying FLCS schedule, refreshed every few ticks */
    float flcs_nzc;                               /* rate-limited normal-acceleration command (G) */
    float flcs_pc;                                /* rate-limited roll-rate command (rad/s) */
    /* derived (refreshed each physics tick) */
    float alpha, beta, V, mach, qbar, nz, rho, cl;
    float roll, pitch, yaw;       /* Euler rad */
    float agl, gs;                /* m, groundspeed m/s */
    float thrust;
    uint8_t wow, crashed, crash_reason, alive, team, radar_on;
    int8_t target;                /* radar-locked entity code (see ENT_*) */
    float health;
    int16_t gun_rounds, n_amraam, n_aim9, n_harm, n_bomb;
    float cm_timer;               /* s remaining of chaff/flare decoy effect */
    uint8_t cm_charges;
    float wpn_cd;                 /* s until this jet may launch another missile (ripple interval) */
} VIPER_ALIGN_POST JetState;

/* ---- entities ---- */
enum { MSL_NONE = 0, MSL_AMRAAM, MSL_AIM9X, MSL_HARM, MSL_SAM, MSL_BOMB };
typedef struct {
    Vec3 pos, vel, mem, tv_prev; /* mem = last known target position (HARM memory mode) */
    float burn_t, age, fov;
    float performance_mult, pk_mult, life_mult;
    int8_t owner, target;        /* ENT_* codes */
    uint8_t type, active, team, rolled;
    Vec3 mem_vel; float coast_t;  /* SAM coast-and-reacquire: last tracked target velocity, s coasted since the track dropped */
} MissileState;

/* entity codes: jets 0..7, SAMs 8..13, ground 14..29, traffic 30..37, missiles 40..63, -1 none */
#define ENT_JET0     0
#define ENT_SAM0     8
#define ENT_GROUND0  14
#define ENT_TRAFFIC0 30
#define ENT_MISSILE0 40
#define ENT_NONE     (-1)
#define ENT_WAYPOINT 64          /* pseudo entity: the mission steerpoint */
#define ENT_RUNWAY   65          /* pseudo entity: the home runway */
#define VIPER_N_CODES 66

enum { SAM_RADAR_OFF = 0, SAM_SEARCH, SAM_TRACK, SAM_LAUNCH };
typedef struct {
    Vec3 pos; float timer, dwell, cool, blink_left, blink_on, blink_off;
    float range_mult, pk_mult; int8_t target; uint8_t state, alive, missiles;
    float emit_age;               /* s since the radar last radiated (0 while emitting): HARM launch memory */
} SamState;

enum { GU_HOSTILE_ARMOR = 0, GU_HOSTILE_AAA, GU_FRIENDLY_TROOPS };
#define VIPER_CAS_ARMOR 4        /* armoured vehicles in a ground-attack convoy: destroying them all is the mission */
typedef struct { Vec3 pos; uint8_t type, alive; } GroundUnit;

enum { ATC_HOLD_SHORT = 0, ATC_CLEARED_TAKEOFF, ATC_CLIMB_DEPARTURE, ATC_PATTERN_ENTRY,
       ATC_CLEARED_LAND, ATC_GO_AROUND, ATC_FREE_AIRSPACE };
typedef struct { ViperRB rb; uint8_t active; int8_t wp; } TrafficPlane;

typedef struct {
    Vec3 threshold; float heading, length, width;  /* length 2700 m, width 45 m */
    uint8_t left_pattern;
    Vec3 pattern[5];   /* upwind, crosswind, downwind, base, final */
} Airfield;

enum { MODE_TAKEOFF_TRANSIT = 0, MODE_LAND, MODE_ESCORT, MODE_ENGAGE_AIR, MODE_SEAD, MODE_CAS, MODE_RTB, MODE_N };
typedef struct {
    uint8_t mode, roe /* weapons: 0 hold, 1 free, 2 tight */, override_ok;
    float aggr;            /* 0..1 */
    Vec3 wp;               /* NED steerpoint */
    float des_alt, des_speed;
} CommanderIntent;

typedef struct {
    CommanderIntent intent;
    int8_t  ent[16];        /* legacy-observation slot -> entity code (Ablation 1a) */
    uint8_t atc;
    uint8_t takeoff_done, landed, done;
    uint8_t sep_violation;
    float   hold_timer, phi_prev, E_prev;
    float   cas_credit;                      /* CAS shaping: bomb-aim term kept once the last bomb has left (amendment 5) */
    float   ep_return;
    int8_t  cycle;             /* legacy-observation SEAD attack/egress cue */
    int8_t  evade_dir;         /* legacy-observation SEAD missile-break direction cue */
    /* unified-reward bookkeeping (design doc 8.3) */
    uint8_t n_sam_prev, n_armor_prev, n_foe_prev, n_friend_prev, gcas_prev;
    float   fuel_prev;
    uint32_t msl_mask_prev;    /* hostile missiles guiding on this jet at the previous tick */
    float   health_prev;
    uint16_t n_waste_prev;
} AgentState;

typedef struct {
    float ep_return; uint32_t ep_len; uint32_t n_episodes, n_success, n_crash; uint8_t last_crash, last_mode; float last_x, last_agl;
} ViperLog;

enum { SCEN_TRAFFIC_OPS = 0, SCEN_BVR, SCEN_WVR, SCEN_SEAD, SCEN_CAS, SCEN_MIXED, SCEN_A2A, SCEN_SEAD_CAS };

/* =====================================================================================================================
 * VIPER Stack v2: FCC (Layer 1) and FPEC (Layer 2) per-jet state.  Contract constants are in viper_iface.h.
 * ===================================================================================================================== */
#define VIPER_N_SLOTS     16

typedef struct {                       /* decoded brain-rate command (one per action head) */
    uint8_t tgt, wpn, ref, daz, del, gfrac, speed, floor, cm, radar, commit;
} FpecCmd;

typedef struct { Vec3 r, rdot; uint8_t valid; } FpecRef;      /* reference direction (NED unit) and its rate */

typedef struct {
    FpecCmd cmd;
    Vec3 d_hat;            /* commanded flight-path direction (after deflection, smoothing, floor filter, energy protection) */
    Vec3 d_own;            /* OWN_VEL latch */
    Vec3 a_turn;           /* inertial turn acceleration from guidance */
    Vec3 n_latch;          /* latched turn-plane normal */
    Vec3 v_prev;           /* previous guidance velocity direction (achieved path rate) */
    Vec3 l_prev;           /* previous commanded lift direction (tracker feed-forward) */
    float nz_ceiling, g_lim;
    float v_tgt;           /* true-airspeed target, m/s */
    float push_timer, thr_i, w_pole, gcas_age, res_pitch, res_roll, res_scale, theta, bank_err, p_cmd;
    uint8_t n_valid, v_valid, l_valid, push, ab_on, brake_on;
    uint8_t gcas_active, limiter_active, energy_protect, floor_active, fallback, cue_invalid, terminal, gear_cmd, has_cmd;
    float nz_prev, cool_t;             /* last Nz command (onset limit); time left under the post-excursion Nz cap */
    float nz_trim;                     /* command reduction held while the measured load factor is at the limit */
    float nz_meas, nz_rate;            /* measured load factor at the last tick and its filtered rate */
    float p_meas, p_rate;              /* the same for the body roll rate */
} FpecState;

typedef struct {
    int16_t code;                      /* entity code (-1 = free slot) */
    uint8_t type;                      /* ETYPE_* */
    uint8_t source;                    /* SRC_* */
    uint8_t range_valid, terrain_masked, emitter, assigned, briefed, rwr, in_window, sam_inside;
    uint8_t notch_l_clear, notch_r_clear, wpn_mask;
    uint16_t ref_mask;
    float quality, age, pos_err, prio;
    Vec3 pos, vel;                     /* estimate (noisy when the hooks are non-zero) */
    Vec3 hist_pos[2], hist_vel[2];     /* sensor-latency FIFO */
    /* cached cues */
    float pk_aam, pk_ir, pk_harm, rn[4], ccip_along, ccip_cross, frin_n, frin_tti, sam_ratio, sam_time, tti, tti_conf;
    Vec3 notch_l, notch_r, crank_l, crank_r;
} FccTrack;

enum { ETYPE_HOSTILE_AIR = 0, ETYPE_FRIEND_AIR, ETYPE_MISSILE_IN, ETYPE_MISSILE_OWN, ETYPE_SAM, ETYPE_GROUND, ETYPE_WAYPOINT, ETYPE_RUNWAY, ETYPE_N };
enum { SRC_RADAR = 0, SRC_DATALINK, SRC_RWR, SRC_MWS, SRC_MEMORY, SRC_N };
enum { FS_IDLE = 0, FS_DWELL, FS_ARMED, FS_LAUNCH, FS_SUPPORT, FS_DONE, FS_N };

typedef struct {
    FccTrack trk[VIPER_N_SLOTS];
    /* fire control */
    uint8_t fire_state, req_wpn, evicted, ripple_n, ripple_k, support_required, own_msl_n;
    int8_t  support_msl;
    int16_t req_code;
    float dwell_t, arm_t, time_to_active, own_tti, release_in;      /* release_in >= 0: bomb release scheduled this many s ahead */
    float along_prev; uint8_t along_valid;                          /* impact-point closure rate estimate */
    uint16_t n_launch, n_waste;
    /* ownship cues */
    float es_prev, ps, ttt, fan[20];
    float ccip_x, ccip_y; uint8_t ccip_valid;
    uint8_t ils_valid, es_valid;
    float ils_loc, ils_gs, ils_vref_err, ils_crab, ils_along, ils_height;
    uint32_t noise_rng; float wind_err_x, wind_err_y, mass_err;
} FccState;

typedef struct {                       /* sensor / track error model hooks: all zero until Ablation 4 */
    float wind_err;        /* m/s 1-sigma wind-estimate error */
    float mass_err;        /* fraction 1-sigma mass-estimate error */
    float pos_per_km;      /* m of position noise per km of range */
    float vel_noise;       /* m/s 1-sigma velocity noise */
    float gimbal_drop;     /* probability per FCC tick of dropping a radar track near the gimbal edge */
    uint8_t latency;       /* sensor latency in FCC ticks, 0..2 */
} FccNoise;

/* Epistemic parameters for uncertainty sweeps (train/uq_sweep.py).  Zero means "the default" (a multiplier of 1, no drop),
 * so a zero-initialised env behaves exactly as before and the defaults cost no random draws. */
typedef struct {
    float blue_jet_pk_mult, red_jet_pk_mult;           /* kill probability of missiles fired by each side's jets (AIM-9X,
                                                          AIM-120, HARM), times the DR value */
    float sam_pk_mult;                                 /* kill probability of SAM missiles */
    float blue_radar_range_mult, red_radar_range_mult; /* each side's jet radar detection range */
    float sam_radar_range_mult;                        /* SAM battery search range */
    float blue_ir_range_mult, red_ir_range_mult;       /* each side's IR and visual detection range */
    float datalink_drop;                               /* probability per FCC tick that a jet's tracks are not shared */
} ViperUQ;
#define VIPER_UQ_M(x) ((x) > 0.0f ? (x) : 1.0f)
/* a side's multiplier: team 0 is blue, anything else red */
#define VIPER_UQ_SIDE(uq, team, f) ((team) == 0 ? VIPER_UQ_M((uq).blue_##f) : VIPER_UQ_M((uq).red_##f))

/* Optional sensor physics (viper_rf.h; sources in docs/PHYSICS_SOURCES.md).  flags 0 is the original sensor model; a zero
 * value in any other field means its default. */
typedef struct {
    uint32_t flags;                    /* VIPER_RF_* */
    float notch_ms;                    /* half-width of the look-down clutter notch, m/s of target radial ground speed (38) */
    float clutter_db;                  /* signal-to-noise penalty inside the notch, dB (20) */
    float jam_erp_w[2];                /* noise-jammer effective radiated power of each side's jets, W; 0 = not jamming */
    float sidelobe_db;                 /* victim antenna sidelobes, dB below the main lobe (30) */
    float cloud_base_m, cloud_top_m;   /* cloud deck, m above sea level (6000, 7800) */
    float cloud_beta;                  /* optical extinction inside the deck, 1/m (0.01) */
    float eccm_db;                     /* radars' margin against noise jamming, dB off the jammer-to-noise ratio (20) */
} ViperRF;

/* Ground-attack training starts (all zero: the original episodes, with no random draws). */
typedef struct {
    float offaxis_deg;   /* the start heading is up to this far off the original run-in, either side */
    float inside_frac;   /* share of jets that start closer to the strike point than their ballistic release distance */
    float eye_lo;        /* > 0: each ground-attack episode draws the visual range for ground units from eye_lo..1 times normal */
} ViperCasStart;

/* Kill-chain events of one episode: when each step of find -> launch -> outcome happened. */
enum { KC_DETECT = 1, KC_LAUNCH = 2, KC_HIT = 3, KC_MISS = 4, KC_KILL = 5 };
#define VIPER_KC_MAX 96
#define VIPER_KC_SAM_ACTOR 16       /* actor codes: 0..7 jets, 16 + s SAM battery s, 255 unknown */
typedef struct {
    float t;                 /* episode time, s */
    uint8_t kind;            /* KC_* */
    uint8_t actor;           /* who detected / fired / killed */
    uint8_t subject;         /* entity code of the target (jets 0..7, SAMs ENT_SAM0 + s), 255 none */
    uint8_t weapon;          /* MSL_* type, 255 for detections and kills */
    uint8_t side;            /* the actor's side: 0 blue jet, 1 red jet, 2 SAM battery, 255 unknown */
    uint8_t pad_[3];
    float range;             /* m from actor to subject at the event (bombs: horizontal, to the briefed point), -1 unknown */
} ViperKcEvent;

/* ---- environment (allocated statically by the host) ---- */
struct ViperEnv;
typedef void (*ViperAiHook)(struct ViperEnv* e, int jet, int32_t* act, void* user);

/* ---- mouse-aim instructor for a human-flown jet (core/src/viper_mouseaim.c, run every physics tick) ---- */
typedef struct {
    Vec3 aim;                  /* NED unit vector the player points at (mouse circle) */
    Vec3 aim_f;                /* low-passed aim (about 25 ms) */
    float throttle;            /* 0 idle .. 1 military .. 1.5 full afterburner */
    float nz_prev, roll_prev;  /* previous outputs (slew limits) */
    float rudder_sign;         /* +1: positive pedal turns the nose right (set by viper_mouseaim_reset) */
    float theta, blend;        /* diagnostics: angle to aim (rad), manoeuvre share 0 (precision) .. 1 (manoeuvre) */
    int8_t pitch_ovr, roll_ovr, yaw_ovr;   /* keyboard overrides -1 / 0 / +1 (W-S, D-A, E-Q) */
    uint8_t enabled, speedbrake, gear, brake, initialised;
} ViperMouseAim;

typedef struct ViperEnv {
    float*   observations;
    float*   final_observations; /* terminal state saved before auto-reset; truncated PPO bootstrap */
    float*   final_privileged;   /* matching CTDE critic state for the final observation */
    unsigned char* masks;        /* [n_agents, VIPER_MASK_DIM] action masks matching `observations` (optional) */
    unsigned char* final_masks;  /* optional */
    int32_t* actions;
    float*   rewards;
    unsigned char* terminals;
    unsigned char* truncations;

    uint8_t n_agents, n_jets;
    float time_s;
    AgentState   agent[VIPER_MAX_JETS];
    JetState     jets[VIPER_MAX_JETS];
    MissileState missiles[VIPER_MAX_MISSILES];
    SamState     sams[VIPER_MAX_SAMS];
    GroundUnit   ground[VIPER_MAX_GROUND];
    TrafficPlane traffic[VIPER_MAX_TRAFFIC];
    Airfield     runway;
    ViperWorld   world;
    const float* heightmap;
    const float* external_heightmap;
    float dr_scale;            /* 0 = exact flat legacy world, 1 = full terrain/weather/airframe/loadout/spawn randomisation (continuous) */
    float dr_eff;              /* effective scale of the CURRENT episode */

    /* sensor products (refreshed every FCC tick) */
    uint64_t trk_own[VIPER_MAX_JETS];   /* bit per entity code 0..63 */
    uint64_t trk_team[2];
    uint64_t trk_hist[2][VIPER_MAX_JETS]; /* own-track history for 0.2 s datalink latency */
    uint8_t  intent_shifts; float next_shift_s;
    uint8_t  rwr[VIPER_MAX_JETS][VIPER_MAX_MISSILES + 40]; /* 0 none 1 search 2 lock 3 launch, by entity code */
    float    ev[VIPER_MAX_JETS];        /* weapon-event ledger (diagnostics) */
    uint8_t  n_traffic, scenario_cur;
    uint16_t sams_total, armor_total;
    uint32_t rng_state, tick, max_ticks;        /* tick counts 10 Hz FCC ticks */
    uint8_t  scenario_mode, curriculum_level;
    uint32_t episode_seed, next_episode_seed, last_episode_seed;
    uint8_t episode_level, next_episode_level, last_episode_level;
    uint8_t episode_success, last_episode_success;
    float last_episode_return;
    ViperLog log;

    /* ---- live (game) mode and externally driven opponents ---- */
    float    live_accum;
    uint8_t  live_phase, player_jet /* 255 = none */, player_weapon, player_cm;
    ViperCmd player_cmd;
    ViperMouseAim player_aim;                      /* player_aim.enabled: player_cmd comes from the mouse-aim instructor */
    ViperCmd live_cmd[VIPER_MAX_JETS];
    ViperAiHook ai_hook; void* ai_user;
    ViperAiHook red_hook; void* red_user;          /* game: pilot for the red jets (viper_set_red_hook); host only */
    uint8_t  red_external;                         /* 1: red jets read red_actions instead of the scripted tactician */
    int32_t  red_actions[VIPER_MAX_JETS * 11];     /* indexed by jet * VIPER_ACT_BRANCHES */
    uint8_t  red_profile;                          /* 0 default, 1 high-altitude sniper, 2 terrain hugger, 3 WVR knife fighter */
    uint8_t  substeps;                             /* physics ticks per brain decision: 20 = 5 Hz (default), 10 = 10 Hz */

    /* ---- v2 configuration ---- */
    uint8_t  frame_cfg;                            /* FRAME_LIFT / FRAME_HORIZON_BLEND */
    uint8_t  obs_mode;                             /* 0 = v2 entity observation, 1 = legacy 289 observation + mask bits (Ablation 1a) */
    uint8_t  radar_head, commit_head;              /* phase-2 heads (flag-gated, default off) */
    uint8_t  crank_refs;                           /* CRANK_L/R references: Sprint 1 found TARGET_LOS +-40 deg redundant, default 0 */
    float    smooth_tau;                           /* command smoothing time constant, s (0 = off) */
    float    terrain_mult;                         /* robustness sweeps: extra terrain elevation scale applied before spawning (0 = off) */
    float    reward_gamma_tau;                     /* potential-shaping discount horizon, s */
    FccNoise noise;
    FpecState fpec[VIPER_MAX_JETS];
    FccState  fcc[VIPER_MAX_JETS];
    uint8_t  commit_left[VIPER_MAX_JETS];
    int32_t  prev_act[VIPER_MAX_JETS * 11];
    /* episode metrics (agent 0 unless noted) */
    uint16_t m_gcas, m_shots, m_waste, m_dup_harm, m_fallback, m_aam_shots, m_aam_kills, m_msl_in, m_msl_defeated, m_bombs, m_ccip_n;
    float    m_sam_time, m_ccip_err_sum, m_min_agl, m_first_shot_s;
    uint16_t m_harm_shots, m_dep_mask;             /* HARMs fired by agent 0; bit per jet that departed */
    float    m_nz_run[VIPER_MAX_JETS], m_nz_hold, m_nz_peak;   /* current / longest continuous time above the load limit, peak */
    float    last_dep_info[12], last_ovl_info[12]; /* the two records below, for the last finished episode */
    float    m_dep_info[12], m_ovl_info[12];       /* state at the first departure / overload of the episode (diagnostics):
                                                      time, jet, cause bits, alpha deg, beta deg, p, EAS, nz, FPEC Nz command, q,
                                                      health, push */
    float    last_metrics[32];                     /* metrics of the last finished episode (see viper_env_metrics) */

    /* ---- uncertainty sweeps and kill-chain telemetry (appended; all zero = off) ---- */
    ViperUQ  uq;
    uint64_t kc_seen[VIPER_MAX_JETS];               /* entity codes each jet has already detected this episode */
    uint16_t kc_n, last_kc_n;
    ViperKcEvent kc[VIPER_KC_MAX], last_kc[VIPER_KC_MAX];   /* this episode / the last finished one */
    uint8_t  use_vmap;                             /* 1: episodes fly over the loaded real-world terrain (viper_vmap.h) */
    uint8_t  terrain_los;                          /* 1: exact, curved-Earth line of sight on any terrain (always on the island) */
    float    sep_min, sep_max;                     /* m, BVR / WVR start separation range; sep_max 0 = the scenario's own */
    uint8_t  sam_doctrine;                         /* VIPER_SAM_* bits, 0: the original SAM batteries */
    float    sam_coast_s;                          /* VIPER_SAM_COAST: longest coast without a track, s (0 = 8) */
    ViperRF  rf;                                   /* optional sensor physics; all zero = off */
    ViperCasStart cas;                             /* ground-attack training starts; all zero = off */
    float    cas_eye;                              /* this episode's drawn visual-range factor (0: not drawn) */
    float*   final_privx;                          /* optional: the privileged extension of the terminal state */
    /* ground-defence sites under external control (viper_sam.h): the held action of each site, and each site's reward
     * since it was last read (damage done by its missiles, less its loss and the missiles fired) */
    uint8_t  sam_external;
    int32_t  sam_act[VIPER_MAX_SAMS * 4];          /* per site: target slot, radar mode, launch, shutdown length */
    float    sam_rew[VIPER_MAX_SAMS];
    /* a defended asset for the operators to protect, and their passive sensor; all zero = off */
    uint8_t  def_sites;                            /* ground attack: 1 to this many sites defend the convoy */
    uint8_t  def_harms;                            /* ... and each attacking aircraft also carries this many anti-radiation missiles */
    float    sam_eo_m;                             /* range of each site's electro-optical tracker, m (0 = none) */
} ViperEnv;

/* ground-defence behaviour bits (ViperEnv.sam_doctrine) */
#define VIPER_SAM_DISCIPLINE 1u  /* no emission blink while a missile of theirs is in flight; launches only inside an
                                    aspect / closure envelope */
#define VIPER_SAM_COAST      2u  /* a missile that loses both tracks coasts toward the predicted point and can reacquire */
#define VIPER_SAM_HANDOFF    4u  /* another battery tracking the same jet can take over command guidance */
#define VIPER_SAM_REACH      8u  /* a longer-reach interceptor: launches to 40 km, about 70 s of flight */

#endif /* VIPER_TYPES_H */

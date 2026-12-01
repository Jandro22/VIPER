/* viper_war.h - the shared war environment, sprint B1: one registry for every kind of unit, component state instead of
 * hit points, a 1 km spatial grid and the world's changing state, over the tactical map.  It runs beside the mission
 * environments (ViperEnv, ViperHeloEnv), which stay as they are and serve as regression references.
 *
 * What B1 does each 10 Hz tick: weather, smoke, fires and cues age; units follow straight move orders (land units at the
 * terrain's speed, stopped by water, steep ground and wrecks; vessels on the sea; aircraft flying straight at a set height,
 * a placeholder until the flight models plug in); signatures, cover and capabilities are refreshed; munitions fall; the
 * grid is rebuilt.  Sensors, tracks and cues are B2, weapon effects B3, flight models B4.
 *
 * Layout: struct of arrays in one block, every array [envs * per_env], entity i = env * entities + slot, so a GPU thread
 * per entity reads contiguous memory.  The same code runs on the CPU and, through gen_device_src.py, on the GPU.  Every
 * class value is a game assumption (docs/PHYSICS_SOURCES.md section 9). */
#ifndef VIPER_WAR_H
#define VIPER_WAR_H
#include "viper_types.h"
#include "viper_tac_view.h"
#ifdef __cplusplus
extern "C" {
#endif

#define WAR_DT          0.1f         /* one tick, s */
#define WAR_GRID_M      1000.0f
#define WAR_COMPONENTS  14           /* component slots per entity; their meaning depends on the family */
#define WAR_FAILED      64           /* a component below this integrity (of 255) no longer works */
#define WAR_WIND_N      4            /* wind cells a side */
#define WAR_NONE        0xFFFFFFFFu

typedef enum { WAR_FIXED_WING, WAR_HELO, WAR_UAV, WAR_ARMOR, WAR_INFANTRY, WAR_AIR_DEFENCE, WAR_ARTILLERY, WAR_EW_C2,
               WAR_LOGISTICS, WAR_NAVAL, WAR_STRUCTURE, WAR_DOMAINS } WarDomain;
typedef enum { WAR_POOL_AIR, WAR_POOL_GROUND, WAR_POOL_STATIC, WAR_POOL_NAVAL, WAR_POOLS } WarPool;
typedef enum { WAR_FAM_AIRCRAFT, WAR_FAM_ROTORCRAFT, WAR_FAM_VEHICLE, WAR_FAM_INFANTRY, WAR_FAM_VESSEL, WAR_FAM_STRUCTURE } WarFamily;
/* the first three are ViperMove */
typedef enum { WAR_WHEELED, WAR_TRACKED, WAR_FOOT, WAR_FLY, WAR_SAIL, WAR_FIXED } WarMover;

typedef enum {
    WAR_FIGHTER, WAR_STRIKE_JET, WAR_ATTACK_HELO, WAR_UTILITY_HELO, WAR_RECON_UAV, WAR_LOITERING_MUNITION, WAR_STANDOFF_JAMMER,
    WAR_TANK, WAR_IFV, WAR_RECON_VEHICLE, WAR_INFANTRY_SQUAD, WAR_SHORAD, WAR_SAM_BATTERY, WAR_SEARCH_RADAR, WAR_TUBE_ARTILLERY,
    WAR_ROCKET_ARTILLERY, WAR_COUNTER_BATTERY_RADAR, WAR_JAMMER, WAR_COMMAND_POST, WAR_RADIO_RELAY, WAR_SUPPLY_TRUCK,
    WAR_ENGINEER_VEHICLE, WAR_PATROL_CRAFT, WAR_ESCORT_SHIP, WAR_LANDING_CRAFT, WAR_SUPPLY_SHIP, WAR_DEPOT, WAR_FARP,
    WAR_AIRFIELD, WAR_CLASSES
} WarClassId;

enum { WAR_EMIT_SEARCH = 1, WAR_EMIT_TRACK = 2, WAR_EMIT_RADIO = 4, WAR_EMIT_JAM = 8 };

typedef struct {
    uint8_t domain, pool, family, mover, engines, soldiers, emits;
    float speed;                       /* m/s: the most it does; land units also obey the terrain */
    float height;                      /* aircraft cruise height above ground, m */
    float rcs, ir, visual, acoustic;   /* radar cross-section m^2, relative infrared, size m, noise dB at 100 m */
    float fuel_s;
    uint16_t ammo;
} WarClass;
const WarClass* war_class(int cls);    /* an unknown class is the first */

/* ---- components: what a unit is made of.  No unit has hit points. ---- */
/* aircraft and rotorcraft */
enum { WAR_C_AVIONICS, WAR_C_COCKPIT, WAR_C_ENGINE_L, WAR_C_ENGINE_R, WAR_C_FUEL, WAR_C_CONTROLS, WAR_C_WING_L, WAR_C_WING_R,
       WAR_C_TAIL, WAR_C_SENSOR, WAR_C_WEAPONS, WAR_C_MAIN_ROTOR, WAR_C_GEARBOX, WAR_C_TAIL_ROTOR };
/* ground vehicles */
enum { WAR_V_POWERPACK, WAR_V_MOBILITY, WAR_V_WEAPON, WAR_V_OPTICS_RADAR, WAR_V_AMMO, WAR_V_CREW, WAR_V_FUEL, WAR_V_COMMS };
/* vessels */
enum { WAR_N_HULL, WAR_N_PROPULSION, WAR_N_MAST, WAR_N_WEAPONS, WAR_N_MAGAZINE, WAR_N_CREW, WAR_N_FUEL, WAR_N_COMMS };
/* structures */
enum { WAR_S_STRUCTURE, WAR_S_DECK, WAR_S_EQUIPMENT, WAR_S_FUEL_STORE, WAR_S_AMMO_STORE, WAR_S_CREW, WAR_S_COMMS };
/* an infantry squad's slots are its soldiers */
enum { WAR_ST_LEAK = 1, WAR_ST_FIRE = 2, WAR_ST_JAMMED = 4, WAR_ST_SUPPRESSED = 8, WAR_ST_DOWN = 16 };   /* DOWN: incapacitated */

enum { WAR_CAN_MOVE = 1, WAR_CAN_FIRE = 2, WAR_CAN_SEE = 4, WAR_CAN_TALK = 8, WAR_DESTROYED = 16 };
enum { WAR_HOLD, WAR_MOVE };
enum { WAR_HALTED, WAR_MOVING, WAR_DUG_IN, WAR_BLOCKED, WAR_FALLING, WAR_WRECK };

typedef struct {
    int envs;
    int cap[WAR_POOLS];
    int munitions, tracks, cues, smoke, fires, craters, obstructions;     /* per environment; tracks per side */
} WarConfig;
void war_config_train(WarConfig* c, int envs);        /* a compact slice for thousands of environments */
void war_config_theater(WarConfig* c, int envs);      /* the whole island */

/* every array: X(type, name, per-environment count) */
#define WAR_FIELDS(X) \
    X(uint8_t, cls, ENT) X(uint8_t, side, ENT) X(uint8_t, used, ENT) X(uint16_t, gen, ENT) \
    X(float, x, ENT) X(float, y, ENT) X(float, z, ENT) X(float, vx, ENT) X(float, vy, ENT) X(float, vz, ENT) X(float, heading, ENT) \
    X(float, goal_x, ENT) X(float, goal_y, ENT) X(uint8_t, order, ENT) X(uint8_t, posture, ENT) \
    X(uint8_t, suppression, ENT) X(uint8_t, cohesion, ENT) X(uint8_t, cover, ENT) X(uint8_t, concealment, ENT) \
    X(float, sig_rcs, ENT) X(float, sig_ir, ENT) X(float, sig_visual, ENT) X(float, sig_acoustic, ENT) X(uint8_t, emit, ENT) \
    X(uint8_t, caps, ENT) X(float, fuel, ENT) X(uint16_t, ammo, ENT) X(uint8_t, integrity, COMP) X(uint8_t, status, COMP) \
    X(uint8_t, m_type, MUN) X(uint8_t, m_side, MUN) X(uint8_t, m_active, MUN) X(float, m_x, MUN) X(float, m_y, MUN) X(float, m_z, MUN) \
    X(float, m_vx, MUN) X(float, m_vy, MUN) X(float, m_vz, MUN) X(float, m_age, MUN) X(uint32_t, m_owner, MUN) X(uint32_t, m_target, MUN) \
    X(uint32_t, t_subject, TRK) X(float, t_x, TRK) X(float, t_y, TRK) X(float, t_z, TRK) X(float, t_vx, TRK) X(float, t_vy, TRK) \
    X(float, t_vz, TRK) X(float, t_sigma, TRK) X(float, t_age, TRK) X(uint8_t, t_domain, TRK) X(uint8_t, t_quality, TRK) \
    X(uint8_t, t_source, TRK) X(uint8_t, t_flags, TRK) \
    X(uint8_t, c_type, CUE) X(uint8_t, c_side, CUE) X(uint8_t, c_priority, CUE) X(uint8_t, c_active, CUE) X(uint32_t, c_from, CUE) \
    X(uint32_t, c_subject, CUE) X(float, c_x, CUE) X(float, c_y, CUE) X(float, c_expires, CUE) \
    X(uint32_t, tick, ENV) X(uint32_t, seed, ENV) X(float, time_s, ENV) X(float, cloud_base, ENV) X(float, cloud_top, ENV) \
    X(float, visibility, ENV) X(float, daylight, ENV) X(float, wind_x, WIND) X(float, wind_y, WIND) X(uint32_t, bridges_down, BRIDGE) \
    X(float, smoke_x, SMOKE) X(float, smoke_y, SMOKE) X(float, smoke_r, SMOKE) X(float, smoke_age, SMOKE) X(float, smoke_life, SMOKE) \
    X(float, fire_x, FIRE) X(float, fire_y, FIRE) X(float, fire_r, FIRE) X(float, fire_life, FIRE) \
    X(float, crater_x, CRATER) X(float, crater_y, CRATER) X(float, crater_r, CRATER) X(uint8_t, crater_runway, CRATER) \
    X(float, obst_x, OBST) X(float, obst_y, OBST) X(float, obst_r, OBST) X(uint32_t, obst_what, OBST) \
    X(uint16_t, grid_count, ENV) X(uint16_t, cell_item, ENT) X(uint16_t, cell_of, ENT)

typedef struct {
    WarConfig cfg;
    int entities;                      /* per environment: the sum of the pools */
    int pool_first[WAR_POOLS];
    int grid_n;                        /* grid cells a side */
    float grid_x0, grid_y0;
    ViperWorld world;                  /* the terrain heights */
    ViperTacView map;                  /* the tactical map */
#define WAR_DECLARE(type, name, per) type* name;
    WAR_FIELDS(WAR_DECLARE)
#undef WAR_DECLARE
    void* block;                       /* every array above, one allocation */
    size_t bytes;
} War;

/* ---- host: building the state ---- */
size_t war_bind(War* w, void* block);                  /* points the arrays into block (NULL: only sizes it); returns bytes */
int  war_create(War* w, const WarConfig* c, const ViperTacView* map);   /* over the loaded real terrain; 0 if out of memory */
void war_destroy(War* w);
void war_reset_env(War* w, int env, uint32_t seed);    /* empty, calm, all bridges standing */
uint32_t war_spawn(War* w, int env, int cls, int side, float x, float y, float heading);   /* WAR_NONE: bad class or pool full */
int  war_remove(War* w, int env, uint32_t handle);
void war_order_move(War* w, int env, int slot, float x, float y);
void war_bridge(War* w, int env, int bridge, int destroyed);
/* each takes a free place and returns its index, -1 if there is none */
int  war_add_smoke(War* w, int env, float x, float y, float radius, float life_s);
int  war_add_fire(War* w, int env, float x, float y, float radius, float life_s);
int  war_add_crater(War* w, int env, float x, float y, float radius, int on_runway);
int  war_add_obstruction(War* w, int env, float x, float y, float radius, uint32_t what);
int  war_add_cue(War* w, int env, int type, int side, uint32_t from, uint32_t subject, float x, float y, float life_s);
int  war_add_munition(War* w, int env, int type, int side, float x, float y, float z, float vx, float vy, float vz, uint32_t owner);
void war_populate(War* w, int env, uint32_t seed, int units);      /* a mixed force at sensible places, with move orders */
void war_step(War* w);                                 /* one tick of every environment on the CPU */

/* ---- shared by CPU and GPU ---- */
uint32_t war_handle(int domain, int side, int slot, int generation);
int  war_handle_domain(uint32_t h);
int  war_resolve(const War* w, int env, uint32_t handle);          /* the slot, or -1 if gone or reused */
uint8_t war_capabilities(const War* w, int i);         /* WAR_CAN_* from the components; i = env * entities + slot */
int  war_soldiers(const War* w, int i, int* suppressed, int* down);      /* effective soldiers of a squad */
void war_step_world(const War* w, int env);            /* the four stages of a tick, in this order */
void war_step_entity(const War* w, int i);
void war_step_munition(const War* w, int k);           /* k = env * munitions + index */
void war_step_grid(const War* w, int env);
/* entities within radius of (x, y), slots written to out[0 .. max - 1]; returns how many there are (as of the last grid) */
int  war_query(const War* w, int env, float x, float y, float radius, int* out, int max);

#ifdef __cplusplus
}
#endif
#endif

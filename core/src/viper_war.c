/* viper_war.c - the war environment's per-entity and per-environment steps (viper_war.h).  Compiled for the CPU and,
 * through gen_device_src.py, for CUDA: no allocation, no globals but constant tables, and each stage writes only what its
 * own index owns, so the order in which threads run it does not matter. */
#include <math.h>
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_war.h"

#define AIR WAR_POOL_AIR
#define GND WAR_POOL_GROUND
#define STA WAR_POOL_STATIC
#define SEA WAR_POOL_NAVAL
#define RDO WAR_EMIT_RADIO
#define SRC_ WAR_EMIT_SEARCH
#define TRK_ WAR_EMIT_TRACK
#define JAM WAR_EMIT_JAM
/* domain, pool, family, mover, engines, soldiers, emits, speed, height, rcs, ir, visual, acoustic, fuel s, ammo */
static const WarClass WAR_CLASS_TABLE[WAR_CLASSES] = {
    { WAR_FIXED_WING, AIR, WAR_FAM_AIRCRAFT,   WAR_FLY, 1, 0, SRC_ | TRK_ | RDO, 250.0f, 3000.0f, 4.0f, 8.0f, 15.0f, 120.0f, 5400.0f, 8 },
    { WAR_FIXED_WING, AIR, WAR_FAM_AIRCRAFT,   WAR_FLY, 2, 0, SRC_ | RDO,        220.0f, 1500.0f, 12.0f, 10.0f, 18.0f, 125.0f, 6000.0f, 12 },
    { WAR_HELO,       AIR, WAR_FAM_ROTORCRAFT, WAR_FLY, 2, 0, TRK_ | RDO,         65.0f,   60.0f, 5.0f, 3.0f, 15.0f, 100.0f, 7200.0f, 16 },
    { WAR_HELO,       AIR, WAR_FAM_ROTORCRAFT, WAR_FLY, 2, 0, RDO,                70.0f,   80.0f, 7.0f, 3.0f, 18.0f, 102.0f, 7200.0f, 4 },
    { WAR_UAV,        AIR, WAR_FAM_AIRCRAFT,   WAR_FLY, 1, 0, RDO,                40.0f,  800.0f, 0.1f, 0.3f, 4.0f, 70.0f, 36000.0f, 0 },
    { WAR_UAV,        AIR, WAR_FAM_AIRCRAFT,   WAR_FLY, 1, 0, RDO,                45.0f,  300.0f, 0.05f, 0.2f, 2.0f, 75.0f, 3600.0f, 1 },
    { WAR_EW_C2,      AIR, WAR_FAM_AIRCRAFT,   WAR_FLY, 2, 0, JAM | RDO,         200.0f, 6000.0f, 20.0f, 9.0f, 25.0f, 118.0f, 18000.0f, 0 },
    { WAR_ARMOR,      GND, WAR_FAM_VEHICLE,    WAR_TRACKED, 1, 0, RDO,            18.0f, 0.0f, 10.0f, 4.0f, 10.0f, 105.0f, 28800.0f, 40 },
    { WAR_ARMOR,      GND, WAR_FAM_VEHICLE,    WAR_TRACKED, 1, 0, RDO,            18.0f, 0.0f, 8.0f, 3.0f, 8.0f, 100.0f, 28800.0f, 200 },
    { WAR_ARMOR,      GND, WAR_FAM_VEHICLE,    WAR_WHEELED, 1, 0, RDO,            25.0f, 0.0f, 5.0f, 2.0f, 6.0f, 90.0f, 36000.0f, 100 },
    { WAR_INFANTRY,   GND, WAR_FAM_INFANTRY,   WAR_FOOT,    0, 8, RDO,             1.4f, 0.0f, 0.5f, 0.3f, 2.0f, 55.0f, 86400.0f, 24 },
    { WAR_AIR_DEFENCE, GND, WAR_FAM_VEHICLE,   WAR_WHEELED, 1, 0, SRC_ | TRK_ | RDO, 20.0f, 0.0f, 8.0f, 2.5f, 7.0f, 95.0f, 28800.0f, 8 },
    { WAR_AIR_DEFENCE, STA, WAR_FAM_STRUCTURE, WAR_FIXED,   0, 0, SRC_ | TRK_ | RDO, 0.0f, 0.0f, 30.0f, 2.0f, 20.0f, 75.0f, 86400.0f, 16 },
    { WAR_AIR_DEFENCE, STA, WAR_FAM_STRUCTURE, WAR_FIXED,   0, 0, SRC_ | RDO,      0.0f, 0.0f, 40.0f, 2.0f, 18.0f, 70.0f, 86400.0f, 0 },
    { WAR_ARTILLERY,  GND, WAR_FAM_VEHICLE,    WAR_TRACKED, 1, 0, RDO,            14.0f, 0.0f, 10.0f, 3.0f, 10.0f, 100.0f, 28800.0f, 40 },
    { WAR_ARTILLERY,  GND, WAR_FAM_VEHICLE,    WAR_WHEELED, 1, 0, RDO,            20.0f, 0.0f, 9.0f, 3.0f, 10.0f, 95.0f, 28800.0f, 12 },
    { WAR_ARTILLERY,  GND, WAR_FAM_VEHICLE,    WAR_WHEELED, 1, 0, SRC_ | RDO,     20.0f, 0.0f, 12.0f, 2.0f, 8.0f, 90.0f, 28800.0f, 0 },
    { WAR_EW_C2,      GND, WAR_FAM_VEHICLE,    WAR_WHEELED, 1, 0, JAM | RDO,      20.0f, 0.0f, 8.0f, 2.0f, 7.0f, 90.0f, 28800.0f, 0 },
    { WAR_EW_C2,      GND, WAR_FAM_VEHICLE,    WAR_WHEELED, 1, 0, RDO,            20.0f, 0.0f, 8.0f, 2.0f, 8.0f, 85.0f, 36000.0f, 0 },
    { WAR_EW_C2,      STA, WAR_FAM_STRUCTURE,  WAR_FIXED,   0, 0, RDO,             0.0f, 0.0f, 10.0f, 0.5f, 12.0f, 45.0f, 86400.0f, 0 },
    { WAR_LOGISTICS,  GND, WAR_FAM_VEHICLE,    WAR_WHEELED, 1, 0, RDO,            20.0f, 0.0f, 9.0f, 2.0f, 9.0f, 90.0f, 43200.0f, 0 },
    { WAR_LOGISTICS,  GND, WAR_FAM_VEHICLE,    WAR_TRACKED, 1, 0, RDO,            12.0f, 0.0f, 10.0f, 3.0f, 10.0f, 100.0f, 28800.0f, 0 },
    { WAR_NAVAL,      SEA, WAR_FAM_VESSEL,     WAR_SAIL,    2, 0, SRC_ | RDO,     18.0f, 0.0f, 300.0f, 4.0f, 30.0f, 95.0f, 86400.0f, 40 },
    { WAR_NAVAL,      SEA, WAR_FAM_VESSEL,     WAR_SAIL,    2, 0, SRC_ | TRK_ | RDO, 15.0f, 0.0f, 2000.0f, 8.0f, 100.0f, 100.0f, 172800.0f, 60 },
    { WAR_NAVAL,      SEA, WAR_FAM_VESSEL,     WAR_SAIL,    2, 0, RDO,             8.0f, 0.0f, 500.0f, 4.0f, 40.0f, 95.0f, 86400.0f, 0 },
    { WAR_NAVAL,      SEA, WAR_FAM_VESSEL,     WAR_SAIL,    1, 0, RDO,             7.0f, 0.0f, 3000.0f, 6.0f, 90.0f, 95.0f, 172800.0f, 0 },
    { WAR_STRUCTURE,  STA, WAR_FAM_STRUCTURE,  WAR_FIXED,   0, 0, RDO,             0.0f, 0.0f, 100.0f, 1.0f, 60.0f, 50.0f, 86400.0f, 0 },
    { WAR_LOGISTICS,  STA, WAR_FAM_STRUCTURE,  WAR_FIXED,   0, 0, RDO,             0.0f, 0.0f, 50.0f, 1.0f, 40.0f, 70.0f, 86400.0f, 0 },
    { WAR_STRUCTURE,  STA, WAR_FAM_STRUCTURE,  WAR_FIXED,   0, 0, RDO,             0.0f, 0.0f, 500.0f, 2.0f, 400.0f, 60.0f, 86400.0f, 0 },
};
#undef AIR
#undef GND
#undef STA
#undef SEA
#undef RDO
#undef SRC_
#undef TRK_
#undef JAM

const WarClass* war_class(int cls) { return &WAR_CLASS_TABLE[cls >= 0 && cls < WAR_CLASSES ? cls : 0]; }

/* ---- handles: domain 4 bits, side 2, slot 12, generation 14 ---- */
uint32_t war_handle(int domain, int side, int slot, int generation) {
    return (uint32_t)(domain & 15) << 28 | (uint32_t)(side & 3) << 26 | (uint32_t)(slot & 4095) << 14 | (uint32_t)(generation & 16383);
}
int war_handle_domain(uint32_t h) { return (int)(h >> 28); }
int war_resolve(const War* w, int env, uint32_t handle) {
    const int slot = (int)(handle >> 14 & 4095u);
    if (handle == WAR_NONE || env < 0 || env >= w->cfg.envs || slot >= w->entities) return -1;
    const int i = env * w->entities + slot;
    if (!w->used[i] || w->gen[i] != (handle & 16383u) || war_class(w->cls[i])->domain != (int)(handle >> 28)) return -1;
    return slot;
}

/* ---- what a unit can still do ---- */
static int war_ok(const War* w, int i, int component) { return w->integrity[i * WAR_COMPONENTS + component] >= WAR_FAILED; }

int war_soldiers(const War* w, int i, int* suppressed, int* down) {
    const int n = war_class(w->cls[i])->soldiers;
    int effective = 0, pinned = 0, out = 0;
    for (int k = 0; k < n && k < WAR_COMPONENTS; k++) {
        const int s = w->status[i * WAR_COMPONENTS + k];
        if ((s & WAR_ST_DOWN) || !war_ok(w, i, k)) out++;
        else if (s & WAR_ST_SUPPRESSED) pinned++;
        else effective++;
    }
    if (suppressed) *suppressed = pinned;
    if (down) *down = out;
    return effective;
}

uint8_t war_capabilities(const War* w, int i) {
    const WarClass* c = war_class(w->cls[i]);
    int dead = 0, move = 0, fire = 0, see = 0, talk = 0;
    switch (c->family) {
    case WAR_FAM_AIRCRAFT:
    case WAR_FAM_ROTORCRAFT: {
        const int rotor = c->family == WAR_FAM_ROTORCRAFT;
        dead = !war_ok(w, i, WAR_C_COCKPIT) || !war_ok(w, i, WAR_C_WING_L) || !war_ok(w, i, WAR_C_WING_R) || !war_ok(w, i, WAR_C_TAIL) ||
               (rotor && (!war_ok(w, i, WAR_C_MAIN_ROTOR) || !war_ok(w, i, WAR_C_GEARBOX)));
        const int power = war_ok(w, i, WAR_C_ENGINE_L) || (c->engines > 1 && war_ok(w, i, WAR_C_ENGINE_R));
        move = power && war_ok(w, i, WAR_C_CONTROLS) && (!rotor || war_ok(w, i, WAR_C_TAIL_ROTOR));
        see = war_ok(w, i, WAR_C_AVIONICS) || war_ok(w, i, WAR_C_SENSOR);
        fire = see && war_ok(w, i, WAR_C_WEAPONS);
        talk = war_ok(w, i, WAR_C_AVIONICS);
        break;
    }
    case WAR_FAM_VEHICLE:
        dead = !war_ok(w, i, WAR_V_AMMO) || !war_ok(w, i, WAR_V_CREW);
        move = war_ok(w, i, WAR_V_POWERPACK) && war_ok(w, i, WAR_V_MOBILITY) && war_ok(w, i, WAR_V_FUEL);
        fire = war_ok(w, i, WAR_V_WEAPON); see = war_ok(w, i, WAR_V_OPTICS_RADAR); talk = war_ok(w, i, WAR_V_COMMS);
        break;
    case WAR_FAM_INFANTRY: {
        int pinned = 0;
        const int effective = war_soldiers(w, i, &pinned, 0);
        dead = effective + pinned == 0;
        move = see = effective + pinned > 0; fire = effective > 0; talk = effective + pinned > 1;
        break;
    }
    case WAR_FAM_VESSEL:
        dead = !war_ok(w, i, WAR_N_HULL) || !war_ok(w, i, WAR_N_MAGAZINE);
        move = war_ok(w, i, WAR_N_PROPULSION) && war_ok(w, i, WAR_N_FUEL);
        fire = war_ok(w, i, WAR_N_WEAPONS); see = war_ok(w, i, WAR_N_MAST); talk = war_ok(w, i, WAR_N_COMMS);
        break;
    default:
        dead = !war_ok(w, i, WAR_S_STRUCTURE);
        fire = see = war_ok(w, i, WAR_S_EQUIPMENT); talk = war_ok(w, i, WAR_S_COMMS);
        break;
    }
    if (dead) return WAR_DESTROYED;
    return (uint8_t)((move ? WAR_CAN_MOVE : 0) | (fire ? WAR_CAN_FIRE : 0) | (see ? WAR_CAN_SEE : 0) | (talk ? WAR_CAN_TALK : 0));
}

/* ---- the world ---- */
/* a repeatable draw from the environment's seed, the tick and a key: no stored generator, so threads cannot reorder it */
static float war_draw(uint32_t seed, uint32_t tick, uint32_t key) {
    uint32_t h = seed ^ 0x9E3779B9u;
    h ^= tick + 0x85EBCA6Bu + (h << 6) + (h >> 2);
    h ^= key + 0xC2B2AE35u + (h << 6) + (h >> 2);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

static int war_wind_cell(const War* w, float x, float y) {
    const float extent = (float)(w->map.n - 1) * w->map.cell;
    int i = (int)((x - w->map.x0) / extent * WAR_WIND_N), j = (int)((y - w->map.y0) / extent * WAR_WIND_N);
    i = i < 0 ? 0 : (i >= WAR_WIND_N ? WAR_WIND_N - 1 : i); j = j < 0 ? 0 : (j >= WAR_WIND_N ? WAR_WIND_N - 1 : j);
    return i * WAR_WIND_N + j;
}

void war_step_world(const War* w, int env) {
    const WarConfig* c = &w->cfg;
    const uint32_t tick = ++w->tick[env];
    const float t = w->time_s[env] += WAR_DT;
    for (int k = 0; k < WAR_WIND_N * WAR_WIND_N; k++) {
        const int a = env * WAR_WIND_N * WAR_WIND_N + k;
        w->wind_x[a] = vclampf(w->wind_x[a] + (war_draw(w->seed[env], tick, 2u * k) - 0.5f) * 0.1f, -15.0f, 15.0f);
        w->wind_y[a] = vclampf(w->wind_y[a] + (war_draw(w->seed[env], tick, 2u * k + 1u) - 0.5f) * 0.1f, -15.0f, 15.0f);
    }
    for (int k = 0; k < c->smoke; k++) {
        const int a = env * c->smoke + k;
        if (w->smoke_life[a] <= 0.0f) continue;
        w->smoke_age[a] += WAR_DT;
        if (w->smoke_age[a] >= w->smoke_life[a]) { w->smoke_life[a] = 0.0f; continue; }
        const int wc = env * WAR_WIND_N * WAR_WIND_N + war_wind_cell(w, w->smoke_x[a], w->smoke_y[a]);
        w->smoke_x[a] += w->wind_x[wc] * WAR_DT; w->smoke_y[a] += w->wind_y[wc] * WAR_DT; w->smoke_r[a] += 0.5f * WAR_DT;
    }
    for (int k = 0; k < c->fires; k++) {
        const int a = env * c->fires + k;
        if (w->fire_life[a] <= 0.0f) continue;
        w->fire_life[a] -= WAR_DT;
        if (tick % 50u != (uint32_t)k % 50u) continue;                   /* a puff of smoke every 5 s, if there is room */
        for (int s = 0; s < c->smoke; s++) {
            const int b = env * c->smoke + s;
            if (w->smoke_life[b] > 0.0f) continue;
            w->smoke_x[b] = w->fire_x[a]; w->smoke_y[b] = w->fire_y[a]; w->smoke_r[b] = w->fire_r[a];
            w->smoke_age[b] = 0.0f; w->smoke_life[b] = 60.0f;
            break;
        }
    }
    for (int k = 0; k < c->cues; k++) {
        const int a = env * c->cues + k;
        if (w->c_active[a] && t >= w->c_expires[a]) w->c_active[a] = 0;
    }
}

/* ---- units ---- */
static float war_integrity(const War* w, int i, int component) { return (float)w->integrity[i * WAR_COMPONENTS + component] / 255.0f; }

static int war_obstructed(const War* w, int env, float x, float y, float from_x, float from_y) {
    for (int k = 0; k < w->cfg.obstructions; k++) {
        const int a = env * w->cfg.obstructions + k;
        if (w->obst_r[a] <= 0.0f) continue;
        const float dx = x - w->obst_x[a], dy = y - w->obst_y[a], px = from_x - w->obst_x[a], py = from_y - w->obst_y[a];
        /* a unit already inside may leave; none may go further in */
        if (dx * dx + dy * dy < w->obst_r[a] * w->obst_r[a] && dx * dx + dy * dy < px * px + py * py) return 1;
    }
    return 0;
}

/* how fast this unit moves toward its goal this tick (m/s), 0 if it cannot; sets the posture when stopped by the ground */
static float war_move(const War* w, int env, int i, const WarClass* c, uint8_t caps, float* nx, float* ny) {
    const float x = w->x[i], y = w->y[i];
    const float dx = w->goal_x[i] - x, dy = w->goal_y[i] - y, left = sqrtf(dx * dx + dy * dy);
    *nx = x; *ny = y;
    if (w->order[i] != WAR_MOVE || c->mover == WAR_FIXED) return 0.0f;
    if (left < (c->mover == WAR_FLY ? 150.0f : 3.0f)) { w->order[i] = WAR_HOLD; w->posture[i] = WAR_HALTED; return 0.0f; }
    if (!(caps & WAR_CAN_MOVE) || w->fuel[i] <= 0.0f) { w->posture[i] = WAR_HALTED; return 0.0f; }
    float v = c->speed;
    if (c->mover <= WAR_FOOT) {
        const long here = viper_view_cell(&w->map, x, y);
        const ViperBridges* br = (const ViperBridges*)(w->bridges_down + env * (VIPER_MAX_BRIDGES / 32));
        v = fminf(v, viper_view_cell_speed(&w->map, br, here, c->mover));
        if (c->family == WAR_FAM_VEHICLE) v *= war_integrity(w, i, WAR_V_POWERPACK) * war_integrity(w, i, WAR_V_MOBILITY);
        v *= 1.0f - 0.7f * (float)w->suppression[i] / 255.0f;
        if (v <= 0.0f) { w->posture[i] = WAR_BLOCKED; return 0.0f; }
        const float step = fminf(v * WAR_DT, left);
        *nx = x + dx / left * step; *ny = y + dy / left * step;
        if (viper_view_cell_speed(&w->map, br, viper_view_cell(&w->map, *nx, *ny), c->mover) <= 0.0f ||
            war_obstructed(w, env, *nx, *ny, x, y)) { *nx = x; *ny = y; w->posture[i] = WAR_BLOCKED; return 0.0f; }
    } else if (c->mover == WAR_SAIL) {
        v *= war_integrity(w, i, WAR_N_PROPULSION);
        const float step = fminf(v * WAR_DT, left);
        *nx = x + dx / left * step; *ny = y + dy / left * step;
        const long to = viper_view_cell(&w->map, *nx, *ny);              /* beyond the grid is open sea */
        if (to >= 0 && (w->map.surface[to] & 15) != VMAP_WATER) { *nx = x; *ny = y; w->posture[i] = WAR_BLOCKED; return 0.0f; }
    } else {
        const float left_engine = war_integrity(w, i, WAR_C_ENGINE_L), right_engine = war_integrity(w, i, WAR_C_ENGINE_R);
        const float power = c->engines > 1 ? 0.5f * (left_engine + right_engine) : left_engine;
        v *= 0.4f + 0.6f * power;
        const float step = fminf(v * WAR_DT, left);
        *nx = x + dx / left * step; *ny = y + dy / left * step;
    }
    w->posture[i] = WAR_MOVING;
    return v;
}

void war_step_entity(const War* w, int i) {
    if (!w->used[i]) return;
    const int env = i / w->entities, slot = i - env * w->entities;
    const WarClass* c = war_class(w->cls[i]);
    const uint8_t caps = war_capabilities(w, i);
    w->caps[i] = caps;
    if (w->suppression[i]) w->suppression[i]--;
    const int airborne = c->mover == WAR_FLY && w->posture[i] != WAR_WRECK;
    const float x = w->x[i], y = w->y[i], z = w->z[i];
    float nx = x, ny = y, v = 0.0f;
    if (airborne && (!(caps & WAR_CAN_MOVE) || w->fuel[i] <= 0.0f)) {
        w->posture[i] = WAR_FALLING;                                      /* a placeholder descent until the flight models */
        const float floor = -viper_ground_height(&w->world, x, y);
        w->z[i] = fminf(z + 25.0f * WAR_DT, floor);
        if (w->z[i] >= floor) w->posture[i] = WAR_WRECK;
    } else if (!(caps & WAR_DESTROYED) && w->posture[i] != WAR_WRECK) {
        v = war_move(w, env, i, c, caps, &nx, &ny);
        w->x[i] = nx; w->y[i] = ny;
        if (c->mover == WAR_FLY) {
            const float want = -(viper_ground_height(&w->world, nx, ny) + c->height);
            const float rate = (c->family == WAR_FAM_ROTORCRAFT ? 12.0f : 60.0f) * WAR_DT;
            w->z[i] = z + vclampf(want - z, -rate, rate);
        } else if (c->mover != WAR_SAIL && v > 0.0f) w->z[i] = -viper_ground_height(&w->world, nx, ny);
        if (v > 0.0f || c->mover == WAR_FLY) w->fuel[i] = fmaxf(w->fuel[i] - WAR_DT, 0.0f);
    } else w->posture[i] = WAR_WRECK;
    w->vx[i] = (w->x[i] - x) / WAR_DT; w->vy[i] = (w->y[i] - y) / WAR_DT; w->vz[i] = (w->z[i] - z) / WAR_DT;
    if (v > 0.0f) w->heading[i] = atan2f(w->y[i] - y, w->x[i] - x);

    /* the signature: what sensors will read (B2) */
    int burning = 0;
    for (int k = 0; k < WAR_COMPONENTS; k++) burning |= w->status[i * WAR_COMPONENTS + k] & WAR_ST_FIRE;
    const int wreck = (caps & WAR_DESTROYED) || w->posture[i] == WAR_WRECK;
    const int moving = v > 0.0f;
    w->sig_rcs[i] = c->rcs;
    w->sig_ir[i] = (wreck ? 0.2f * c->ir : c->ir * (moving ? 1.0f : 0.6f)) + (burning ? 4.0f * c->ir : 0.0f);
    w->sig_visual[i] = c->visual * (w->posture[i] == WAR_DUG_IN ? 0.4f : 1.0f);
    w->sig_acoustic[i] = wreck ? 0.0f : (moving || c->mover == WAR_FLY ? c->acoustic : c->acoustic - 25.0f);
    int emit = 0;
    if (!wreck) {
        if (caps & WAR_CAN_SEE) emit |= c->emits & (WAR_EMIT_SEARCH | WAR_EMIT_TRACK | WAR_EMIT_JAM);
        if (caps & WAR_CAN_TALK) emit |= c->emits & WAR_EMIT_RADIO;
    }
    w->emit[i] = (uint8_t)emit;

    /* cover and concealment from the ground, refreshed every fifth tick, a fifth of the units each tick */
    if (c->mover == WAR_FLY) { w->cover[i] = 0; w->concealment[i] = 255; }
    else if (w->tick[env] % 5u == (uint32_t)slot % 5u) {
        float cover = viper_view_cover(&w->map, w->x[i], w->y[i]).cover;
        if (w->posture[i] == WAR_DUG_IN && cover < 0.6f) cover = 0.6f;
        w->cover[i] = (uint8_t)(cover * 255.0f + 0.5f);
        w->concealment[i] = (uint8_t)(viper_view_seen(&w->map, w->x[i], w->y[i], VIPER_BAND_OPTICAL) * 255.0f + 0.5f);
    }
}

/* ---- munitions: ballistic flight to the ground (guidance and effects are B3) ---- */
void war_step_munition(const War* w, int k) {
    if (!w->m_active[k]) return;
    const int env = k / w->cfg.munitions;
    const int wc = env * WAR_WIND_N * WAR_WIND_N + war_wind_cell(w, w->m_x[k], w->m_y[k]);
    w->m_vz[k] += VIPER_G0 * WAR_DT;
    w->m_vx[k] += (w->wind_x[wc] - w->m_vx[k]) * 0.002f; w->m_vy[k] += (w->wind_y[wc] - w->m_vy[k]) * 0.002f;
    w->m_x[k] += w->m_vx[k] * WAR_DT; w->m_y[k] += w->m_vy[k] * WAR_DT; w->m_z[k] += w->m_vz[k] * WAR_DT;
    w->m_age[k] += WAR_DT;
    if (-w->m_z[k] <= viper_ground_height(&w->world, w->m_x[k], w->m_y[k]) || w->m_age[k] > 180.0f) w->m_active[k] = 0;
}

/* ---- the grid: each environment keeps its units listed in order of 1 km cell (then slot).  Units rarely change cell from one
 * tick to the next, so an insertion sort of last tick's order costs little more than one pass.  cell_of is the cell plus
 * one, 0 for a slot that is not listed. ---- */
static int war_grid_index(const War* w, float v, float origin) {
    const int i = (int)floorf((v - origin) / WAR_GRID_M);
    return i < 0 ? 0 : (i >= w->grid_n ? w->grid_n - 1 : i);
}

void war_step_grid(const War* w, int env) {
    const int E = w->entities;
    uint16_t* item = w->cell_item + (size_t)env * E;
    uint16_t* of = w->cell_of + (size_t)env * E;
    int n = 0;
    for (int k = 0; k < w->grid_count[env]; k++) {                   /* last tick's order, without the units that are gone */
        const int s = item[k];
        if (w->used[env * E + s]) item[n++] = (uint16_t)s; else of[s] = 0;
    }
    for (int s = 0; s < E; s++) {
        const int i = env * E + s;
        if (!w->used[i]) continue;
        if (!of[s]) item[n++] = (uint16_t)s;                          /* new this tick */
        of[s] = (uint16_t)(war_grid_index(w, w->x[i], w->grid_x0) * w->grid_n + war_grid_index(w, w->y[i], w->grid_y0) + 1);
    }
    for (int k = 1; k < n; k++) {
        const uint16_t s = item[k];
        const uint32_t key = (uint32_t)of[s] << 16 | s;
        int j = k - 1;
        while (j >= 0 && ((uint32_t)of[item[j]] << 16 | item[j]) > key) { item[j + 1] = item[j]; j--; }
        item[j + 1] = s;
    }
    w->grid_count[env] = (uint16_t)n;
}

int war_query(const War* w, int env, float x, float y, float radius, int* out, int max) {
    const int E = w->entities, count = w->grid_count[env];
    const uint16_t* item = w->cell_item + (size_t)env * E;
    const uint16_t* of = w->cell_of + (size_t)env * E;
    const int i0 = war_grid_index(w, x - radius, w->grid_x0), i1 = war_grid_index(w, x + radius, w->grid_x0);
    const int j0 = war_grid_index(w, y - radius, w->grid_y0), j1 = war_grid_index(w, y + radius, w->grid_y0);
    int n = 0;
    for (int a = i0; a <= i1; a++) {                                 /* one run of the list for each row of cells */
        const int first = a * w->grid_n + j0 + 1, last = a * w->grid_n + j1 + 1;
        int lo = 0, hi = count;
        while (lo < hi) { const int mid = (lo + hi) / 2; if (of[item[mid]] < first) lo = mid + 1; else hi = mid; }
        for (int k = lo; k < count && of[item[k]] <= last; k++) {
            const int i = env * E + item[k];
            const float dx = w->x[i] - x, dy = w->y[i] - y;
            if (dx * dx + dy * dy > radius * radius) continue;
            if (n < max) out[n] = item[k];
            n++;
        }
    }
    return n;
}

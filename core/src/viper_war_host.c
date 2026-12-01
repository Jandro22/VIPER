/* viper_war_host.c - building the war environment's state on the host (viper_war.h): layout, creation, spawning, world
 * edits, a mixed starting force, and the CPU tick.  Host code only; a GPU library includes it to make its starting state. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_vmap.h"
#include "viper_war.h"

void war_config_train(WarConfig* c, int envs) {
    memset(c, 0, sizeof *c);
    c->envs = envs;
    c->cap[WAR_POOL_AIR] = 32; c->cap[WAR_POOL_GROUND] = 192; c->cap[WAR_POOL_STATIC] = 64; c->cap[WAR_POOL_NAVAL] = 16;
    c->munitions = 256; c->tracks = 192; c->cues = 64; c->smoke = 32; c->fires = 32; c->craters = 64; c->obstructions = 32;
}

void war_config_theater(WarConfig* c, int envs) {
    memset(c, 0, sizeof *c);
    c->envs = envs;
    c->cap[WAR_POOL_AIR] = 128; c->cap[WAR_POOL_GROUND] = 1024; c->cap[WAR_POOL_STATIC] = 256; c->cap[WAR_POOL_NAVAL] = 64;
    c->munitions = 1024; c->tracks = 512; c->cues = 256; c->smoke = 128; c->fires = 128; c->craters = 256; c->obstructions = 128;
}

size_t war_bind(War* w, void* block) {
    const WarConfig* c = &w->cfg;
    const size_t envs = (size_t)c->envs;
    const size_t ENT = (size_t)w->entities, COMP = ENT * WAR_COMPONENTS, MUN = (size_t)c->munitions, TRK = 2u * (size_t)c->tracks,
                 CUE = (size_t)c->cues, ENV = 1, WIND = WAR_WIND_N * WAR_WIND_N, BRIDGE = VIPER_MAX_BRIDGES / 32, SMOKE = (size_t)c->smoke,
                 FIRE = (size_t)c->fires, CRATER = (size_t)c->craters, OBST = (size_t)c->obstructions;
    size_t at = 0;
#define WAR_PLACE(type, name, per) \
    w->name = block ? (type*)((unsigned char*)block + at) : 0; at += (envs * (per) * sizeof(type) + 63u) & ~(size_t)63u;
    WAR_FIELDS(WAR_PLACE)
#undef WAR_PLACE
    w->block = block; w->bytes = at;
    return at;
}

int war_create(War* w, const WarConfig* c, const ViperTacView* map) {
    memset(w, 0, sizeof *w);
    int entities = 0;
    for (int p = 0; p < WAR_POOLS; p++) { if (c->cap[p] < 0) return 0; w->pool_first[p] = entities; entities += c->cap[p]; }
    if (!map || c->envs < 1 || entities < 1 || entities > 4095 || c->munitions < 1 || c->smoke < 0) return 0;
    w->cfg = *c; w->entities = entities; w->map = *map;
    const float extent = (float)(map->n - 1) * map->cell;
    w->grid_n = (int)(extent / WAR_GRID_M) + 1; w->grid_x0 = map->x0; w->grid_y0 = map->y0;
    w->world.preset.density_mult = 1.0f; w->world.hm_scale = 1.0f;       /* only the terrain is read until the flight models */
    viper_world_use_real(&w->world);
    const size_t bytes = war_bind(w, 0);
    void* block = calloc(1, bytes);
    if (!block) return 0;
    war_bind(w, block);
    for (int env = 0; env < c->envs; env++) war_reset_env(w, env, 1u + (uint32_t)env);
    return 1;
}

void war_destroy(War* w) { free(w->block); memset(w, 0, sizeof *w); }

void war_reset_env(War* w, int env, uint32_t seed) {
    const WarConfig* c = &w->cfg;
    const size_t ENT = (size_t)w->entities, COMP = ENT * WAR_COMPONENTS, MUN = (size_t)c->munitions, TRK = 2u * (size_t)c->tracks,
                 CUE = (size_t)c->cues, ENV = 1, WIND = WAR_WIND_N * WAR_WIND_N, BRIDGE = VIPER_MAX_BRIDGES / 32, SMOKE = (size_t)c->smoke,
                 FIRE = (size_t)c->fires, CRATER = (size_t)c->craters, OBST = (size_t)c->obstructions;
    /* generations survive a reset, so a handle from the last episode never matches a unit of the next */
    uint16_t* gen = w->gen + (size_t)env * ENT;
    for (size_t s = 0; s < ENT; s++) if (w->used[(size_t)env * ENT + s]) gen[s] = (uint16_t)((gen[s] + 1u) & 16383u);
#define WAR_CLEAR(type, name, per) \
    if ((const void*)w->name != (const void*)w->gen) memset(w->name + (size_t)env * (per), 0, (per) * sizeof(type));
    WAR_FIELDS(WAR_CLEAR)
#undef WAR_CLEAR
    for (size_t k = 0; k < TRK; k++) w->t_subject[(size_t)env * TRK + k] = WAR_NONE;
    w->seed[env] = seed ? seed : 1u;
    w->cloud_base[env] = 1500.0f; w->cloud_top[env] = 2500.0f; w->visibility[env] = 30000.0f; w->daylight[env] = 1.0f;
    uint32_t s = w->seed[env] * 2654435761u + 1u;
    for (size_t k = 0; k < WIND; k++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        w->wind_x[(size_t)env * WIND + k] = (float)(s % 1000u) * 0.008f - 4.0f;
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        w->wind_y[(size_t)env * WIND + k] = (float)(s % 1000u) * 0.008f - 4.0f;
    }
}

uint32_t war_spawn(War* w, int env, int cls, int side, float x, float y, float heading) {
    if (env < 0 || env >= w->cfg.envs || cls < 0 || cls >= WAR_CLASSES) return WAR_NONE;
    const WarClass* c = war_class(cls);
    const int first = w->pool_first[c->pool];
    for (int s = first; s < first + w->cfg.cap[c->pool]; s++) {
        const int i = env * w->entities + s;
        if (w->used[i]) continue;
        w->used[i] = 1; w->cls[i] = (uint8_t)cls; w->side[i] = (uint8_t)side;
        w->x[i] = x; w->y[i] = y; w->heading[i] = heading;
        const float ground = viper_ground_height(&w->world, x, y);
        w->z[i] = -(ground + (c->mover == WAR_FLY ? c->height : 0.0f));
        w->vx[i] = w->vy[i] = w->vz[i] = 0.0f;
        w->goal_x[i] = x; w->goal_y[i] = y; w->order[i] = WAR_HOLD; w->posture[i] = WAR_HALTED;
        w->suppression[i] = 0; w->cohesion[i] = 255; w->fuel[i] = c->fuel_s; w->ammo[i] = c->ammo;
        for (int k = 0; k < WAR_COMPONENTS; k++) { w->integrity[i * WAR_COMPONENTS + k] = 255; w->status[i * WAR_COMPONENTS + k] = 0; }
        w->caps[i] = war_capabilities(w, i);
        w->sig_rcs[i] = c->rcs; w->sig_ir[i] = 0.6f * c->ir; w->sig_visual[i] = c->visual; w->sig_acoustic[i] = c->acoustic;
        w->emit[i] = c->emits; w->cover[i] = 0; w->concealment[i] = 255;
        if (c->mover != WAR_FLY) {
            w->cover[i] = (uint8_t)(viper_view_cover(&w->map, x, y).cover * 255.0f + 0.5f);
            w->concealment[i] = (uint8_t)(viper_view_seen(&w->map, x, y, VIPER_BAND_OPTICAL) * 255.0f + 0.5f);
        }
        return war_handle(c->domain, side, s, w->gen[i]);
    }
    return WAR_NONE;
}

int war_remove(War* w, int env, uint32_t handle) {
    const int s = war_resolve(w, env, handle);
    if (s < 0) return 0;
    const int i = env * w->entities + s;
    w->used[i] = 0; w->caps[i] = 0; w->emit[i] = 0;
    w->gen[i] = (uint16_t)((w->gen[i] + 1u) & 16383u);
    return 1;
}

void war_order_move(War* w, int env, int slot, float x, float y) {
    if (env < 0 || env >= w->cfg.envs || slot < 0 || slot >= w->entities) return;
    const int i = env * w->entities + slot;
    if (!w->used[i]) return;
    w->goal_x[i] = x; w->goal_y[i] = y; w->order[i] = WAR_MOVE;
}

void war_bridge(War* w, int env, int bridge, int destroyed) {
    viper_bridge_set((ViperBridges*)(w->bridges_down + (size_t)env * (VIPER_MAX_BRIDGES / 32)), bridge, destroyed);
}

#define WAR_FREE_SLOT(free_, count) \
    int k = -1; for (int j_ = 0; j_ < (count); j_++) { const int a = env * (count) + j_; if (free_) { k = j_; break; } } \
    if (k < 0) return -1; const int a = env * (count) + k

int war_add_smoke(War* w, int env, float x, float y, float radius, float life_s) {
    WAR_FREE_SLOT(w->smoke_life[a] <= 0.0f, w->cfg.smoke);
    w->smoke_x[a] = x; w->smoke_y[a] = y; w->smoke_r[a] = radius; w->smoke_age[a] = 0.0f; w->smoke_life[a] = life_s;
    return k;
}
int war_add_fire(War* w, int env, float x, float y, float radius, float life_s) {
    WAR_FREE_SLOT(w->fire_life[a] <= 0.0f, w->cfg.fires);
    w->fire_x[a] = x; w->fire_y[a] = y; w->fire_r[a] = radius; w->fire_life[a] = life_s;
    return k;
}
int war_add_crater(War* w, int env, float x, float y, float radius, int on_runway) {
    WAR_FREE_SLOT(w->crater_r[a] <= 0.0f, w->cfg.craters);
    w->crater_x[a] = x; w->crater_y[a] = y; w->crater_r[a] = radius; w->crater_runway[a] = (uint8_t)on_runway;
    return k;
}
int war_add_obstruction(War* w, int env, float x, float y, float radius, uint32_t what) {
    WAR_FREE_SLOT(w->obst_r[a] <= 0.0f, w->cfg.obstructions);
    w->obst_x[a] = x; w->obst_y[a] = y; w->obst_r[a] = radius; w->obst_what[a] = what;
    return k;
}
int war_add_cue(War* w, int env, int type, int side, uint32_t from, uint32_t subject, float x, float y, float life_s) {
    WAR_FREE_SLOT(!w->c_active[a], w->cfg.cues);
    w->c_active[a] = 1; w->c_type[a] = (uint8_t)type; w->c_side[a] = (uint8_t)side; w->c_from[a] = from; w->c_subject[a] = subject;
    w->c_x[a] = x; w->c_y[a] = y; w->c_expires[a] = w->time_s[env] + life_s;
    return k;
}
int war_add_munition(War* w, int env, int type, int side, float x, float y, float z, float vx, float vy, float vz, uint32_t owner) {
    WAR_FREE_SLOT(!w->m_active[a], w->cfg.munitions);
    w->m_active[a] = 1; w->m_type[a] = (uint8_t)type; w->m_side[a] = (uint8_t)side; w->m_x[a] = x; w->m_y[a] = y; w->m_z[a] = z;
    w->m_vx[a] = vx; w->m_vy[a] = vy; w->m_vz[a] = vz; w->m_age[a] = 0.0f; w->m_owner[a] = owner; w->m_target[a] = WAR_NONE;
    return k;
}

/* ------------------------------------------------------------------ a starting force */
static uint32_t war_next(uint32_t* s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
static float war_between(uint32_t* s, float lo, float hi) { return lo + (hi - lo) * (float)(war_next(s) >> 8) * (1.0f / 16777216.0f); }

static int war_sea(const War* w, float x, float y) {
    const long c = viper_view_cell(&w->map, x, y);
    return c < 0 || (w->map.surface[c] & 15) == VMAP_WATER;
}

void war_populate(War* w, int env, uint32_t seed, int units) {
    war_reset_env(w, env, seed);
    const ViperVmap* m = viper_vmap();
    if (!m || !m->node_count || !m->site_count) return;
    uint32_t s = seed * 747796405u + 2891336453u; if (!s) s = 1u;
    /* shares of the force by pool: air 12 %, ground 70 %, static 12 %, naval 6 % */
    int want[WAR_POOLS] = { units * 12 / 100, 0, units * 12 / 100, units * 6 / 100 };
    want[WAR_POOL_GROUND] = units - want[WAR_POOL_AIR] - want[WAR_POOL_STATIC] - want[WAR_POOL_NAVAL];
    for (int pool = 0; pool < WAR_POOLS; pool++) {
        int classes[WAR_CLASSES], n = 0;
        for (int k = 0; k < WAR_CLASSES; k++) if (war_class(k)->pool == pool) classes[n++] = k;
        const int count = want[pool] < w->cfg.cap[pool] ? want[pool] : w->cfg.cap[pool];
        for (int u = 0; u < count && n; u++) {
            const int cls = classes[u % n], side = u & 1;
            const WarClass* c = war_class(cls);
            float x = 0.0f, y = 0.0f, gx = 0.0f, gy = 0.0f;
            const float half = 0.5f * (float)(w->map.n - 1) * w->map.cell;
            if (pool == WAR_POOL_AIR) {
                x = war_between(&s, -half, half); y = war_between(&s, -half, half);
                gx = war_between(&s, -half, half); gy = war_between(&s, -half, half);
            } else if (pool == WAR_POOL_GROUND) {
                for (int tries = 0; tries < 40; tries++) {                    /* beside a road, on ground it can move on */
                    const VMapNode* q = &m->nodes[war_next(&s) % m->node_count];
                    x = m->x0 + q->x + war_between(&s, -150.0f, 150.0f); y = m->y0 + q->y + war_between(&s, -150.0f, 150.0f);
                    if (viper_view_cell_speed(&w->map, 0, viper_view_cell(&w->map, x, y), c->mover) > 0.0f) break;
                    x = m->x0 + q->x; y = m->y0 + q->y;
                }
                gx = x + war_between(&s, -1500.0f, 1500.0f); gy = y + war_between(&s, -1500.0f, 1500.0f);
            } else if (pool == WAR_POOL_STATIC) {
                const VMapSite* site = &m->sites[war_next(&s) % m->site_count];
                if (cls == WAR_AIRFIELD) { const VMapSite* a = viper_site(m, VMAP_SITE_AIRFIELD, 0); if (a) site = a; }
                x = m->x0 + site->x + war_between(&s, -200.0f, 200.0f); y = m->y0 + site->y + war_between(&s, -200.0f, 200.0f);
                gx = x; gy = y;
            } else {
                int ports = 0;
                for (size_t k = 0; k < m->site_count; k++) ports += m->sites[k].kind == VMAP_SITE_PORT;
                int pick = ports ? (int)(war_next(&s) % (uint32_t)ports) : 0;
                const VMapSite* port = &m->sites[0];
                for (size_t k = 0; k < m->site_count; k++)
                    if (m->sites[k].kind == VMAP_SITE_PORT && pick-- == 0) { port = &m->sites[k]; break; }
                const float px = m->x0 + port->x, py = m->y0 + port->y;
                for (int tries = 0; tries < 200; tries++) {
                    x = px + war_between(&s, -5000.0f, 5000.0f); y = py + war_between(&s, -5000.0f, 5000.0f);
                    if (war_sea(w, x, y)) break;
                }
                for (int tries = 0; tries < 200; tries++) {
                    gx = x + war_between(&s, -2000.0f, 2000.0f); gy = y + war_between(&s, -2000.0f, 2000.0f);
                    if (war_sea(w, gx, gy)) break;
                }
            }
            const uint32_t h = war_spawn(w, env, cls, side, x, y, war_between(&s, -3.14159f, 3.14159f));
            if (h != WAR_NONE && c->mover != WAR_FIXED) war_order_move(w, env, war_resolve(w, env, h), gx, gy);
        }
    }
    war_step_grid(w, env);
}

void war_step(War* w) {
    for (int env = 0; env < w->cfg.envs; env++) war_step_world(w, env);
    for (int i = 0; i < w->cfg.envs * w->entities; i++) war_step_entity(w, i);
    for (int k = 0; k < w->cfg.envs * w->cfg.munitions; k++) war_step_munition(w, k);
    for (int env = 0; env < w->cfg.envs; env++) war_step_grid(w, env);
}

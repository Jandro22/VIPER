/* viper_helo_env.c - see viper_helo_env.h.  Compiled for the CPU and, through gen_device_src.py, for CUDA. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_rf.h"
#include "viper_helo_env.h"
#if !defined(__CUDACC__)
#include "viper_nn.h"
#endif

#define HE_PI 3.14159265f
#define HE_DEG 0.017453293f
#define HE_SUB 4                 /* helicopter and missile sub-steps per decision */

static uint32_t he_rnd(ViperHeloEnv* e) {
    uint32_t x = e->rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; e->rng = x ? x : 0x9E3779B9u; return e->rng;
}
static float he_rndf(ViperHeloEnv* e, float lo, float hi) { return lo + (hi - lo) * ((he_rnd(e) >> 8) * (1.0f / 16777216.0f)); }
static float he_wrap(float a) {
    while (a > HE_PI) a -= 2.0f * HE_PI;
    while (a < -HE_PI) a += 2.0f * HE_PI;
    return a;
}
static float he_clip(float x) { return vclampf(x, -1.0f, 1.0f); }
static float he_flat(Vec3 a, Vec3 b) { const float x = a.x - b.x, y = a.y - b.y; return sqrtf(x * x + y * y); }
static Vec3 he_up(Vec3 p, float m) { p.z -= m; return p; }
static Vec3 he_on_ground(const ViperHeloEnv* e, float x, float y, float height) {
    return v3(x, y, -(viper_ground_height(&e->world, x, y) + height));
}

/* open ground: land that is neither forest nor town nor water (any point on flat ground) */
static int he_open(const ViperHeloEnv* e, float x, float y) {
    if (!e->island) return 1;
    return viper_real_is_land(&e->world, x, y) && viper_helo_canopy(&e->world, x, y) == 0.0f &&
           viper_ground_height(&e->world, x, y) > 1.0f;
}
static void he_find_open(ViperHeloEnv* e, float cx, float cy, float lo, float hi, float* x, float* y) {
    for (int k = 0; k < 64; k++) {
        const float a = he_rndf(e, 0.0f, 2.0f * HE_PI), r = he_rndf(e, lo, hi);
        *x = cx + r * cosf(a); *y = cy + r * sinf(a);
        if (he_open(e, *x, *y)) return;
    }
}

static Vec3 he_sensor(const ViperHeloEnv* e) { return he_up(e->heli.rb.pos, 1.0f); }
static Vec3 he_hub(const ViperHeloEnv* e) { return he_up(e->heli.rb.pos, e->params.hub_height); }
static float he_yaw(const ViperHeloEnv* e) { float r, p, y; qto_euler(e->heli.rb.q, &r, &p, &y); return y; }

/* the helicopter's own line of sight to a point 2 m above a ground position */
static int he_sees(const ViperHeloEnv* e, Vec3 at) { return viper_helo_sight(&e->world, he_sensor(e), he_up(at, 2.0f)); }

/* the ground unit behind a target slot: 0 if there is none; known: its position is available to the crew */
static int he_unit(const ViperHeloEnv* e, int slot, Vec3* pos, int* known) {
    if (slot >= VIPER_HELO_SLOT_ARMOUR && slot < VIPER_HELO_SLOT_ARMOUR + HELO_ARMOUR) {
        const HeloUnit* u = &e->armour[slot - VIPER_HELO_SLOT_ARMOUR];
        *pos = u->pos; *known = 1; return u->alive;
    }
    if (slot >= VIPER_HELO_SLOT_SHORAD && slot < VIPER_HELO_SLOT_SHORAD + HELO_SHORADS) {
        const HeloTeam* t = &e->team[slot - VIPER_HELO_SLOT_SHORAD];
        *pos = t->pos; *known = t->known; return t->alive;
    }
    if (slot == VIPER_HELO_SLOT_RADAR) { *pos = e->radar.pos; *known = e->radar.known; return e->radar.alive; }
    return 0;
}

static int he_in_flight(const ViperHeloEnv* e, int target) {
    int n = 0;
    for (int k = 0; k < HELO_MISSILES; k++)
        if (e->shot[k].active && e->shot[k].kind == HELO_ATGM && (target < 0 || (e->shot[k].target == target && !e->shot[k].lost))) n++;
    return n;
}

static int he_can_fire(const ViperHeloEnv* e, int slot) {
    Vec3 p; int known;
    if (e->heli.crashed || !e->atgm_left || e->fire_cool > 0.0f || he_in_flight(e, -1) >= 2) return 0;
    if (!he_unit(e, slot, &p, &known) || !known) return 0;
    const Vec3 d = v3sub(p, e->heli.rb.pos);
    const float r = v3len(d);
    return r >= HELO_ATGM_MIN_M && r <= HELO_ATGM_MAX_M && fabsf(he_wrap(atan2f(d.y, d.x) - he_yaw(e))) <= 45.0f * HE_DEG;
}

/* ------------------------------------------------------------------ observation */
static void he_entity(const ViperHeloEnv* e, float* f, int type, Vec3 pos, Vec3 vel, float yaw) {
    const Vec3 d = v3sub(pos, e->heli.rb.pos);
    const float r = v3len(d) + 1.0f, flat = sqrtf(d.x * d.x + d.y * d.y), brg = he_wrap(atan2f(d.y, d.x) - yaw);
    f[0] = 1.0f; f[1 + type] = 1.0f;
    f[9] = he_clip(r / 10000.0f); f[10] = sinf(brg); f[11] = cosf(brg); f[12] = he_clip(atan2f(-d.z, flat) * 0.63662f);
    f[13] = he_clip(-d.z / 500.0f); f[16] = he_clip(-v3dot(v3sub(vel, e->heli.rb.vel), d) / r / 500.0f); f[17] = 1.0f;
}

static void he_patch(ViperHeloEnv* e) {
    Vec3 emit[HELO_SHORADS + 1]; int n = 0;
    for (int k = 0; k < HELO_SHORADS; k++) if (e->team[k].alive && e->team[k].known) emit[n++] = he_up(e->team[k].pos, 3.0f);
    if (e->radar.alive && e->radar.known) emit[n++] = he_up(e->radar.pos, 10.0f);
    viper_helo_patch(&e->world, &e->heli, &e->params, emit, n, 150.0f, e->patch);
}

void viper_helo_env_write_obs(ViperHeloEnv* e) {
    float* o = e->observations;
    unsigned char* m = e->masks;
    memset(o, 0, sizeof(float) * VIPER_HELO_OBS_DIM);
    memset(m, 0, VIPER_HELO_MASK_DIM);
    const ViperHelo* h = &e->heli;
    float roll, pitch, yaw; qto_euler(h->rb.q, &roll, &pitch, &yaw);
    const float u = h->rb.vel.x * cosf(yaw) + h->rb.vel.y * sinf(yaw), s = -h->rb.vel.x * sinf(yaw) + h->rb.vel.y * cosf(yaw);
    const float agl = viper_helo_agl(h, &e->params, &e->world), canopy = viper_helo_canopy(&e->world, h->rb.pos.x, h->rb.pos.y);
    o[0] = he_clip(agl / 200.0f); o[1] = he_clip((agl - canopy) / 100.0f); o[2] = u / 75.0f; o[3] = s / 15.0f;
    o[4] = he_clip(-h->rb.vel.z / 12.0f); o[5] = sinf(yaw); o[6] = cosf(yaw); o[7] = he_clip(pitch); o[8] = he_clip(roll);
    o[9] = h->power / e->params.power_max; o[10] = h->collective / e->params.collective_max; o[11] = e->atgm_left / (float)HELO_ATGMS;
    o[12] = he_in_flight(e, -1) / 2.0f; o[15] = he_clip(e->time_s / HELO_TIME_S); o[16] = he_clip(canopy / 30.0f);
    o[18] = he_clip(e->radar_warn / 2.0f);
    const Vec3 to = v3sub(e->objective, h->rb.pos);
    const float obrg = he_wrap(atan2f(to.y, to.x) - yaw);
    o[21] = sinf(obrg); o[22] = cosf(obrg); o[23] = he_clip(sqrtf(to.x * to.x + to.y * to.y) / 10000.0f);
    int armour = 0; for (int k = 0; k < HELO_ARMOUR; k++) armour += e->armour[k].alive;
    o[24] = armour / (float)HELO_ARMOUR;
    o[26] = e->last_act[HA_FWD] / 6.0f; o[27] = e->last_act[HA_LAT] / 4.0f; o[28] = e->last_act[HA_ALT] / 6.0f;
    o[29] = e->last_act[HA_TURN] / 8.0f; o[30] = h->crashed ? 0.0f : 1.0f; o[31] = (float)he_sees(e, e->objective);

    m[VIPER_HELO_VM_TGT + VIPER_NONE_SLOT] = 1;
    for (int t = 0; t < VIPER_HELO_N_TGT; t++) m[VIPER_HELO_VM_FIRE + t * VIPER_HELO_N_FIRE] = 1;
    float* ent = o + VIPER_HELO_OWN_DIM;
    for (int slot = 0; slot <= VIPER_HELO_SLOT_RADAR; slot++) {
        Vec3 p; int known;
        if (!he_unit(e, slot, &p, &known)) continue;
        if (!known && !(slot == VIPER_HELO_SLOT_RADAR && e->radar_warn > 0.0f)) continue;
        float* f = ent + slot * VIPER_HELO_ENT_DIM;
        const int type = slot < VIPER_HELO_SLOT_SHORAD ? HT_ARMOUR : (slot < VIPER_HELO_SLOT_RADAR ? HT_SHORAD : HT_RADAR);
        he_entity(e, f, type, p, v3(0, 0, 0), yaw);
        if (!known) { f[9] = 0.0f; f[12] = 0.0f; f[13] = 0.0f; f[16] = 0.0f; f[22] = 1.0f; f[23] = 1.0f; continue; }   /* bearing only */
        const float r = v3len(v3sub(p, h->rb.pos));
        f[14] = (float)he_sees(e, p);
        f[18] = r >= HELO_ATGM_MIN_M && r <= HELO_ATGM_MAX_M ? 1.0f : 0.0f;
        f[20] = he_in_flight(e, slot) / 2.0f; f[19] = f[20] > 0.0f ? 1.0f : 0.0f;
        f[23] = slot == VIPER_HELO_SLOT_RADAR && e->radar_warn > 0.0f ? 1.0f : 0.0f;
        m[VIPER_HELO_VM_TGT + slot] = 1;
        if (he_can_fire(e, slot)) m[VIPER_HELO_VM_FIRE + slot * VIPER_HELO_N_FIRE + 1] = 1;
        if (f[19] > 0.0f) { o[13] = f[14]; o[14] = r < HELO_ATGM_TERMINAL_M + 1000.0f ? 1.0f : o[14]; }
    }
    int mine = 0, inbound = 0;
    for (int k = 0; k < HELO_MISSILES; k++) {
        const HeloShot* x = &e->shot[k];
        if (!x->active) continue;
        if (x->kind == HELO_ATGM && mine < 2) {
            float* f = ent + (VIPER_HELO_SLOT_MINE + mine++) * VIPER_HELO_ENT_DIM;
            he_entity(e, f, HT_MINE, x->pos, x->vel, yaw);
            Vec3 p; int known;
            if (x->target >= 0 && !x->lost && he_unit(e, x->target, &p, &known)) {
                f[19] = 1.0f; f[21] = he_clip(v3len(v3sub(p, x->pos)) / fmaxf(v3len(x->vel), 100.0f) / 30.0f);
            }
        } else if (x->kind == HELO_IR && !x->lost && inbound < 2) {                  /* the missile-approach warner */
            float* f = ent + (VIPER_HELO_SLOT_INBOUND + inbound++) * VIPER_HELO_ENT_DIM;
            he_entity(e, f, HT_INBOUND, x->pos, x->vel, yaw);
            const float tti = v3len(v3sub(h->rb.pos, x->pos)) / fmaxf(v3len(x->vel), 100.0f);
            f[21] = he_clip(tti / 30.0f);
            o[19] = 1.0f; o[20] = o[20] > 0.0f ? fminf(o[20], he_clip(tti / 10.0f)) : he_clip(tti / 10.0f);
        }
    }
    memcpy(o + VIPER_HELO_OWN_DIM + VIPER_HELO_SLOTS * VIPER_HELO_ENT_DIM, e->patch, sizeof e->patch);
}

void viper_helo_env_privileged(const ViperHeloEnv* e, float* o) {
    memset(o, 0, sizeof(float) * VIPER_HELO_PRIV_DIM);
    const float yaw = he_yaw(e);
    for (int k = 0; k < HELO_SHORADS; k++) {                                        /* 10 values per team */
        const HeloTeam* t = &e->team[k];
        float* f = o + 10 * k;
        if (!t->alive) continue;
        const Vec3 d = v3sub(t->pos, e->heli.rb.pos);
        const float brg = he_wrap(atan2f(d.y, d.x) - yaw);
        f[0] = 1.0f; f[1] = he_clip(v3len(d) / 10000.0f); f[2] = sinf(brg); f[3] = cosf(brg); f[4] = he_clip(d.z / 500.0f);
        f[5] = t->missiles / 3.0f; f[6] = t->track_s / 6.0f; f[7] = t->cue_s / 10.0f; f[8] = (float)t->tracking; f[9] = t->cool / 8.0f;
    }
    if (e->radar.alive) {
        const Vec3 d = v3sub(e->radar.pos, e->heli.rb.pos);
        const float brg = he_wrap(atan2f(d.y, d.x) - yaw);
        o[30] = 1.0f; o[31] = he_clip(v3len(d) / 10000.0f); o[32] = sinf(brg); o[33] = cosf(brg);
    }
    for (int k = 0; k < HELO_ARMOUR; k++) o[34 + k] = (float)e->armour[k].alive;
    o[38] = e->atgm_left / (float)HELO_ATGMS; o[39] = he_clip(e->time_s / HELO_TIME_S);
}

/* ------------------------------------------------------------------ episode */
void viper_helo_env_reset(ViperHeloEnv* e) {
    memset(e->armour, 0, sizeof e->armour); memset(e->team, 0, sizeof e->team); memset(&e->radar, 0, sizeof e->radar);
    memset(e->shot, 0, sizeof e->shot); memset(&e->now, 0, sizeof e->now); memset(e->last_act, 0, sizeof e->last_act);
    float cx = 0.0f, cy = 0.0f;
    if (e->island) {
        for (int k = 0; k < 64; k++) {
            cx = he_rndf(e, -11000.0f, 11000.0f); cy = he_rndf(e, -8000.0f, 8000.0f);
            if (he_open(e, cx, cy)) break;
        }
    } else { cx = he_rndf(e, -2000.0f, 2000.0f); cy = he_rndf(e, -2000.0f, 2000.0f); }
    e->objective = he_on_ground(e, cx, cy, 1.0f);
    for (int k = 0; k < HELO_ARMOUR; k++) {
        const float x = cx + ((float)k - 1.5f) * 40.0f + he_rndf(e, -8.0f, 8.0f), y = cy + he_rndf(e, -8.0f, 8.0f);
        e->armour[k].pos = he_on_ground(e, x, y, 1.5f); e->armour[k].alive = 1;
    }
    const int teams = e->level <= 0 ? 0 : (e->level == 1 ? 1 : 1 + (int)(he_rnd(e) % (e->level >= 3 ? 3u : 2u)));
    for (int k = 0; k < teams; k++) {
        float x = cx, y = cy; he_find_open(e, cx, cy, 700.0f, 2500.0f, &x, &y);
        e->team[k].pos = he_on_ground(e, x, y, 1.0f); e->team[k].alive = 1; e->team[k].missiles = 3;
    }
    if (e->level >= 2) {
        float x = cx, y = cy; he_find_open(e, cx, cy, 200.0f, 900.0f, &x, &y);
        e->radar.pos = he_on_ground(e, x, y, 1.0f); e->radar.alive = 1;
    }
    float hx = cx, hy = cy;
    { const float a = he_rndf(e, 0.0f, 2.0f * HE_PI), r = he_rndf(e, 9000.0f, 12000.0f); hx = cx + r * cosf(a); hy = cy + r * sinf(a); }
    const float heading = atan2f(cy - hy, cx - hx);
    const float top = viper_ground_height(&e->world, hx, hy) + viper_helo_canopy(&e->world, hx, hy);
    viper_helo_reset(&e->heli, &e->params, &e->world, v3(hx, hy, -(top + 40.0f)), heading, 20.0f);
    e->time_s = 0.0f; e->cmd_heading = heading; e->radar_warn = 0.0f; e->fire_cool = 0.0f; e->atgm_left = HELO_ATGMS;
    e->script_s = 0.0f; e->script_side = (int8_t)(he_rnd(e) & 1u ? 1 : -1);
    e->now.min_range = he_flat(e->heli.rb.pos, e->objective);
    he_patch(e);
    viper_helo_env_write_obs(e);
}

void viper_helo_env_init(ViperHeloEnv* e, uint32_t seed, int level, int island) {
    float* o = e->observations; unsigned char* m = e->masks; int32_t* a = e->actions; float* r = e->rewards;
    unsigned char* t = e->terminals; unsigned char* tr = e->truncations;
    memset(e, 0, sizeof(*e));
    e->observations = o; e->masks = m; e->actions = a; e->rewards = r; e->terminals = t; e->truncations = tr;
    e->level = (uint8_t)level; e->island = (uint8_t)island; e->rng = seed ? seed : 0xC0FFEEu;
    viper_world_default(&e->world);
    e->world.preset.density_mult = 1.0f;
    if (island) viper_world_use_real(&e->world);
    e->rf.flags = VIPER_RF_DIFFRACTION | VIPER_RF_RADAR;
    viper_helo_params_default(&e->params);
    viper_helo_env_reset(e);
}

/* ------------------------------------------------------------------ missiles and defences */
static HeloShot* he_free_shot(ViperHeloEnv* e) {
    for (int k = 0; k < HELO_MISSILES; k++) if (!e->shot[k].active) return &e->shot[k];
    return 0;
}

static void he_launch_atgm(ViperHeloEnv* e, int slot) {
    HeloShot* x = he_free_shot(e);
    Vec3 p; int known;
    if (!x || !he_unit(e, slot, &p, &known)) return;
    memset(x, 0, sizeof(*x));
    const float yaw = he_yaw(e);
    x->active = 1; x->kind = HELO_ATGM; x->target = (int8_t)slot;
    x->lofted = !(he_sees(e, p) && v3len(v3sub(p, e->heli.rb.pos)) <= HELO_ATGM_DIRECT_M);
    x->pos = he_up(e->heli.rb.pos, -0.5f);
    x->vel = v3add(e->heli.rb.vel, v3(60.0f * cosf(yaw), 60.0f * sinf(yaw), x->lofted ? -30.0f : -5.0f));
    e->atgm_left--; e->fire_cool = 3.0f; e->now.fired++;
}

/* closest distance between two points moving linearly over a step (relative positions before and after) */
static float he_closest(Vec3 r0, Vec3 r1) {
    const Vec3 d = v3sub(r1, r0);
    const float dd = v3dot(d, d), u = dd > 1.0e-6f ? vclampf(-v3dot(r0, d) / dd, 0.0f, 1.0f) : 0.0f;
    return v3len(v3add(r0, v3scale(d, u)));
}

static void he_turn(HeloShot* x, Vec3 want, float accel, float dt) {
    const float speed = fmaxf(v3len(x->vel), 1.0f);
    const Vec3 have = v3scale(x->vel, 1.0f / speed);
    Vec3 lat = v3sub(want, v3scale(have, v3dot(want, have)));
    const float l = v3len(lat);
    if (l < 1.0e-5f) return;
    const float angle = acosf(vclampf(v3dot(have, want), -1.0f, 1.0f)), step = fminf(angle, accel / speed * dt);
    Vec3 n = v3add(v3scale(have, cosf(step)), v3scale(lat, sinf(step) / l));
    x->vel = v3scale(n, speed / fmaxf(v3len(n), 1.0e-6f));
}

static void he_destroy(ViperHeloEnv* e, int slot, float* reward) {
    if (slot < VIPER_HELO_SLOT_SHORAD) {
        e->armour[slot - VIPER_HELO_SLOT_ARMOUR].alive = 0; e->now.armour++; *reward += HELO_R_ARMOUR;
        if (e->now.armour == HELO_ARMOUR) *reward += HELO_R_ALL;
    } else {
        if (slot == VIPER_HELO_SLOT_RADAR) e->radar.alive = 0;
        else e->team[slot - VIPER_HELO_SLOT_SHORAD].alive = 0;
        e->now.teams++; *reward += HELO_R_TEAM;
    }
}

static void he_missiles(ViperHeloEnv* e, float dt, const uint8_t* laser, float* reward) {
    for (int k = 0; k < HELO_MISSILES; k++) {
        HeloShot* x = &e->shot[k];
        if (!x->active) continue;
        x->age += dt;
        const Vec3 p0 = x->pos;
        Vec3 aim = x->pos; int have = 0;
        float speed = v3len(x->vel);
        if (x->kind == HELO_ATGM) {
            Vec3 tp; int known;
            if (!x->lost && x->target >= 0 && he_unit(e, x->target, &tp, &known)) {
                const float d = he_flat(x->pos, tp);
                if (d < HELO_ATGM_TERMINAL_M && !laser[k]) { x->blind_s += dt; if (x->blind_s > HELO_ATGM_BLIND_S) x->lost = 1; }
                if (!x->lost) {
                    aim = tp; have = 1;
                    if (d > 1200.0f) aim = he_up(aim, x->lofted ? fminf(320.0f, 0.12f * d) : fminf(60.0f, 0.02f * d));
                }
            }
            if (have) he_turn(x, v3scale(v3sub(aim, x->pos), 1.0f / fmaxf(v3len(v3sub(aim, x->pos)), 1.0f)), 15.0f * VIPER_G0, dt);
            else x->vel.z += VIPER_G0 * dt;
            speed = vclampf(v3len(x->vel) + (x->age < 2.5f ? 150.0f : -8.0f) * dt, 60.0f, 430.0f);
        } else {
            if (!x->lost) {
                aim = e->heli.rb.pos; have = 1;
                const float tgo = v3len(v3sub(aim, x->pos)) / fmaxf(speed, 150.0f);
                aim = v3add(aim, v3scale(e->heli.rb.vel, fminf(tgo, 4.0f)));
                if (x->age > 0.3f) he_turn(x, v3scale(v3sub(aim, x->pos), 1.0f / fmaxf(v3len(v3sub(aim, x->pos)), 1.0f)), 20.0f * VIPER_G0, dt);
            }
            speed = vclampf(v3len(x->vel) + (x->age < 1.5f ? 300.0f : -30.0f) * dt, 60.0f, 600.0f);
        }
        x->vel = v3scale(x->vel, speed / fmaxf(v3len(x->vel), 1.0e-3f));
        x->pos = v3add(x->pos, v3scale(x->vel, dt));
        if (x->kind == HELO_ATGM && !x->lost && x->target >= 0) {
            Vec3 tp; int known;
            if (!he_unit(e, x->target, &tp, &known)) { x->lost = 1; }                    /* already destroyed */
            else if (he_closest(v3sub(p0, tp), v3sub(x->pos, tp)) < 5.0f) {
                x->active = 0;
                if (he_rndf(e, 0.0f, 1.0f) < HELO_ATGM_PK) { e->now.hits++; he_destroy(e, x->target, reward); }
                continue;
            }
        }
        if (x->kind == HELO_IR && !x->lost && !e->heli.crashed) {
            const Vec3 hp = e->heli.rb.pos, prev = v3sub(hp, v3scale(e->heli.rb.vel, dt));
            if (x->age > 0.5f && he_closest(v3sub(p0, prev), v3sub(x->pos, hp)) < 8.0f) {
                x->active = 0;
                if (he_rndf(e, 0.0f, 1.0f) < HELO_SAM_PK) { e->heli.crashed = 1; e->now.end = HELO_END_SHOT; }
                continue;
            }
        }
        const float ground = viper_ground_height(&e->world, x->pos.x, x->pos.y);
        if (-x->pos.z < ground || x->age > (x->kind == HELO_ATGM ? 38.0f : 12.0f)) x->active = 0;
    }
}

/* once a decision: what each missile can still see, what the teams and the radar make of the helicopter, and their fire */
static void he_defences(ViperHeloEnv* e) {
    const float dt = HELO_DECISION_S;
    const ViperHelo* h = &e->heli;
    const int airborne = !h->crashed && !h->on_ground;
    e->radar_warn = fmaxf(e->radar_warn - dt, 0.0f);
    int radar_cue = 0;
    if (e->radar.alive && airborne && (int)(e->time_s / HELO_DECISION_S + 0.5f) % 5 == 0) {        /* one scan a second */
        const Vec3 at = he_up(e->radar.pos, 10.0f);
        ViperHeloLook look;
        viper_helo_radar_look(&e->world, &e->rf, at, HELO_RADAR_R0_M, VIPER_RF_LAMBDA_X, h, &e->params, 0.05f, &look);
        radar_cue = look.body || look.rotor;
        if (v3len(v3sub(h->rb.pos, at)) < 2.0f * HELO_RADAR_R0_M && viper_helo_sight(&e->world, at, he_hub(e))) e->radar_warn = 2.0f;
    }
    if (e->radar.alive && !e->radar.known && v3len(v3sub(e->radar.pos, h->rb.pos)) < 6000.0f && he_sees(e, e->radar.pos)) e->radar.known = 1;
    int exposed = 0;
    for (int k = 0; k < HELO_SHORADS; k++) {
        HeloTeam* t = &e->team[k];
        if (!t->alive) continue;
        t->cool = fmaxf(t->cool - dt, 0.0f); t->cue_s = fmaxf(t->cue_s - dt, 0.0f);
        const Vec3 eye = he_up(t->pos, 2.0f);
        const float r = v3len(v3sub(h->rb.pos, eye));
        if (airborne && r < HELO_HEAR_M * (0.5f + 0.5f * vclampf(h->power / 1.0e6f, 0.0f, 1.2f))) t->cue_s = 10.0f;
        if (radar_cue) t->cue_s = fmaxf(t->cue_s, 4.0f);
        const int in_range = r < (t->cue_s > 0.0f ? HELO_OPTIC_CUED_M : HELO_OPTIC_M);
        const int seen = !h->crashed && in_range && (viper_helo_sight(&e->world, eye, h->rb.pos) || viper_helo_sight(&e->world, eye, he_hub(e)));
        t->tracking = (uint8_t)seen;
        exposed |= seen;
        if (!t->known && r < 6000.0f && he_sees(e, t->pos)) t->known = 1;
        if (seen) t->track_s = fminf(t->track_s + dt, 6.0f);
        else t->track_s = fmaxf(t->track_s - 2.0f * dt, 0.0f);
        if (seen && t->missiles && t->cool <= 0.0f && r > HELO_SAM_MIN_M && r < HELO_SAM_MAX_M &&
            t->track_s >= (t->cue_s > 0.0f ? HELO_TRACK_CUED_S : HELO_TRACK_S) - 1.0e-3f) {
            HeloShot* x = he_free_shot(e);
            if (x) {
                memset(x, 0, sizeof(*x));
                x->active = 1; x->kind = HELO_IR; x->target = -1; x->pos = eye;
                const Vec3 d = v3sub(h->rb.pos, eye);
                x->vel = v3scale(d, 60.0f / fmaxf(v3len(d), 1.0f)); x->vel.z -= 20.0f;
                t->missiles--; t->cool = 8.0f; e->now.seekers++;
                if (he_sees(e, t->pos)) t->known = 1;                          /* the launch gives the team away */
            }
        }
    }
    if (exposed) e->now.exposed_s += dt;
    for (int k = 0; k < HELO_MISSILES; k++) {                                  /* heat seekers need to see the helicopter */
        HeloShot* x = &e->shot[k];
        if (!x->active || x->kind != HELO_IR || x->lost) continue;
        if (!viper_helo_sight(&e->world, x->pos, h->rb.pos) && !viper_helo_sight(&e->world, x->pos, he_hub(e))) {
            x->blind_s += dt; if (x->blind_s > HELO_SAM_BLIND_S) x->lost = 1;
        } else x->blind_s = 0.0f;
    }
}

void viper_helo_env_step(ViperHeloEnv* e) {
    int32_t* a = e->actions;
    const float yaw = he_yaw(e), before = he_flat(e->heli.rb.pos, e->objective);
    float reward = -HELO_R_TIME;
    const int tgt = a[HA_TGT] >= 0 && a[HA_TGT] <= VIPER_HELO_SLOT_RADAR ? a[HA_TGT] : -1;
    Vec3 tp; int known = 0;
    const int have = tgt >= 0 && he_unit(e, tgt, &tp, &known) && known;

    /* the command: speeds, height mode and a heading relative to the pointed target or the present heading */
    const float fwd[VIPER_HELO_N_FWD] = { -5.0f, 0.0f, 8.0f, 15.0f, 25.0f, 40.0f, 60.0f };
    const float lat[VIPER_HELO_N_LAT] = { -10.0f, -4.0f, 0.0f, 4.0f, 10.0f };
    const float turn[VIPER_HELO_N_TURN] = { 0.0f, -15.0f, 15.0f, -45.0f, 45.0f, -90.0f, 90.0f, -150.0f, 150.0f };
    const int fb = a[HA_FWD] < 0 ? 1 : (a[HA_FWD] >= VIPER_HELO_N_FWD ? VIPER_HELO_N_FWD - 1 : a[HA_FWD]);
    const int lb = a[HA_LAT] < 0 ? 2 : (a[HA_LAT] >= VIPER_HELO_N_LAT ? VIPER_HELO_N_LAT - 1 : a[HA_LAT]);
    const int ab = a[HA_ALT] < 0 ? 4 : (a[HA_ALT] >= VIPER_HELO_N_ALT ? VIPER_HELO_N_ALT - 1 : a[HA_ALT]);
    const int tb = a[HA_TURN] < 0 || a[HA_TURN] >= VIPER_HELO_N_TURN ? 0 : a[HA_TURN];
    const float base = have ? atan2f(tp.y - e->heli.rb.pos.y, tp.x - e->heli.rb.pos.x) : yaw;
    e->cmd_heading = he_wrap(base + turn[tb] * HE_DEG);
    if (a[HA_FIRE] == 1 && have && he_can_fire(e, tgt)) { he_launch_atgm(e, tgt); reward -= HELO_R_MISSILE; }
    memcpy(e->last_act, a, sizeof e->last_act);

    const float dt = HELO_DECISION_S / (float)HE_SUB;
    uint8_t laser[HELO_MISSILES] = { 0 };
    for (int k = 0; k < HELO_MISSILES; k++) {                          /* the designator holds each missile's target */
        const HeloShot* x = &e->shot[k];
        Vec3 p; int kn;
        if (!x->active || x->kind != HELO_ATGM || x->lost || x->target < 0 || !he_unit(e, x->target, &p, &kn) || e->heli.crashed) continue;
        const Vec3 d = v3sub(p, e->heli.rb.pos);
        laser[k] = v3len(d) < 9000.0f && fabsf(he_wrap(atan2f(d.y, d.x) - yaw)) < 100.0f * HE_DEG && he_sees(e, p);
    }
    for (int s = 0; s < HE_SUB; s++) {
        ViperHeloCmd c;
        c.forward = fwd[fb]; c.right = lat[lb]; c.heading = e->cmd_heading;
        if (ab < 3) c.climb = viper_helo_noe_climb(&e->heli, &e->params, &e->world, ab == 0 ? 8.0f : (ab == 1 ? 20.0f : 60.0f), 6.0f);
        else c.climb = ab == 3 ? -3.0f : (ab == 4 ? 0.0f : (ab == 5 ? 3.0f : 8.0f));
        const int was = e->heli.crashed;
        viper_helo_step(&e->heli, &e->params, &e->world, &c, dt);
        if (!was && e->heli.crashed && !e->now.end) e->now.end = HELO_END_CRASH;
        he_missiles(e, dt, laser, &reward);
    }
    e->time_s += HELO_DECISION_S;
    e->fire_cool = fmaxf(e->fire_cool - HELO_DECISION_S, 0.0f);
    he_defences(e);

    const float after = he_flat(e->heli.rb.pos, e->objective);
    reward += HELO_R_APPROACH * (fmaxf(before - 6000.0f, 0.0f) - fmaxf(after - 6000.0f, 0.0f)) / 3000.0f;
    e->now.min_range = fminf(e->now.min_range, after);

    int flying = 0;
    for (int k = 0; k < HELO_MISSILES; k++) flying += e->shot[k].active && e->shot[k].kind == HELO_ATGM;
    int term = 0, trunc = 0;
    if (e->heli.crashed) { term = 1; reward -= HELO_R_LOST; }
    else if (e->now.armour == HELO_ARMOUR) { term = 1; e->now.end = HELO_END_SUCCESS; e->now.success = 1; }
    else if (!e->atgm_left && !flying) { term = 1; e->now.end = HELO_END_WINCHESTER; }
    else if (e->time_s >= HELO_TIME_S - 1.0e-3f) { trunc = 1; e->now.end = HELO_END_TIME; }
    e->now.ret += reward; e->now.time_s = e->time_s;
    *e->rewards = reward; *e->terminals = (unsigned char)term; *e->truncations = (unsigned char)trunc;
    if (term || trunc) {
        e->last = e->now; e->episodes++;
        viper_helo_env_reset(e);
        return;
    }
    if ((int)(e->time_s / HELO_DECISION_S + 0.5f) % 5 == 0) he_patch(e);          /* the patch is refreshed once a second */
    viper_helo_env_write_obs(e);
}

/* ------------------------------------------------------------------ scripted baselines */
void viper_helo_env_script(ViperHeloEnv* e, int kind, int32_t* act) {
    const float* o = e->observations;
    const unsigned char* m = e->masks;
    act[HA_TGT] = VIPER_NONE_SLOT; act[HA_FWD] = 1; act[HA_LAT] = 2; act[HA_ALT] = 4; act[HA_TURN] = 0; act[HA_FIRE] = 0;
    if (kind == HELO_SCRIPT_IDLE) return;
    const float* ent = o + VIPER_HELO_OWN_DIM;
    /* the target: the one a missile of ours is flying to, else the nearest vehicle */
    int best = -1, mine = -1; float br = 1.0e9f;
    for (int s = VIPER_HELO_SLOT_ARMOUR; s <= VIPER_HELO_SLOT_RADAR; s++) {
        const float* f = ent + s * VIPER_HELO_ENT_DIM;
        if (f[0] < 0.5f || f[22] > 0.5f) continue;
        if (f[19] > 0.5f && mine < 0) mine = s;
        if (s < VIPER_HELO_SLOT_SHORAD && f[9] < br) { br = f[9]; best = s; }
    }
    if (best < 0) { act[HA_FWD] = 4; act[HA_ALT] = 1; return; }
    const float range = br * 10000.0f, agl = o[0] * 200.0f;
    const int inbound = o[19] > 0.5f;
    const int fire_on = m[VIPER_HELO_VM_FIRE + best * VIPER_HELO_N_FIRE + 1];
    const int sighted = (ent + best * VIPER_HELO_ENT_DIM)[14] > 0.5f;

    if (kind == HELO_SCRIPT_HIGH) {            /* climb to about 200 m and fly straight in, shooting whenever it sees */
        act[HA_TGT] = mine >= 0 ? mine : best;
        act[HA_ALT] = agl < 190.0f ? 6 : 4; act[HA_FWD] = range > 2500.0f ? 4 : 1;
        if (fire_on && sighted && mine < 0) act[HA_FIRE] = 1;
        return;
    }
    const float step = HELO_DECISION_S;
    if (inbound) {                                        /* break the seeker's sight: down and away to one side */
        act[HA_TGT] = best; act[HA_ALT] = 0; act[HA_FWD] = 2; act[HA_LAT] = e->script_side > 0 ? 4 : 0; act[HA_TURN] = e->script_side > 0 ? 6 : 5;
        e->script_s = 6.0f;
        return;
    }
    if (mine >= 0) {                                      /* hold still, keep the target in sight until the missile arrives */
        const float* f = ent + mine * VIPER_HELO_ENT_DIM;
        act[HA_TGT] = mine; act[HA_ALT] = f[14] > 0.5f ? 4 : (agl < 150.0f ? 5 : 4);
        e->script_s = 5.0f;
        return;
    }
    if (e->script_s > 0.0f) {                             /* after a shot or a break: hide and move to another spot */
        e->script_s -= step;
        act[HA_TGT] = best; act[HA_ALT] = 0; act[HA_LAT] = e->script_side > 0 ? 4 : 0; act[HA_FWD] = range < 3500.0f ? 0 : 1;
        if (e->script_s <= 0.0f) e->script_side = (int8_t)-e->script_side;
        return;
    }
    act[HA_TGT] = best;
    if (e->script_s < 0.0f) {                                    /* nothing seen from the last spot: on to the next, low */
        e->script_s = fminf(e->script_s + step, 0.0f);
        act[HA_ALT] = 1; act[HA_FWD] = range > 2500.0f ? 4 : 1; act[HA_LAT] = e->script_side > 0 ? 3 : 1;
        return;
    }
    if (range > 6500.0f) { act[HA_FWD] = 5; act[HA_ALT] = 1; return; }          /* approach low */
    if (sighted) { if (fire_on) act[HA_FIRE] = 1; return; }                      /* unmasked: shoot */
    if (agl < 220.0f) { act[HA_ALT] = 6; return; }                               /* pop up */
    e->script_s = -10.0f; act[HA_ALT] = 1;                                        /* nothing seen from the top */
}

/* the interface hash, with the shape of the patch encoder: exported weights carry it, so a jet or site brain cannot be
 * loaded as a helicopter pilot.  It lives here so that the GPU library, which links no viper_env.c, has it too. */
uint32_t viper_helo_schema_hash(void) {
    const uint32_t v[] = { 0x48454C4Fu, VIPER_HELO_IFACE_VERSION, VIPER_HELO_OWN_DIM, VIPER_HELO_ENT_DIM, VIPER_HELO_SLOTS,
                           VIPER_HELO_PATCH, VIPER_HELO_CHANNELS, VIPER_HELO_CONV1, VIPER_HELO_CONV2, VIPER_HELO_PATCH_FEAT,
                           VIPER_HELO_N_TGT, VIPER_HELO_N_FWD, VIPER_HELO_N_LAT, VIPER_HELO_N_ALT, VIPER_HELO_N_TURN, VIPER_HELO_N_FIRE,
                           VIPER_HELO_MASK_DIM, VIPER_HELO_SLOT_SHORAD, VIPER_HELO_SLOT_RADAR, VIPER_HELO_SLOT_MINE, VIPER_HELO_SLOT_INBOUND };
    uint32_t h = 2166136261u;
    for (unsigned i = 0; i < sizeof(v) / sizeof(v[0]); i++) { h ^= v[i]; h *= 16777619u; }
    return h;
}

#if !defined(__CUDACC__)
int viper_helo_think(ViperHeloEnv* e, const struct ViperNN* nn, float* h) {
    if (!viper_nn_is_helo(nn)) return 0;
    int32_t act[VIPER_ACT_BRANCHES];
    viper_nn_step(nn, e->observations, e->masks, h, 0, act);
    memcpy(e->actions, act, sizeof(int32_t) * VIPER_HELO_BRANCHES);
    return 1;
}
#endif

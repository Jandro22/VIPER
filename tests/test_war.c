/* test_war.c - the war environment, sprint B1 (viper_war.h), on core/data/isle_of_man.vmap: profiles, handles, component
 * capabilities, movement over the tactical map, world state, the spatial grid and determinism. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_dynamics.h"
#include "viper_war.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); if (!ok_) fails++; printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); } while (0)
static uint32_t rng_state = 99991u;
static uint32_t rnd(void) { uint32_t x = rng_state; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return rng_state = x; }

static const ViperVmap* M;
static const ViperTacView* V;

static void run(War* w, int ticks) { for (int k = 0; k < ticks; k++) war_step(w); }
static void hurt(War* w, int i, int component) { w->integrity[i * WAR_COMPONENTS + component] = 0; }
static void heal(War* w, int i) { for (int k = 0; k < WAR_COMPONENTS; k++) { w->integrity[i * WAR_COMPONENTS + k] = 255; w->status[i * WAR_COMPONENTS + k] = 0; } }
static int unit(War* w, int env, int cls, float x, float y) {
    const uint32_t h = war_spawn(w, env, cls, 0, x, y, 0.0f);
    const int s = war_resolve(w, env, h);
    return s < 0 ? -1 : env * w->entities + s;
}
static float speed_at(float x, float y, int move) { return viper_view_cell_speed(V, 0, viper_view_cell(V, x, y), move); }
static int surface_at(float x, float y) { const long c = viper_view_cell(V, x, y); return c < 0 ? 0 : V->surface[c] & 15; }

static void profiles_and_handles(War* w) {
    printf("[profiles, classes and handles]\n");
    War t;
    WarConfig a, b;
    war_config_train(&a, 4096); war_config_theater(&b, 64);
    memset(&t, 0, sizeof t); t.cfg = a; t.entities = 304; t.grid_n = w->grid_n;
    const size_t train = war_bind(&t, 0);
    t.cfg = b; t.entities = 1472;
    const size_t theater = war_bind(&t, 0);
    CHECK(train < 320u * 1024u * 1024u && theater < 64u * 1024u * 1024u,
          "state: 4,096 training environments of 304 units %.0f MB (%.1f KB each); 64 theatre environments of 1,472 units %.0f MB",
          train / 1048576.0, train / 4096.0 / 1024.0, theater / 1048576.0);
    int domains = 0, consistent = 1;
    for (int d = 0; d < WAR_DOMAINS; d++) {
        int found = 0;
        for (int k = 0; k < WAR_CLASSES; k++) found |= war_class(k)->domain == d;
        domains += found;
    }
    for (int k = 0; k < WAR_CLASSES; k++) {
        const WarClass* c = war_class(k);
        consistent &= (c->pool == WAR_POOL_AIR) == (c->mover == WAR_FLY) && (c->pool == WAR_POOL_NAVAL) == (c->mover == WAR_SAIL) &&
                      (c->pool == WAR_POOL_STATIC) == (c->mover == WAR_FIXED) && (c->pool == WAR_POOL_GROUND) == (c->mover <= WAR_FOOT) &&
                      (c->family == WAR_FAM_INFANTRY) == (c->soldiers > 0) && c->soldiers <= WAR_COMPONENTS;
    }
    CHECK(domains == WAR_DOMAINS && consistent, "%d classes cover all %d domains; pools, movers and families agree", WAR_CLASSES, WAR_DOMAINS);

    war_reset_env(w, 0, 1);
    const uint32_t h = war_spawn(w, 0, WAR_TANK, 1, 0.0f, 0.0f, 0.0f);
    const int s = war_resolve(w, 0, h);
    CHECK(h != WAR_NONE && s >= w->pool_first[WAR_POOL_GROUND] && war_handle_domain(h) == WAR_ARMOR && war_resolve(w, 1, h) < 0 &&
          war_resolve(w, 0, WAR_NONE) < 0 && war_resolve(w, 0, h ^ (1u << 28)) < 0, "a handle names its unit, its environment and domain");
    CHECK(war_remove(w, 0, h) && war_resolve(w, 0, h) < 0 && !war_remove(w, 0, h), "a removed unit's handle is dead");
    const uint32_t h2 = war_spawn(w, 0, WAR_TANK, 1, 0.0f, 0.0f, 0.0f);
    CHECK(war_resolve(w, 0, h2) == s && war_resolve(w, 0, h) < 0, "the same place taken again does not revive the old handle");
    war_reset_env(w, 0, 2);
    const uint32_t h3 = war_spawn(w, 0, WAR_TANK, 1, 0.0f, 0.0f, 0.0f);
    CHECK(war_resolve(w, 0, h2) < 0 && war_resolve(w, 0, h3) == s, "nor does a reset");
    int made = 0;
    while (war_spawn(w, 0, WAR_FIGHTER, 0, 0.0f, 0.0f, 0.0f) != WAR_NONE) made++;
    CHECK(made == w->cfg.cap[WAR_POOL_AIR] && war_spawn(w, 0, WAR_TANK, 0, 0.0f, 0.0f, 0.0f) != WAR_NONE,
          "the air pool fills at %d without touching the others", made);
}

static void capabilities(War* w) {
    printf("[component state instead of hit points]\n");
    war_reset_env(w, 0, 1);
    const int tank = unit(w, 0, WAR_TANK, 0, 0), jet = unit(w, 0, WAR_STRIKE_JET, 0, 0), one = unit(w, 0, WAR_FIGHTER, 0, 0);
    const int helo = unit(w, 0, WAR_ATTACK_HELO, 0, 0), squad = unit(w, 0, WAR_INFANTRY_SQUAD, 0, 0), ship = unit(w, 0, WAR_PATROL_CRAFT, 0, 0);
    const int all = WAR_CAN_MOVE | WAR_CAN_FIRE | WAR_CAN_SEE | WAR_CAN_TALK;
    CHECK(war_capabilities(w, tank) == all && war_capabilities(w, jet) == all && war_capabilities(w, squad) == all, "new units can do everything");
    hurt(w, tank, WAR_V_MOBILITY);
    const int m = war_capabilities(w, tank);
    heal(w, tank); hurt(w, tank, WAR_V_WEAPON);
    const int f = war_capabilities(w, tank);
    heal(w, tank); hurt(w, tank, WAR_V_OPTICS_RADAR);
    const int se = war_capabilities(w, tank);
    heal(w, tank); hurt(w, tank, WAR_V_AMMO);
    CHECK(m == (all & ~WAR_CAN_MOVE) && f == (all & ~WAR_CAN_FIRE) && se == (all & ~WAR_CAN_SEE) && war_capabilities(w, tank) == WAR_DESTROYED,
          "a vehicle: immobilised, disarmed, blinded, and destroyed when its ammunition goes");
    hurt(w, jet, WAR_C_ENGINE_L);
    const int half = war_capabilities(w, jet);
    hurt(w, jet, WAR_C_ENGINE_R);
    const int none = war_capabilities(w, jet);
    hurt(w, one, WAR_C_ENGINE_L);
    CHECK((half & WAR_CAN_MOVE) && !(none & WAR_CAN_MOVE) && !(none & WAR_DESTROYED) && !(war_capabilities(w, one) & WAR_CAN_MOVE),
          "a twin flies on one engine, a single does not; engines alone do not destroy an airframe");
    heal(w, jet); hurt(w, jet, WAR_C_WING_R);
    hurt(w, helo, WAR_C_TAIL_ROTOR);
    const int tail = war_capabilities(w, helo);
    heal(w, helo); hurt(w, helo, WAR_C_GEARBOX);
    CHECK(war_capabilities(w, jet) == WAR_DESTROYED && !(tail & WAR_CAN_MOVE) && !(tail & WAR_DESTROYED) && war_capabilities(w, helo) == WAR_DESTROYED,
          "a lost wing or gearbox destroys; a lost tail rotor grounds");
    heal(w, jet); hurt(w, jet, WAR_C_AVIONICS);
    const int radome = war_capabilities(w, jet);
    hurt(w, jet, WAR_C_SENSOR);
    CHECK((radome & WAR_CAN_SEE) && !(war_capabilities(w, jet) & (WAR_CAN_SEE | WAR_CAN_FIRE)), "radar and sensor both gone: a mission kill");
    for (int k = 0; k < 3; k++) w->status[squad * WAR_COMPONENTS + k] = WAR_ST_DOWN;
    for (int k = 3; k < 5; k++) w->status[squad * WAR_COMPONENTS + k] = WAR_ST_SUPPRESSED;
    int pinned = 0, down = 0;
    const int eff = war_soldiers(w, squad, &pinned, &down);
    CHECK(eff == 3 && pinned == 2 && down == 3 && war_capabilities(w, squad) == all, "a squad: %d effective, %d suppressed, %d down", eff, pinned, down);
    for (int k = 3; k < 8; k++) w->status[squad * WAR_COMPONENTS + k] = WAR_ST_SUPPRESSED;
    const int all_pinned = war_capabilities(w, squad);
    for (int k = 0; k < 8; k++) w->status[squad * WAR_COMPONENTS + k] = WAR_ST_DOWN;
    CHECK((all_pinned & WAR_CAN_MOVE) && !(all_pinned & WAR_CAN_FIRE) && war_capabilities(w, squad) == WAR_DESTROYED,
          "all suppressed cannot fire; all down is a destroyed squad");
    hurt(w, ship, WAR_N_PROPULSION);
    const int adrift = war_capabilities(w, ship);
    hurt(w, ship, WAR_N_MAGAZINE);
    CHECK(adrift == (all & ~WAR_CAN_MOVE) && war_capabilities(w, ship) == WAR_DESTROYED, "a vessel: adrift, then lost with its magazine");
}

/* a river cell with passable ground 160 m either side of it along one axis */
static int river_crossing(float* ax, float* ay, float* bx, float* by) {
    for (size_t k = 0; k < M->water_count; k++) {
        const VMapWaterCell* c = &M->water[(k * 7919u) % M->water_count];
        if (c->flags != VMAP_WATER_RIVER) continue;
        const float x = M->x0 + (float)(c->cell / M->n) * M->cell, y = M->y0 + (float)(c->cell % M->n) * M->cell;
        for (int axis = 0; axis < 2; axis++) {
            const float dx = axis ? 0.0f : 160.0f, dy = axis ? 160.0f : 0.0f;
            int clear = 1;
            for (float s = 0.45f; s <= 1.0f; s += 0.05f)
                clear &= speed_at(x - dx * s, y - dy * s, WAR_TRACKED) > 0.0f && speed_at(x + dx * s, y + dy * s, WAR_TRACKED) > 0.0f &&
                         speed_at(x - dx * s, y - dy * s, WAR_FOOT) > 0.0f;
            if (!clear) continue;
            *ax = x - dx; *ay = y - dy; *bx = x + dx; *by = y + dy;
            return 1;
        }
    }
    return 0;
}

/* a straight stretch across a river bridge that wheels can drive while it stands */
static int river_bridge(const ViperTactical* t, int* bridge, float* ax, float* ay, float* bx, float* by) {
    for (size_t k = 0; k < M->water_count; k++) {
        const VMapWaterCell* c = &M->water[k];
        if (!(c->flags & VMAP_WATER_RIVER) || !(c->flags & VMAP_WATER_CROSSING) || c->bridge == VMAP_NO_BRIDGE || (c->flags & VMAP_WATER_FORD)) continue;
        for (size_t e = 0; e < M->edge_count; e++) {
            const VMapEdge* q = &M->edges[e];
            if (q->bridge != c->bridge) continue;
            const VMapNode* p0 = &M->points[q->point], *p1 = &M->points[q->point + q->points - 1];
            float x0 = M->x0 + p0->x, y0 = M->y0 + p0->y, x1 = M->x0 + p1->x, y1 = M->y0 + p1->y;
            const float len = hypotf(x1 - x0, y1 - y0);
            if (len < 5.0f) continue;
            const float ux = (x1 - x0) / len, uy = (y1 - y0) / len;
            x0 -= ux * 60.0f; y0 -= uy * 60.0f; x1 += ux * 60.0f; y1 += uy * 60.0f;
            ViperBridges down;
            memset(&down, 0, sizeof down);
            viper_bridge_set(&down, c->bridge, 1);
            if (viper_tac_passable(t, 0, x0, y0, x1, y1, VIPER_MOVE_WHEELED, 0) &&
                !viper_tac_passable(t, &down, x0, y0, x1, y1, VIPER_MOVE_WHEELED, 0)) {
                *bridge = c->bridge; *ax = x0; *ay = y0; *bx = x1; *by = y1;
                return 1;
            }
        }
    }
    return 0;
}

static void movement(War* w, const ViperTactical* t) {
    printf("[movement over the map]\n");
    float ax, ay, bx, by;
    int found = river_crossing(&ax, &ay, &bx, &by);
    CHECK(found, "a river with open ground on both banks");
    if (found) {
        war_reset_env(w, 0, 1);
        const int tank = unit(w, 0, WAR_TANK, ax, ay), foot = unit(w, 0, WAR_INFANTRY_SQUAD, ax, ay);
        war_order_move(w, 0, tank, bx, by); war_order_move(w, 0, foot, bx, by);
        int wet = 0;
        for (int k = 0; k < 2400; k++) {
            war_step(w);
            wet += speed_at(w->x[tank], w->y[tank], WAR_TRACKED) <= 0.0f || speed_at(w->x[foot], w->y[foot], WAR_FOOT) <= 0.0f;
        }
        const float tank_left = hypotf(w->x[tank] - bx, w->y[tank] - by);
        CHECK(!wet && tank_left > 120.0f && w->posture[tank] == WAR_BLOCKED && w->posture[foot] == WAR_BLOCKED,
              "tank and squad stop at the bank, %.0f m short, and never enter the water", tank_left);
    }
    int bridge = -1;
    found = river_bridge(t, &bridge, &ax, &ay, &bx, &by);
    CHECK(found, "a road bridge over a river (bridge %d, %.0f m)", bridge, found ? hypotf(bx - ax, by - ay) : 0.0f);
    if (found) {
        war_reset_env(w, 0, 1); war_reset_env(w, 1, 1);
        war_bridge(w, 1, bridge, 1);
        int truck[2];
        for (int env = 0; env < 2; env++) { truck[env] = unit(w, env, WAR_SUPPLY_TRUCK, ax, ay); war_order_move(w, env, truck[env] - env * w->entities, bx, by); }
        run(w, 1200);
        CHECK(w->order[truck[0]] == WAR_HOLD && hypotf(w->x[truck[0]] - bx, w->y[truck[0]] - by) < 4.0f && w->posture[truck[1]] == WAR_BLOCKED &&
              hypotf(w->x[truck[1]] - bx, w->y[truck[1]] - by) > 40.0f,
              "one environment drives across; in the one where it is down the truck is stopped %.0f m short",
              hypotf(w->x[truck[1]] - bx, w->y[truck[1]] - by));
        war_bridge(w, 1, bridge, 0); run(w, 1200);
        CHECK(w->order[truck[1]] == WAR_HOLD, "and crosses once it is repaired");
        war_reset_env(w, 0, 1);
        const int blocked = unit(w, 0, WAR_SUPPLY_TRUCK, ax, ay);
        war_add_obstruction(w, 0, 0.5f * (ax + bx), 0.5f * (ay + by), 12.0f, WAR_NONE);
        war_order_move(w, 0, blocked, bx, by);
        run(w, 1200);
        CHECK(w->posture[blocked] == WAR_BLOCKED && hypotf(w->x[blocked] - 0.5f * (ax + bx), w->y[blocked] - 0.5f * (ay + by)) >= 11.0f,
              "a wreck on the bridge blocks it");
    }
    /* sea and air */
    const VMapSite* port = viper_site(M, VMAP_SITE_PORT, "Douglas Harbour");
    war_reset_env(w, 0, 1);
    float px = M->x0 + port->x, py = M->y0 + port->y, sx = px, sy = py;
    for (int k = 0; k < 4000 && surface_at(sx, sy) != VMAP_WATER; k++) { sx = px + (float)(int)(rnd() % 6000u) - 3000.0f; sy = py + (float)(int)(rnd() % 6000u) - 3000.0f; }
    const int boat = unit(w, 0, WAR_PATROL_CRAFT, sx, sy);
    war_order_move(w, 0, boat, 0.0f, 0.0f);                              /* the middle of the island */
    int aground = 0;
    for (int k = 0; k < 9000; k++) { war_step(w); aground += surface_at(w->x[boat], w->y[boat]) != VMAP_WATER; }
    CHECK(!aground && w->posture[boat] == WAR_BLOCKED, "a vessel ordered inland stops at the coast and never leaves the water");
    war_reset_env(w, 0, 1);
    const int helo = unit(w, 0, WAR_ATTACK_HELO, -9000.0f, -2000.0f), site = unit(w, 0, WAR_DEPOT, 0.0f, 0.0f);
    war_order_move(w, 0, helo, 4000.0f, 3000.0f); war_order_move(w, 0, site, 500.0f, 500.0f);
    run(w, 3000);
    const float agl = -w->z[helo] - viper_ground_height(&w->world, w->x[helo], w->y[helo]);
    CHECK(w->order[helo] == WAR_HOLD && hypotf(w->x[helo] - 4000.0f, w->y[helo] - 3000.0f) < 160.0f && fabsf(agl - 60.0f) < 15.0f &&
          w->x[site] == 0.0f && w->y[site] == 0.0f, "a helicopter arrives and holds %.0f m above ground; a depot stays put", agl);
    hurt(w, helo, WAR_C_ENGINE_L); hurt(w, helo, WAR_C_ENGINE_R);
    run(w, 100);
    CHECK(w->posture[helo] == WAR_WRECK && fabsf(-w->z[helo] - viper_ground_height(&w->world, w->x[helo], w->y[helo])) < 1.0f && w->emit[helo] == 0,
          "with both engines gone it comes down, and stops transmitting");
    war_reset_env(w, 0, 1);
    const int dry = unit(w, 0, WAR_SUPPLY_TRUCK, ax, ay);
    w->fuel[dry] = 0.0f; war_order_move(w, 0, dry, ax + 300.0f, ay);
    const int quiet = unit(w, 0, WAR_SHORAD, ax, ay);
    run(w, 10);
    const int loud = w->emit[quiet];
    hurt(w, quiet, WAR_V_OPTICS_RADAR); w->status[quiet * WAR_COMPONENTS + WAR_V_POWERPACK] = WAR_ST_FIRE;
    const float ir = w->sig_ir[quiet];
    run(w, 1);
    CHECK(w->x[dry] == ax && (loud & WAR_EMIT_SEARCH) && !(w->emit[quiet] & (WAR_EMIT_SEARCH | WAR_EMIT_TRACK)) &&
          (w->emit[quiet] & WAR_EMIT_RADIO) && w->sig_ir[quiet] > 3.0f * ir,
          "no fuel, no movement; a wrecked radar falls silent and a fire shows in infrared");
}

static void world_and_grid(War* w) {
    printf("[world state and the spatial grid]\n");
    war_reset_env(w, 0, 5);
    for (int k = 0; k < WAR_WIND_N * WAR_WIND_N; k++) { w->wind_x[k] = 5.0f; w->wind_y[k] = 0.0f; }
    war_add_smoke(w, 0, 0.0f, 0.0f, 20.0f, 30.0f);
    war_add_cue(w, 0, 1, 0, WAR_NONE, WAR_NONE, 0.0f, 0.0f, 5.0f);
    war_add_fire(w, 0, 2000.0f, 2000.0f, 10.0f, 600.0f);
    const int shell = war_add_munition(w, 0, 1, 0, 0.0f, 0.0f, -(viper_ground_height(&w->world, 0.0f, 0.0f) + 500.0f), 100.0f, 0.0f, 0.0f, WAR_NONE);
    run(w, 40);
    CHECK(w->c_active[0] == 1 && w->smoke_x[0] > 17.0f && w->smoke_x[0] < 23.0f && w->smoke_r[0] > 20.0f, "smoke drifts downwind and spreads");
    run(w, 80);
    CHECK(!w->c_active[0] && !w->m_active[shell] && w->m_x[shell] > 500.0f, "a cue expires; a shell falls to the ground %.0f m downrange",
          w->m_x[shell]);
    run(w, 220);
    int puffs = 0;
    for (int k = 0; k < w->cfg.smoke; k++) puffs += w->smoke_life[k] > 0.0f && fabsf(w->smoke_x[k] - 2000.0f) < 600.0f;
    CHECK(w->smoke_life[0] == 0.0f || w->smoke_x[0] > 1000.0f, "the first cloud is gone");
    CHECK(puffs >= 3, "a fire keeps putting up smoke (%d clouds)", puffs);
}

static void grid_and_determinism(const WarConfig* theater) {
    printf("[a theatre-sized force]\n");
    War a, b;
    if (!war_create(&a, theater, V) || !war_create(&b, theater, V)) { CHECK(0, "the theatre profile allocates"); return; }
    war_populate(&a, 0, 42, 1200); war_populate(&b, 0, 42, 1200);
    war_populate(&a, 1, 42, 1200); war_populate(&b, 1, 42, 1200);
    int count[WAR_DOMAINS] = { 0 }, total = 0, bad = 0, started[2] = { 0 };
    float sum0 = 0.0f;
    for (int s = 0; s < a.entities; s++) {
        if (!a.used[s]) continue;
        const WarClass* c = war_class(a.cls[s]);
        count[c->domain]++; total++;
        if (c->mover <= WAR_FOOT) bad += speed_at(a.x[s], a.y[s], c->mover) <= 0.0f;
        if (c->mover == WAR_SAIL) bad += surface_at(a.x[s], a.y[s]) != VMAP_WATER;
        sum0 += a.x[s] + a.y[s];
    }
    int domains = 0;
    for (int d = 0; d < WAR_DOMAINS; d++) domains += count[d] > 0;
    CHECK(total >= 1100 && domains == WAR_DOMAINS && bad <= total / 100,
          "%d units of all %d domains (air %d, armour %d, infantry %d, naval %d), %d on ground they cannot use", total, domains,
          count[WAR_FIXED_WING] + count[WAR_HELO] + count[WAR_UAV], count[WAR_ARMOR], count[WAR_INFANTRY], count[WAR_NAVAL], bad);
    run(&a, 600); run(&b, 600);
    float sum1 = 0.0f; int moved = 0, onto_bad = 0, blocked = 0, arrived = 0;
    for (int s = 0; s < a.entities; s++) {
        if (!a.used[s]) continue;
        const WarClass* c = war_class(a.cls[s]);
        sum1 += a.x[s] + a.y[s]; moved += hypotf(a.vx[s], a.vy[s]) > 0.1f; blocked += a.posture[s] == WAR_BLOCKED;
        arrived += c->mover != WAR_FIXED && a.order[s] == WAR_HOLD;
        if (c->mover <= WAR_FOOT && speed_at(a.x[s], a.y[s], c->mover) <= 0.0f && a.posture[s] != WAR_BLOCKED) onto_bad++;
    }
    CHECK(moved > total / 4 && sum1 != sum0 && onto_bad == 0, "after a minute %d move, %d are blocked, %d have arrived; none drove onto ground it cannot use",
          moved, blocked, arrived);
    CHECK(a.bytes == b.bytes && !memcmp(a.block, b.block, a.bytes), "two runs from the same seeds are identical, byte for byte (%.1f MB)", a.bytes / 1048576.0);
    CHECK(!memcmp(a.x, a.x + a.entities, a.entities * sizeof(float)) && !memcmp(a.y, a.y + a.entities, a.entities * sizeof(float)),
          "two environments with the same seed stay identical");
    war_populate(&b, 0, 43, 1200); run(&b, 600);
    CHECK(memcmp(a.x, b.x, a.entities * sizeof(float)) != 0, "another seed gives another war");
    static int got[4096], brute[4096];
    int same = 0, hits = 0;
    for (int k = 0; k < 300; k++) {
        const int c = (int)(rnd() % (uint32_t)a.entities);
        const float x = a.x[c] + (float)(int)(rnd() % 1000u) - 500.0f, y = a.y[c] + (float)(int)(rnd() % 1000u) - 500.0f;
        const float r = k % 3 == 0 ? 300.0f : (k % 3 == 1 ? 2500.0f : 12000.0f);
        const int n = war_query(&a, 0, x, y, r, got, 4096);
        int m = 0;
        for (int s = 0; s < a.entities; s++)
            if (a.used[s] && (a.x[s] - x) * (a.x[s] - x) + (a.y[s] - y) * (a.y[s] - y) <= r * r) brute[m++] = s;
        static uint8_t in[4096];
        memset(in, 0, sizeof in);
        int ok = n == m;
        for (int j = 0; j < n && j < 4096; j++) in[got[j]] = 1;
        for (int j = 0; j < m; j++) ok &= in[brute[j]];
        same += ok; hits += m;
    }
    CHECK(same == 300 && hits > 1000, "the grid agrees with a full search in %d of 300 queries (%d units found)", same, hits);
    war_destroy(&a); war_destroy(&b);
}

int main(void) {
    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { printf("core/data/isle_of_man.vmap missing\n"); return 1; }
    M = viper_vmap();
    ViperTactical* t = viper_tactical_open(M);
    if (!t) { printf("the tactical map did not open\n"); return 1; }
    V = viper_tactical_view(t);
    WarConfig small, theater;
    war_config_train(&small, 2); war_config_theater(&theater, 2);
    War w;
    if (!war_create(&w, &small, V)) { printf("war_create failed\n"); return 1; }
    profiles_and_handles(&w);
    capabilities(&w);
    movement(&w, t);
    world_and_grid(&w);
    war_destroy(&w);
    grid_and_determinism(&theater);
    viper_tactical_close(t);
    printf("war core: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}

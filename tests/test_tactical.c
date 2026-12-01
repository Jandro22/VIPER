/* test_tactical.c - the tactical layers of the terrain (viper_tactical.h): first on a small made-up map whose right answers
 * are known, then on core/data/isle_of_man.vmap (version 3). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_tactical.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); if (!ok_) fails++; printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); } while (0)

static uint32_t rng_state = 12345u;
static uint32_t rnd(void) { uint32_t x = rng_state; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return rng_state = x; }

/* ------------------------------------------------------------------ a made-up map: 40 x 40 cells of 40 m
 * a river runs north-south along column 20 with two road bridges (rows 8 and 30); a stream along row 36; a 25 degree ramp
 * in the west (rows 14..24, columns 2..8) and a 45 degree one beside it (columns 10..14); forest and town patches */
#define N 40
typedef struct { unsigned char* p; size_t n; } Buf;
static void put(Buf* b, const void* v, size_t k) { memcpy(b->p + b->n, v, k); b->n += k; }
static void put8(Buf* b, unsigned v) { unsigned char c = (unsigned char)v; put(b, &c, 1); }
static void put16(Buf* b, unsigned v) { put8(b, v); put8(b, v >> 8); }
static void put32(Buf* b, uint32_t v) { put16(b, v); put16(b, v >> 16); }
static void section(Buf* b, const char* tag, uint32_t bytes) { put(b, tag, 4); put32(b, bytes); }

static size_t made_up(unsigned char* out) {
    Buf b = { out, 0 };
    const float cell = 40.0f, zero = 0.0f, unit = 0.1f;
    const double lat = 54.0, lon = -4.5;
    char name[64] = "made up", source[128] = "test";
    put(&b, "VMAP", 4); put32(&b, 3); put32(&b, N); put(&b, &cell, 4); put(&b, &zero, 4); put(&b, &zero, 4);
    put(&b, &lat, 8); put(&b, &lon, 8); put(&b, &unit, 4); put(&b, name, 64); put(&b, source, 128);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        const int up = i < 14 ? 0 : (i > 24 ? 10 : i - 14);
        float h = 10.0f;
        if (j >= 2 && j <= 8) h += up * cell * 0.46631f;
        if (j >= 10 && j <= 14) h += up * cell * 1.0f;
        put16(&b, (unsigned)(h / unit + 0.5f));
    }
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        int s = VMAP_GRASS_FARM;
        if (i <= 5 && j >= 28) s = VMAP_FOREST;
        if (i >= 12 && i <= 18 && j >= 28) s = VMAP_URBAN;
        put8(&b, (unsigned)s);
    }
    put32(&b, 1); put32(&b, 0);
    /* one house at row 15, column 32: 20 m by 10 m, turned 45 degrees */
    put16(&b, 600); put16(&b, 1280); put16(&b, 10); put16(&b, 5); put16(&b, 100); put8(&b, 32); put8(&b, 6); put8(&b, 1);
    /* roads: A(8,4) - B(8,16) =bridge 0= C(8,24) - D(8,36);  B - E(30,16) =bridge 1= F(30,24) - C */
    static const int at[6][2] = { { 8, 4 }, { 8, 16 }, { 8, 24 }, { 8, 36 }, { 30, 16 }, { 30, 24 } };
    static const int ed[6][3] = { { 0, 1, -1 }, { 1, 2, 0 }, { 2, 3, -1 }, { 1, 4, -1 }, { 4, 5, 1 }, { 5, 2, -1 } };
    section(&b, "NODE", 6 * 4);
    for (int k = 0; k < 6; k++) { put16(&b, at[k][0] * 40); put16(&b, at[k][1] * 40); }
    section(&b, "EDGE", 6 * 22);
    for (int k = 0; k < 6; k++) {
        const int p = ed[k][0], q = ed[k][1];
        const float len = 40.0f * hypotf((float)(at[p][0] - at[q][0]), (float)(at[p][1] - at[q][1]));
        put32(&b, (uint32_t)p); put32(&b, (uint32_t)q); put32(&b, (uint32_t)(2 * k)); put16(&b, 2); put16(&b, (unsigned)(len + 0.5f));
        put16(&b, ed[k][2] < 0 ? VMAP_NO_BRIDGE : (unsigned)ed[k][2]);
        put8(&b, VMAP_SECONDARY); put8(&b, VMAP_SPEED_MEDIUM); put8(&b, ed[k][2] < 0 ? 0 : VMAP_EDGE_BRIDGE); put8(&b, 0);
    }
    section(&b, "GEOM", 12 * 4);
    for (int k = 0; k < 6; k++) for (int s = 0; s < 2; s++) { put16(&b, at[ed[k][s]][0] * 40); put16(&b, at[ed[k][s]][1] * 40); }
    /* water, sorted by cell: the river (bridges at rows 8 and 30), the stream along row 36 with a ford at column 6 */
    int count = N + N - 1;
    section(&b, "WATR", (uint32_t)count * 8);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        if (j != 20 && i != 36) continue;
        int f = j == 20 ? VMAP_WATER_RIVER : 0, br = VMAP_NO_BRIDGE;
        if (i == 36) f |= VMAP_WATER_STREAM;
        if (j == 20 && (i == 8 || i == 30)) { f |= VMAP_WATER_CROSSING; br = i == 8 ? 0 : 1; }
        if (i == 36 && j == 6) f |= VMAP_WATER_FORD;
        put32(&b, (uint32_t)(i * N + j)); put8(&b, (unsigned)f); put8(&b, 0); put16(&b, (unsigned)br);
    }
    section(&b, "SITE", 40);
    char site[28] = "Field";
    put16(&b, 400); put16(&b, 400); put8(&b, VMAP_SITE_AIRFIELD); put8(&b, 0); put16(&b, 90); put16(&b, 800); put16(&b, 30);
    put(&b, site, 28);
    return b.n;
}

static float at_x(int i) { return 40.0f * i; }

static void synthetic(void) {
    printf("[a made-up map with known answers]\n");
    static unsigned char file[65536];
    const size_t size = made_up(file);
    CHECK(viper_vmap_load_memory(file, size), "a version 3 file of %zu bytes loads", size);
    const ViperVmap* m = viper_vmap();
    CHECK(m->node_count == 6 && m->edge_count == 6 && m->bridge_count == 2 && m->water_count == 2 * N - 1 && m->site_count == 1,
          "6 nodes, 6 edges, 2 bridges, %zu water cells, 1 site", m->water_count);
    ViperTactical* t = viper_tactical_open(m);
    CHECK(t != 0, "the tactical index builds");
    if (!t) return;
    ViperBridges br;
    memset(&br, 0, sizeof br);

    /* ground */
    CHECK(abs(viper_tac_slope(t, at_x(19), at_x(5)) - 25) <= 1 && abs(viper_tac_slope(t, at_x(19), at_x(12)) - 45) <= 1,
          "slopes %d and %d degrees (made 25 and 45)", viper_tac_slope(t, at_x(19), at_x(5)), viper_tac_slope(t, at_x(19), at_x(12)));
    const float ramp[3] = { viper_tac_speed(t, &br, at_x(19), at_x(5), VIPER_MOVE_WHEELED),
                            viper_tac_speed(t, &br, at_x(19), at_x(5), VIPER_MOVE_TRACKED),
                            viper_tac_speed(t, &br, at_x(19), at_x(5), VIPER_MOVE_FOOT) };
    CHECK(ramp[0] == 0.0f && ramp[1] > 0.0f && ramp[2] > 0.0f, "25 degrees stops wheels (%.2f), not tracks (%.2f) or men (%.2f)",
          ramp[0], ramp[1], ramp[2]);
    CHECK(viper_tac_speed(t, &br, at_x(19), at_x(12), VIPER_MOVE_TRACKED) == 0.0f &&
          viper_tac_speed(t, &br, at_x(19), at_x(12), VIPER_MOVE_FOOT) == 0.0f, "45 degrees stops everything");
    const float flat = viper_tac_speed(t, &br, at_x(20), at_x(30), VIPER_MOVE_TRACKED);
    CHECK(flat > viper_tac_speed(t, &br, at_x(2), at_x(34), VIPER_MOVE_TRACKED) && flat > ramp[1],
          "flat grass (%.1f m/s tracked) is faster than forest and than the ramp", flat);

    /* water */
    float stop[2];
    int ok = 1;
    for (int mv = 0; mv < VIPER_MOVE_CLASSES; mv++)
        ok &= !viper_tac_passable(t, &br, at_x(20), at_x(17), at_x(20), at_x(23), (ViperMove)mv, stop) && fabsf(stop[1] - at_x(20)) < 1.0f;
    CHECK(ok, "the river stops all three, at its own cells");
    ok = 1;
    for (int k = 0; k < 400; k++) {                              /* no straight line slips across the river diagonally */
        const float ai = 1.0f + (float)(rnd() % 3200) * 0.01f, bi = 1.0f + (float)(rnd() % 3200) * 0.01f;
        const float aj = 16.0f + (float)(rnd() % 300) * 0.01f, bj = 21.0f + (float)(rnd() % 300) * 0.01f;
        if ((ai < 9.6f && bi > 6.4f) || (bi < 9.6f && ai > 6.4f) || (ai > 28.4f || bi > 28.4f)) continue;  /* away from bridges */
        ok &= !viper_tac_passable(t, &br, at_x(1) * ai, 40.0f * aj, 40.0f * bi, 40.0f * bj, VIPER_MOVE_TRACKED, 0);
    }
    CHECK(ok, "no slanting line crosses the river away from the bridges");
    CHECK(!viper_tac_passable(t, &br, at_x(33), at_x(30), at_x(39), at_x(30), VIPER_MOVE_WHEELED, 0) &&
          viper_tac_passable(t, &br, at_x(33), at_x(30), at_x(39), at_x(30), VIPER_MOVE_TRACKED, 0) &&
          viper_tac_passable(t, &br, at_x(33), at_x(6), at_x(39), at_x(6), VIPER_MOVE_WHEELED, 0),
          "the stream stops wheels except at the ford, and tracks cross it slowly");
    CHECK(viper_tac_passable(t, &br, at_x(8), at_x(16), at_x(8), at_x(24), VIPER_MOVE_WHEELED, 0) && viper_tac_bridge_at(t, at_x(8), at_x(20)) == 0,
          "wheels cross the river on bridge 0");
    viper_bridge_set(&br, 0, 1);
    CHECK(!viper_tac_passable(t, &br, at_x(8), at_x(16), at_x(8), at_x(24), VIPER_MOVE_WHEELED, 0) &&
          viper_tac_speed(t, &br, at_x(8), at_x(20), VIPER_MOVE_FOOT) == 0.0f && viper_tac_speed(t, 0, at_x(8), at_x(20), VIPER_MOVE_FOOT) > 0.0f,
          "with bridge 0 down the water is back (a world without damage still crosses)");
    viper_bridge_set(&br, 0, 0);

    /* roads */
    void* scratch = malloc(viper_route_scratch_bytes(t));
    uint32_t path[16];
    ViperRoute r, round;
    const int a = viper_tac_nearest_node(t, at_x(8), at_x(3)), d = viper_tac_nearest_node(t, at_x(9), at_x(37));
    CHECK(a == 0 && d == 3, "nearest road nodes %d and %d", a, d);
    CHECK(viper_route(t, &br, VIPER_MOVE_WHEELED, a, d, scratch, path, 16, &r) && r.edges == 3 && path[0] == 0 && path[1] == 1 &&
          path[2] == 2 && fabsf(r.metres - 1280.0f) < 1.0f, "route A to D over bridge 0: %d edges, %.0f m, %.0f s", r.edges, r.metres, r.seconds);
    viper_bridge_set(&br, 0, 1);
    CHECK(viper_route(t, &br, VIPER_MOVE_WHEELED, a, d, scratch, path, 16, &round) && round.edges == 5 && path[1] == 3 && path[2] == 4 &&
          path[3] == 5 && round.metres > r.metres + 1000.0f, "bridge 0 down: round by bridge 1, %.0f m, %.0f s", round.metres, round.seconds);
    viper_bridge_set(&br, 1, 1);
    CHECK(!viper_route(t, &br, VIPER_MOVE_WHEELED, a, d, scratch, path, 16, &round) && round.edges == 0, "both down: no route");
    viper_bridge_set(&br, 0, 0); viper_bridge_set(&br, 1, 0);
    CHECK(viper_route(t, &br, VIPER_MOVE_WHEELED, a, d, scratch, 0, 0, &round) && round.seconds == r.seconds, "rebuilt: the same route again");

    /* cover and concealment: the house at (600, 1280), long axis north-east */
    const ViperCover in = viper_tac_cover(t, 600.0f, 1280.0f), beside = viper_tac_cover(t, 600.0f - 6.0f, 1280.0f + 6.0f);
    const ViperCover open = viper_tac_cover(t, at_x(25), at_x(32)), along = viper_tac_cover(t, 606.0f, 1286.0f);
    CHECK(in.building == 0 && in.inside && in.cover >= 0.69f, "inside the house: cover %.2f", in.cover);
    CHECK(along.inside && !beside.inside && beside.beside, "the footprint is turned: 8.5 m along it is inside, across it is outside");
    CHECK(open.building < 0 && open.cover < beside.cover + 0.001f && open.cover < 0.2f, "open grass: cover %.2f", open.cover);
    CHECK(viper_tac_seen(t, at_x(2), at_x(34), VIPER_BAND_OPTICAL) < 0.3f * viper_tac_seen(t, at_x(25), at_x(32), VIPER_BAND_OPTICAL) &&
          viper_tac_seen(t, at_x(15), at_x(29), VIPER_BAND_RADAR) < viper_tac_seen(t, at_x(25), at_x(32), VIPER_BAND_RADAR) &&
          viper_tac_seen(t, 600.0f, 1280.0f, VIPER_BAND_OPTICAL) <= 0.1f + 1e-6f,
          "forest, town and the inside of a house hide: %.2f, %.2f, %.2f", viper_tac_seen(t, at_x(2), at_x(34), VIPER_BAND_OPTICAL),
          viper_tac_seen(t, at_x(15), at_x(29), VIPER_BAND_RADAR), viper_tac_seen(t, 600.0f, 1280.0f, VIPER_BAND_OPTICAL));
    CHECK(!viper_tac_street_clear(t, 560.0f, 1280.0f, 640.0f, 1280.0f, 1.8f) && viper_tac_street_clear(t, 560.0f, 1310.0f, 640.0f, 1310.0f, 1.8f),
          "a 3.6 m vehicle is stopped by the house and passes 30 m beside it");

    const VMapSite* f = viper_site(m, VMAP_SITE_AIRFIELD, "Field");
    float sx = 0.0f, sy = 0.0f;
    if (f) viper_site_position(m, f, &sx, &sy);
    CHECK(f && sx == 400.0f && sy == 400.0f && f->heading == 90 && f->length == 800, "the named site");

    /* damaged files, and a terrain loaded over this one */
    static unsigned char bad[65536];
    memcpy(bad, file, size);
    CHECK(!viper_vmap_load_memory(bad, size - 3), "a cut file is rejected");
    const unsigned char* node = (const unsigned char*)0;
    for (size_t k = 0; k + 4 < size; k++) if (!memcmp(bad + k, "EDGE", 4)) { node = bad + k + 8; break; }
    bad[node - bad] = 200;
    CHECK(!viper_vmap_load_memory(bad, size) && viper_vmap()->node_count == 6, "an edge to a missing node is rejected, the old map kept");
    CHECK(viper_vmap_load_memory(file, size) && viper_tac_surface(t, at_x(2), at_x(34)) == VMAP_WATER && viper_tac_nearest_node(t, 0, 0) < 0,
          "an index built from an earlier load answers nothing");
    free(scratch);
    viper_tactical_close(t);
}

/* ------------------------------------------------------------------ the island */
static unsigned long long fnv(const unsigned char* p, size_t n) {
    unsigned long long h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}
static uint32_t u32(const unsigned char* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

/* the version 2 payload of the island file, pinned from the file it replaced: heights, surface, buildings and road segments
 * are what every earlier test and result was measured on */
static void payload_unchanged(void) {
    FILE* f = fopen("core/data/isle_of_man.vmap", "rb");
    if (!f) { CHECK(0, "core/data/isle_of_man.vmap opens"); return; }
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char* d = (unsigned char*)malloc((size_t)size);
    const int read = d && fread(d, 1, (size_t)size, f) == (size_t)size;
    fclose(f);
    if (!read) { CHECK(0, "core/data/isle_of_man.vmap reads"); free(d); return; }
    const size_t n = u32(d + 8), h = 236, s = h + 2 * n * n, c = s + n * n, b = c + 8, bn = u32(d + c), rn = u32(d + c + 4), r = b + 13 * bn;
    CHECK(u32(d + 4) == 3 && n == 1351 && bn == 43787 && rn == 17340, "version %u, %zu cells a side, %zu buildings, %zu road segments",
          u32(d + 4), n, bn, rn);
    CHECK(fnv(d + h, 2 * n * n) == 0xe76ddd2de0a31256ull && fnv(d + s, n * n) == 0x2564cdde3c1a2350ull &&
          fnv(d + b, 13 * bn) == 0x79efb0c8bbd756dcull && fnv(d + r, 11 * rn) == 0xa5ad04cf7f7cce80ull,
          "heights, surface, buildings and road segments are byte for byte the version 2 file's");
    free(d);
}

/* the shortest times from one node by plain relaxation, to check A* against */
static float plain_search(const ViperVmap* m, const ViperTactical* t, ViperMove move, int from, int to) {
    float* cost = (float*)malloc(m->node_count * sizeof(float));
    for (size_t k = 0; k < m->node_count; k++) cost[k] = 1.0e30f;
    cost[from] = 0.0f;
    for (int changed = 1; changed;) {
        changed = 0;
        for (size_t k = 0; k < m->edge_count; k++) {
            const VMapEdge* e = &m->edges[k];
            float ax, ay, bx, by;
            viper_tac_node(t, (int)e->a, &ax, &ay); viper_tac_node(t, (int)e->b, &bx, &by);
            const float direct = hypotf(ax - bx, ay - by);
            float v = viper_road_speed(move, e->speed_class);
            if (e->flags & VMAP_EDGE_FORD) v *= 0.5f;
            const float step = ((float)e->length > direct ? (float)e->length : direct) / v;
            if (cost[e->a] + step < cost[e->b] - 1.0e-3f) { cost[e->b] = cost[e->a] + step; changed = 1; }
            if (cost[e->b] + step < cost[e->a] - 1.0e-3f) { cost[e->a] = cost[e->b] + step; changed = 1; }
        }
    }
    const float out = cost[to];
    free(cost);
    return out;
}

/* share of the land cells a mover can reach across country from a point, stepping between neighbouring cells */
static double reach(const ViperVmap* m, const ViperTactical* t, ViperMove move, float x, float y) {
    const int n = m->n;
    uint8_t* seen = (uint8_t*)calloc((size_t)n * n, 1);
    int* queue = (int*)malloc((size_t)n * n * sizeof(int));
    size_t head = 0, tail = 0, land = 0, got = 0;
    const int si = (int)((x - m->x0) / m->cell + 0.5f), sj = (int)((y - m->y0) / m->cell + 0.5f);
    for (int r = 0; r < 20 && !tail; r++) for (int i = si - r; i <= si + r && !tail; i++) for (int j = sj - r; j <= sj + r; j++)
        if (viper_tac_speed(t, 0, m->x0 + i * m->cell, m->y0 + j * m->cell, move) > 0.0f) { seen[i * n + j] = 1; queue[tail++] = i * n + j; break; }
    while (head < tail) {
        const int c = queue[head++], i = c / n, j = c % n;
        static const int di[4] = { 1, -1, 0, 0 }, dj[4] = { 0, 0, 1, -1 };
        for (int k = 0; k < 4; k++) {
            const int a = i + di[k], b = j + dj[k];
            if (a < 0 || b < 0 || a >= n || b >= n || seen[a * n + b]) continue;
            if (viper_tac_speed(t, 0, m->x0 + a * m->cell, m->y0 + b * m->cell, move) <= 0.0f) continue;
            seen[a * n + b] = 1; queue[tail++] = a * n + b;
        }
    }
    for (int c = 0; c < n * n; c++) {
        const int s = m->surface[c] & 15;
        if (s != VMAP_WATER && s != VMAP_INLAND_WATER) { land++; got += seen[c]; }
    }
    free(seen); free(queue);
    return (double)got / (double)land;
}

static void island(void) {
    printf("[the Isle of Man]\n");
    payload_unchanged();
    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { CHECK(0, "the island loads"); return; }
    const ViperVmap* m = viper_vmap();
    printf("  %zu road nodes, %zu edges, %zu bridges, %zu water cells, %zu sites\n", m->node_count, m->edge_count, m->bridge_count,
           m->water_count, m->site_count);
    CHECK(m->node_count > 5000 && m->edge_count > 5000 && m->bridge_count > 50 && m->water_count > 5000, "the layers are there");
    ViperTactical* t = viper_tactical_open(m);
    CHECK(t != 0, "the tactical index builds");
    if (!t) return;
    void* scratch = malloc(viper_route_scratch_bytes(t));
    uint32_t* path = (uint32_t*)malloc(m->edge_count * sizeof(uint32_t));

    /* places */
    static const char* AIR[3] = { "Ronaldsway", "Andreas", "Jurby" };
    static const char* PORT[3] = { "Douglas Harbour", "Ramsey Harbour", "Peel Harbour" };
    static const char* TOWN[5] = { "Douglas", "Ramsey", "Peel", "Castletown", "Port Erin" };
    for (int k = 0; k < 3; k++) {
        const VMapSite* s = viper_site(m, VMAP_SITE_AIRFIELD, AIR[k]);
        CHECK(s && s->length > 500, "airfield %-10s longest runway %4d m, heading %03d%s%s", AIR[k], s ? s->length : 0, s ? s->heading : 0,
              s && (s->flags & VMAP_SITE_DISUSED) ? ", disused" : "", s && (s->flags & VMAP_SITE_UNPAVED) ? ", grass" : "");
    }
    for (int k = 0; k < 3; k++) CHECK(viper_site(m, VMAP_SITE_PORT, PORT[k]) != 0, "port %s", PORT[k]);
    int node[5];
    for (int k = 0; k < 5; k++) {
        const VMapSite* s = viper_site(m, VMAP_SITE_TOWN, TOWN[k]);
        if (!s) s = viper_site(m, VMAP_SITE_VILLAGE, TOWN[k]);
        float x = 0.0f, y = 0.0f;
        if (s) viper_site_position(m, s, &x, &y);
        node[k] = s ? viper_tac_nearest_node(t, x, y) : -1;
        CHECK(node[k] >= 0, "town %s is on the road graph", TOWN[k]);
        if (node[k] < 0) return;
    }
    int junctions = 0;
    for (size_t k = 0; k < m->site_count; k++) junctions += m->sites[k].kind == VMAP_SITE_JUNCTION;
    CHECK(junctions >= 10, "%d major junctions", junctions);

    /* routes between the towns, for each kind of mover */
    float base[5][5];
    int found = 0, sane = 0;
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int mv = 0; mv < VIPER_MOVE_CLASSES; mv++) {
        ViperRoute r;
        if (!viper_route(t, 0, (ViperMove)mv, node[a], node[b], scratch, path, (int)m->edge_count, &r)) continue;
        found++;
        float ax, ay, bx, by;
        viper_tac_node(t, node[a], &ax, &ay); viper_tac_node(t, node[b], &bx, &by);
        const float straight = hypotf(ax - bx, ay - by);
        sane += r.metres >= straight - 5.0f && r.metres < 2.0f * straight + 2000.0f;
        uint32_t at = (uint32_t)node[a];
        for (int e = 0; e < r.edges; e++) {                       /* the edges join up from one town to the other */
            const VMapEdge* q = &m->edges[path[e]];
            if (q->a != at && q->b != at) { sane = -1000; break; }
            at = q->a == at ? q->b : q->a;
        }
        if (at != (uint32_t)node[b]) sane = -1000;
        if (mv == VIPER_MOVE_WHEELED) base[a][b] = r.seconds;
        if (mv == VIPER_MOVE_WHEELED && b < 3)
            printf("    %s - %s: %.1f km by road (%.1f straight), %.0f min wheeled\n", TOWN[a], TOWN[b], r.metres / 1000.0f,
                   straight / 1000.0f, r.seconds / 60.0f);
    }
    CHECK(found == 30 && sane == 30, "%d of 30 town-to-town routes found, %d continuous and of sensible length", found, sane);
    int agree = 0;
    for (int k = 0; k < 6; k++) {
        const int a = (int)(rnd() % m->node_count), b = node[k % 5];
        ViperRoute r;
        const float truth = plain_search(m, t, VIPER_MOVE_TRACKED, a, b);
        const int got = viper_route(t, 0, VIPER_MOVE_TRACKED, a, b, scratch, 0, 0, &r);
        agree += got ? fabsf(r.seconds - truth) < 0.1f + 2.0e-4f * truth : truth > 1.0e29f;
    }
    CHECK(agree == 6, "A* agrees with a plain search on %d of 6 journeys", agree);

    /* every bridge over a river: destroyed, the water is a barrier again and routes go round */
    ViperBridges br;
    memset(&br, 0, sizeof br);
    static uint8_t river[VIPER_MAX_BRIDGES];
    for (size_t k = 0; k < m->water_count; k++) {
        const VMapWaterCell* w = &m->water[k];
        if ((w->flags & VMAP_WATER_RIVER) && (w->flags & VMAP_WATER_CROSSING) && w->bridge != VMAP_NO_BRIDGE) river[w->bridge] = 1;
    }
    int rivers = 0, dropped = 0, cells = 0, rerouted = 0, cut = 0, used_after = 0, restored = 0;
    float worst = 0.0f; int worst_a = 0, worst_b = 0, worst_bridge = -1;
    for (int id = 0; id < (int)m->bridge_count; id++) {
        if (!river[id]) continue;
        rivers++;
        for (size_t k = 0; k < m->water_count; k++) {
            const VMapWaterCell* w = &m->water[k];
            if (w->bridge != id || !(w->flags & VMAP_WATER_RIVER) || (w->flags & VMAP_WATER_FORD)) continue;
            const float x = m->x0 + (float)(w->cell / m->n) * m->cell, y = m->y0 + (float)(w->cell % m->n) * m->cell;
            cells++;
            viper_bridge_set(&br, id, 1);
            dropped += viper_tac_speed(t, &br, x, y, VIPER_MOVE_TRACKED) == 0.0f && viper_tac_speed(t, 0, x, y, VIPER_MOVE_TRACKED) > 0.0f;
            viper_bridge_set(&br, id, 0);
        }
        for (size_t k = 0; k < m->edge_count; k++) {
            if (m->edges[k].bridge != id) continue;
            ViperRoute before, after, again;
            const int a = (int)m->edges[k].a, b = (int)m->edges[k].b;
            if (!viper_route(t, &br, VIPER_MOVE_WHEELED, a, b, scratch, 0, 0, &before)) break;
            viper_bridge_set(&br, id, 1);
            if (viper_route(t, &br, VIPER_MOVE_WHEELED, a, b, scratch, path, (int)m->edge_count, &after)) {
                rerouted += after.seconds > before.seconds;
                for (int e = 0; e < after.edges; e++) used_after += m->edges[path[e]].bridge == id;
            } else cut++;
            viper_bridge_set(&br, id, 0);
            restored += viper_route(t, &br, VIPER_MOVE_WHEELED, a, b, scratch, 0, 0, &again) && again.seconds == before.seconds;
            break;
        }
        viper_bridge_set(&br, id, 1);
        for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) {
            ViperRoute r;
            if (viper_route(t, &br, VIPER_MOVE_WHEELED, node[a], node[b], scratch, 0, 0, &r) && r.seconds - base[a][b] > worst) {
                worst = r.seconds - base[a][b]; worst_a = a; worst_b = b; worst_bridge = id;
            }
        }
        viper_bridge_set(&br, id, 0);
    }
    CHECK(rivers >= 10, "%d bridges carry a road over a river", rivers);
    CHECK(cells > 0 && dropped == cells, "dropping one makes its %d river cells impassable again (%d)", cells, dropped);
    CHECK(rerouted + cut == rivers && used_after == 0 && restored == rivers,
          "between its two ends: %d go round, %d are cut off, none uses the fallen bridge, all restored on repair", rerouted, cut);
    CHECK(worst > 0.0f, "worst town-to-town delay from one river bridge: %.0f s, %s - %s (bridge %d)", worst, TOWN[worst_a],
          TOWN[worst_b], worst_bridge);

    /* water and slope barriers away from any crossing */
    int wet = 0, wet_blocked = 0, steep = 0, steep_blocked = 0, steepest = 0;
    for (int i = 0; i < m->n; i++) for (int j = 0; j < m->n; j++) {
        const float x = m->x0 + i * m->cell, y = m->y0 + j * m->cell;
        const int w = viper_tac_water(t, x, y), s = viper_tac_slope(t, x, y);
        if ((w & VMAP_WATER_RIVER) && !(w & (VMAP_WATER_CROSSING | VMAP_WATER_FORD))) {
            wet++;
            wet_blocked += viper_tac_speed(t, 0, x, y, VIPER_MOVE_WHEELED) == 0.0f && viper_tac_speed(t, 0, x, y, VIPER_MOVE_TRACKED) == 0.0f;
        }
        if (s > steepest) steepest = s;
        if (s > 30 && !(w & VMAP_WATER_CROSSING)) { steep++; steep_blocked += viper_tac_speed(t, 0, x, y, VIPER_MOVE_TRACKED) == 0.0f; }
    }
    CHECK(wet > 100 && wet_blocked == wet, "%d river cells away from crossings stop vehicles", wet_blocked);
    CHECK(steep > 0 && steep_blocked == steep, "%d cells steeper than 30 degrees stop tracks (steepest %d)", steep_blocked, steepest);
    float dx = 0.0f, dy = 0.0f;
    viper_tac_node(t, node[0], &dx, &dy);
    const double r[3] = { reach(m, t, VIPER_MOVE_WHEELED, dx, dy), reach(m, t, VIPER_MOVE_TRACKED, dx, dy), reach(m, t, VIPER_MOVE_FOOT, dx, dy) };
    CHECK(r[0] > 0.3 && r[1] > r[0] && r[2] >= r[1] - 0.01, "land reachable across country from Douglas: wheels %.0f%%, tracks %.0f%%, foot %.0f%%",
          100 * r[0], 100 * r[1], 100 * r[2]);

    /* buildings: the index against a search of every footprint */
    int same = 0, inside = 0;
    for (int k = 0; k < 600; k++) {
        const VMapBuilding* q = &m->buildings[rnd() % m->building_count];
        const float x = m->x0 + q->cx + (float)(rnd() % 600) * 0.1f - 30.0f, y = m->y0 + q->cy + (float)(rnd() % 600) * 0.1f - 30.0f;
        int in = 0, near = 0;
        for (size_t j = 0; j < m->building_count; j++) {
            const VMapBuilding* b = &m->buildings[j];
            const float yaw = b->yaw * 6.2831853f / 256.0f, c = cosf(yaw), s = sinf(yaw);
            const float north = x - m->x0 - b->cx, east = y - m->y0 - b->cy;
            if (fabsf(north) > 400.0f || fabsf(east) > 400.0f) continue;
            const float u = fabsf(c * north + s * east) - b->half_x, v = fabsf(c * east - s * north) - b->half_y;
            const float d = hypotf(u > 0 ? u : 0, v > 0 ? v : 0);
            in |= d <= 0.0f; near |= d <= VIPER_BESIDE_M;
        }
        const ViperCover c = viper_tac_cover(t, x, y);
        same += c.inside == in && (c.building >= 0) == near;
        inside += in;
    }
    CHECK(same == 600 && inside > 20, "the building index agrees with a full search at %d of 600 points (%d inside)", same, inside);

    free(path); free(scratch);
    viper_tactical_close(t);
}

int main(void) {
    synthetic();
    island();
    printf("tactical terrain: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}

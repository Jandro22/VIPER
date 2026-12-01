/* viper_vmap.c - load a .vmap terrain (layout in tools/build_vmap.py) into viper_real_terrain_host, with a pyramid of block
 * maxima for line-of-sight checks.  Host code: the CUDA build copies the loaded terrain to the device
 * (viper_cuda_env_load_vmap in bindings/cuda/viper_cuda_env.cu). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_vmap.h"
#include "viper_dynamics.h"

#define VMAP_BLOCK 16                 /* cells per pyramid block: 640 m at 40 m */

static ViperVmap g_vmap;
static float* g_heights;
static float* g_hmax;
static uint8_t* g_surface;
static VMapBuilding* g_buildings;
static VMapRoadSeg* g_roads;
static int g_loaded;

#define VMAP_HEADER (4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 4 + 64 + 128)
#define VMAP_BUILDING_BYTES 13u
#define VMAP_ROAD_BYTES 11u

static uint16_t read_u16(const unsigned char* p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32(const unsigned char* p) {
    return read_u16(p) | ((uint32_t)read_u16(p + 2) << 16);
}

/* ---- version 3: the tactical sections after the version 2 payload ---- */
#define VMAP_NODE_BYTES 4u
#define VMAP_EDGE_BYTES 22u
#define VMAP_WATER_BYTES 8u
#define VMAP_SITE_BYTES 40u
typedef struct {
    VMapNode *nodes, *points;
    VMapEdge* edges;
    VMapWaterCell* water;
    VMapSite* sites;
    size_t node_count, edge_count, point_count, water_count, site_count, bridge_count;
} TacticalData;
static TacticalData g_tactical;

static void tactical_free(TacticalData* t) {
    free(t->nodes); free(t->points); free(t->edges); free(t->water); free(t->sites);
    memset(t, 0, sizeof *t);
}

/* parse and check the sections: every one present once, every index in range.  0 (and nothing kept) if malformed. */
static int tactical_read(const unsigned char* p, size_t size, uint32_t n, TacticalData* t) {
    static const char tags[5][5] = { "NODE", "EDGE", "GEOM", "WATR", "SITE" };
    static const unsigned bytes[5] = { VMAP_NODE_BYTES, VMAP_EDGE_BYTES, VMAP_NODE_BYTES, VMAP_WATER_BYTES, VMAP_SITE_BYTES };
    const unsigned char* body[5] = { 0, 0, 0, 0, 0 };
    size_t count[5] = { 0, 0, 0, 0, 0 };
    memset(t, 0, sizeof *t);
    while (size) {
        if (size < 8) return 0;
        const size_t len = read_u32(p + 4);
        if (len > size - 8) return 0;
        int k = 0;
        while (k < 5 && memcmp(p, tags[k], 4)) k++;
        if (k < 5) {                                                   /* unknown sections are skipped */
            if (body[k] || len % bytes[k]) return 0;
            body[k] = p + 8; count[k] = len / bytes[k];
        }
        p += 8 + len; size -= 8 + len;
    }
    for (int k = 0; k < 5; k++) if (!body[k] || !count[k]) return 0;
    t->node_count = count[0]; t->edge_count = count[1]; t->point_count = count[2]; t->water_count = count[3]; t->site_count = count[4];
    t->nodes = (VMapNode*)malloc(count[0] * sizeof(VMapNode));
    t->edges = (VMapEdge*)malloc(count[1] * sizeof(VMapEdge));
    t->points = (VMapNode*)malloc(count[2] * sizeof(VMapNode));
    t->water = (VMapWaterCell*)malloc(count[3] * sizeof(VMapWaterCell));
    t->sites = (VMapSite*)malloc(count[4] * sizeof(VMapSite));
    if (!t->nodes || !t->edges || !t->points || !t->water || !t->sites) { tactical_free(t); return 0; }
    for (size_t i = 0; i < count[0]; i++) {
        const unsigned char* r = body[0] + i * VMAP_NODE_BYTES;
        t->nodes[i].x = read_u16(r); t->nodes[i].y = read_u16(r + 2);
    }
    for (size_t i = 0; i < count[2]; i++) {
        const unsigned char* r = body[2] + i * VMAP_NODE_BYTES;
        t->points[i].x = read_u16(r); t->points[i].y = read_u16(r + 2);
    }
    for (size_t i = 0; i < count[1]; i++) {
        const unsigned char* r = body[1] + i * VMAP_EDGE_BYTES;
        VMapEdge* e = &t->edges[i];
        e->a = read_u32(r); e->b = read_u32(r + 4); e->point = read_u32(r + 8);
        e->points = read_u16(r + 12); e->length = read_u16(r + 14); e->bridge = read_u16(r + 16);
        e->road_class = r[18]; e->speed_class = r[19]; e->flags = r[20];
        if (e->a >= count[0] || e->b >= count[0] || e->points < 2 || e->point > count[2] || e->points > count[2] - e->point ||
            e->road_class >= VMAP_ROAD_CLASSES || e->speed_class >= VMAP_SPEED_CLASSES) { tactical_free(t); return 0; }
        if (e->bridge != VMAP_NO_BRIDGE && (size_t)e->bridge + 1 > t->bridge_count) t->bridge_count = (size_t)e->bridge + 1;
    }
    for (size_t i = 0; i < count[3]; i++) {
        const unsigned char* r = body[3] + i * VMAP_WATER_BYTES;
        VMapWaterCell* w = &t->water[i];
        w->cell = read_u32(r); w->flags = r[4]; w->bridge = read_u16(r + 6);
        if (w->cell >= (size_t)n * n || (i && w->cell <= t->water[i - 1].cell) ||
            (w->bridge != VMAP_NO_BRIDGE && w->bridge >= t->bridge_count)) { tactical_free(t); return 0; }
    }
    for (size_t i = 0; i < count[4]; i++) {
        const unsigned char* r = body[4] + i * VMAP_SITE_BYTES;
        VMapSite* s = &t->sites[i];
        s->x = read_u16(r); s->y = read_u16(r + 2); s->kind = r[4]; s->flags = r[5];
        s->heading = read_u16(r + 6); s->length = read_u16(r + 8); s->width = read_u16(r + 10);
        memcpy(s->name, r + 12, sizeof s->name); s->name[sizeof s->name - 1] = 0;
    }
    return 1;
}

int viper_vmap_load_memory(const void* data, size_t size) {
    const unsigned char* p = (const unsigned char*)data;
    if (!p || size < VMAP_HEADER || memcmp(p, "VMAP", 4)) { fprintf(stderr, "viper_vmap: not a .vmap terrain\n"); return 0; }
    uint32_t version, n; float cell, x0, y0, unit; double lat0, lon0;
    memcpy(&version, p + 4, 4); memcpy(&n, p + 8, 4); memcpy(&cell, p + 12, 4); memcpy(&x0, p + 16, 4); memcpy(&y0, p + 20, 4);
    memcpy(&lat0, p + 24, 8); memcpy(&lon0, p + 32, 8); memcpy(&unit, p + 40, 4);
    if (version < 1 || version > 3 || n < 2 || n > 8192 || !(cell > 0.0f) || !(unit > 0.0f)) {
        fprintf(stderr, "viper_vmap: unsupported header\n"); return 0;
    }
    const size_t cells = (size_t)n * n;
    const size_t dem_end = VMAP_HEADER + 2u * cells;
    size_t building_count = 0, road_count = 0;
    uint8_t* surface = NULL;
    VMapBuilding* buildings = NULL;
    VMapRoadSeg* roads = NULL;
    TacticalData tactical;
    memset(&tactical, 0, sizeof tactical);
    if (version == 1 && size != dem_end) return 0;
    if (version >= 2) {
        const size_t table_start = dem_end + cells + 8u;
        if (size < table_start) return 0;
        building_count = read_u32(p + table_start - 8u);
        road_count = read_u32(p + table_start - 4u);
        size_t remaining = size - table_start;
        if (building_count > remaining / VMAP_BUILDING_BYTES ||
            building_count > SIZE_MAX / sizeof(*buildings)) return 0;
        remaining -= building_count * VMAP_BUILDING_BYTES;
        if (road_count > SIZE_MAX / sizeof(*roads) ||
            (version == 2 ? (road_count != remaining / VMAP_ROAD_BYTES || remaining % VMAP_ROAD_BYTES)
                          : road_count > remaining / VMAP_ROAD_BYTES)) return 0;
        if (version == 3) {
            const size_t used = table_start + building_count * VMAP_BUILDING_BYTES + road_count * VMAP_ROAD_BYTES;
            if (!tactical_read(p + used, size - used, n, &tactical)) {
                fprintf(stderr, "viper_vmap: malformed tactical layers\n"); return 0;
            }
        }
        surface = (uint8_t*)malloc(cells);
        if (building_count) buildings = (VMapBuilding*)malloc(building_count * sizeof(*buildings));
        if (road_count) roads = (VMapRoadSeg*)malloc(road_count * sizeof(*roads));
        if (!surface || (building_count && !buildings) || (road_count && !roads)) {
            free(surface); free(buildings); free(roads); tactical_free(&tactical); return 0;
        }
        memcpy(surface, p + dem_end, cells);
        const unsigned char* record = p + table_start;
        for (size_t i = 0; i < building_count; i++, record += VMAP_BUILDING_BYTES) {
            VMapBuilding b = { read_u16(record), read_u16(record + 2), read_u16(record + 4),
                read_u16(record + 6), read_u16(record + 8), record[10], record[11], record[12] };
            buildings[i] = b;
        }
        for (size_t i = 0; i < road_count; i++, record += VMAP_ROAD_BYTES) {
            VMapRoadSeg road = { read_u16(record), read_u16(record + 2), read_u16(record + 4),
                read_u16(record + 6), record[8], record[9], record[10] };
            roads[i] = road;
        }
    }
    const int mb = VMAP_BLOCK, mn = ((int)n - 2) / mb + 1;
    float* h = (float*)malloc(sizeof(float) * (size_t)n * n);
    float* hmax = (float*)malloc(sizeof(float) * (size_t)mn * mn);
    if (!h || !hmax) {
        free(h); free(hmax); free(surface); free(buildings); free(roads); tactical_free(&tactical); return 0;
    }
    float top = 0.0f;
    for (size_t i = 0; i < (size_t)n * n; i++) {
        uint16_t q; memcpy(&q, p + VMAP_HEADER + 2 * i, 2);
        h[i] = q * unit; if (h[i] > top) top = h[i];
    }
    /* block (bi, bj) covers cells bi*mb .. bi*mb+mb-1, so the grid points bi*mb .. bi*mb+mb (bilinear stays under them) */
    for (int bi = 0; bi < mn; bi++) for (int bj = 0; bj < mn; bj++) {
        float m = -1e30f;
        for (int i = bi * mb; i <= bi * mb + mb && i < (int)n; i++)
            for (int j = bj * mb; j <= bj * mb + mb && j < (int)n; j++) if (h[(size_t)i * n + j] > m) m = h[(size_t)i * n + j];
        hmax[bi * mn + bj] = m;
    }
    free(g_heights); free(g_hmax);
    free(g_surface); free(g_buildings); free(g_roads);
    g_heights = h; g_hmax = hmax;
    g_surface = surface; g_buildings = buildings; g_roads = roads;
    tactical_free(&g_tactical);
    g_tactical = tactical;
    const uint32_t load_id = g_vmap.load_id + 1u;
    memset(&g_vmap, 0, sizeof g_vmap);
    g_vmap.load_id = load_id;
    g_vmap.node_count = g_tactical.node_count; g_vmap.nodes = g_tactical.nodes;
    g_vmap.edge_count = g_tactical.edge_count; g_vmap.edges = g_tactical.edges;
    g_vmap.point_count = g_tactical.point_count; g_vmap.points = g_tactical.points;
    g_vmap.water_count = g_tactical.water_count; g_vmap.water = g_tactical.water;
    g_vmap.site_count = g_tactical.site_count; g_vmap.sites = g_tactical.sites;
    g_vmap.bridge_count = g_tactical.bridge_count;
    g_vmap.n = (int)n; g_vmap.cell = cell; g_vmap.x0 = x0; g_vmap.y0 = y0; g_vmap.lat0 = lat0; g_vmap.lon0 = lon0; g_vmap.top = top;
    memcpy(g_vmap.name, p + 44, 63); memcpy(g_vmap.source, p + 108, 127);
    g_vmap.h = g_heights;
    g_vmap.surface = g_surface;
    g_vmap.building_count = building_count; g_vmap.buildings = g_buildings;
    g_vmap.road_count = road_count; g_vmap.roads = g_roads;
    ViperRealTerrain* R = &viper_real_terrain_host;
    R->h = g_heights; R->hmax = g_hmax; R->n = (int)n; R->mb = mb; R->mn = mn;
    R->cell = cell; R->x0 = x0; R->y0 = y0; R->top = top; R->surface = g_surface;
    g_loaded = 1;
    return 1;
}

int viper_vmap_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char* buf = size > 0 ? (unsigned char*)malloc((size_t)size) : 0;
    int ok = buf && fread(buf, 1, (size_t)size, f) == (size_t)size && viper_vmap_load_memory(buf, (size_t)size);
    free(buf); fclose(f);
    return ok;
}

const ViperVmap* viper_vmap(void) { return g_loaded ? &g_vmap : 0; }

void viper_world_use_vmap(ViperWorld* w) { viper_world_use_real(w); }

int viper_vmap_is_land(const ViperWorld* w, float x, float y) { return viper_real_is_land(w, x, y); }

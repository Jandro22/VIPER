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

int viper_vmap_load_memory(const void* data, size_t size) {
    const unsigned char* p = (const unsigned char*)data;
    if (!p || size < VMAP_HEADER || memcmp(p, "VMAP", 4)) { fprintf(stderr, "viper_vmap: not a .vmap terrain\n"); return 0; }
    uint32_t version, n; float cell, x0, y0, unit; double lat0, lon0;
    memcpy(&version, p + 4, 4); memcpy(&n, p + 8, 4); memcpy(&cell, p + 12, 4); memcpy(&x0, p + 16, 4); memcpy(&y0, p + 20, 4);
    memcpy(&lat0, p + 24, 8); memcpy(&lon0, p + 32, 8); memcpy(&unit, p + 40, 4);
    if ((version != 1 && version != 2) || n < 2 || n > 8192 || !(cell > 0.0f) || !(unit > 0.0f)) {
        fprintf(stderr, "viper_vmap: unsupported header\n"); return 0;
    }
    const size_t cells = (size_t)n * n;
    const size_t dem_end = VMAP_HEADER + 2u * cells;
    size_t building_count = 0, road_count = 0;
    uint8_t* surface = NULL;
    VMapBuilding* buildings = NULL;
    VMapRoadSeg* roads = NULL;
    if (version == 1 && size != dem_end) return 0;
    if (version == 2) {
        const size_t table_start = dem_end + cells + 8u;
        if (size < table_start) return 0;
        building_count = read_u32(p + table_start - 8u);
        road_count = read_u32(p + table_start - 4u);
        size_t remaining = size - table_start;
        if (building_count > remaining / VMAP_BUILDING_BYTES ||
            building_count > SIZE_MAX / sizeof(*buildings)) return 0;
        remaining -= building_count * VMAP_BUILDING_BYTES;
        if (road_count != remaining / VMAP_ROAD_BYTES || remaining % VMAP_ROAD_BYTES ||
            road_count > SIZE_MAX / sizeof(*roads)) return 0;
        surface = (uint8_t*)malloc(cells);
        if (building_count) buildings = (VMapBuilding*)malloc(building_count * sizeof(*buildings));
        if (road_count) roads = (VMapRoadSeg*)malloc(road_count * sizeof(*roads));
        if (!surface || (building_count && !buildings) || (road_count && !roads)) {
            free(surface); free(buildings); free(roads); return 0;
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
        free(h); free(hmax); free(surface); free(buildings); free(roads); return 0;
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
    memset(&g_vmap, 0, sizeof g_vmap);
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

/* viper_vmap.c - load a .vmap terrain (layout in tools/build_vmap.py) and place it in a world.  Host code only: the CUDA
 * simulator keeps its own terrain pool and does not see this file's terrain. */
#if !defined(__CUDACC__)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_vmap.h"
#include "viper_dynamics.h"

static ViperVmap g_vmap;
static float* g_heights;
static int g_loaded;

#define VMAP_HEADER (4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 4 + 64 + 128)

int viper_vmap_load_memory(const void* data, size_t size) {
    const unsigned char* p = (const unsigned char*)data;
    if (!p || size < VMAP_HEADER || memcmp(p, "VMAP", 4)) { fprintf(stderr, "viper_vmap: not a .vmap terrain\n"); return 0; }
    uint32_t version, n; float cell, x0, y0, unit; double lat0, lon0;
    memcpy(&version, p + 4, 4); memcpy(&n, p + 8, 4); memcpy(&cell, p + 12, 4); memcpy(&x0, p + 16, 4); memcpy(&y0, p + 20, 4);
    memcpy(&lat0, p + 24, 8); memcpy(&lon0, p + 32, 8); memcpy(&unit, p + 40, 4);
    if (version != 1 || n < 2 || n > 8192 || cell <= 0.0f || unit <= 0.0f) { fprintf(stderr, "viper_vmap: unsupported header\n"); return 0; }
    if (size != VMAP_HEADER + 2u * (size_t)n * n) { fprintf(stderr, "viper_vmap: wrong size\n"); return 0; }
    float* h = (float*)malloc(sizeof(float) * (size_t)n * n);
    if (!h) return 0;
    float top = 0.0f;
    for (size_t i = 0; i < (size_t)n * n; i++) {
        uint16_t q; memcpy(&q, p + VMAP_HEADER + 2 * i, 2);
        h[i] = q * unit; if (h[i] > top) top = h[i];
    }
    free(g_heights);
    g_heights = h;
    memset(&g_vmap, 0, sizeof g_vmap);
    g_vmap.n = (int)n; g_vmap.cell = cell; g_vmap.x0 = x0; g_vmap.y0 = y0; g_vmap.lat0 = lat0; g_vmap.lon0 = lon0; g_vmap.top = top;
    memcpy(g_vmap.name, p + 44, 63); memcpy(g_vmap.source, p + 108, 127);
    g_vmap.h = g_heights;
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

void viper_world_use_vmap(ViperWorld* w) {
    if (!g_loaded) return;
    w->terrain_id = 0; w->heightmap = g_vmap.h;
    w->hm_n = g_vmap.n; w->hm_cell = g_vmap.cell; w->hm_x0 = g_vmap.x0; w->hm_y0 = g_vmap.y0;
    w->hm_scale = 1.0f; w->ground_elev = 0.0f;
}

int viper_vmap_is_land(const ViperWorld* w, float x, float y) {
    return g_loaded && w->heightmap == g_vmap.h && viper_ground_height(w, x, y) > 2.0f;
}
#endif

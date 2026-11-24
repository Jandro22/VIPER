/* viper_terrain.c - shared 64-map terrain pool, 2D heightmap bilinear lookup, terrain-aware ray-marched line of sight.
 * Slot 0 is flat; slots 1..63 are pre-generated mountain/valley maps (65x65 cells of 2 km). An env stores only a slot id plus
 * (x0, y0, scale) in its ViperWorld - the maps themselves are one read-only 1.07 MB pool (CPU RAM / GPU global memory). */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

float viper_terrain_pool_data[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];   /* host copy (the CUDA build mirrors it into a __device__ array) */

const float* viper_terrain_slot(int id) {
    if (id < 0 || id >= VIPER_TERRAIN_POOL) id = 0;
#ifdef __CUDA_ARCH__
    return viper_terrain_pool_dev + (size_t)id * VIPER_TERRAIN_N * VIPER_TERRAIN_N;
#else
    return viper_terrain_pool_data + (size_t)id * VIPER_TERRAIN_N * VIPER_TERRAIN_N;
#endif
}

static float terrain_hash(uint32_t seed, int x, int y) {
    uint32_t h = seed ^ (uint32_t)x * 0x9E3779B9u ^ (uint32_t)y * 0x85EBCA6Bu;
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float terrain_noise(uint32_t seed, int x, int y, int step) {
    int x0 = (x / step) * step, y0 = (y / step) * step;
    float u = (float)(x - x0) / (float)step, v = (float)(y - y0) / (float)step;
    u = u * u * (3.0f - 2.0f * u); v = v * v * (3.0f - 2.0f * v);
    float a = terrain_hash(seed, x0, y0), b = terrain_hash(seed, x0 + step, y0);
    float c = terrain_hash(seed, x0, y0 + step), d = terrain_hash(seed, x0 + step, y0 + step);
    return (a * (1.0f - u) + b * u) * (1.0f - v) + (c * (1.0f - u) + d * u) * v;
}

static float terrain_ridge(uint32_t seed, int x, int y, int step) {
    float noise = 2.0f * terrain_noise(seed, x, y, step) - 1.0f;
    float ridge = 1.0f - fabsf(noise);
    return ridge * ridge;
}

/* fill one pool slot (host side only; the CUDA build copies the finished pool to the device) */
void viper_terrain_pool_init_slot(int id) {
#ifndef __CUDA_ARCH__
    float* m = viper_terrain_pool_data + (size_t)id * VIPER_TERRAIN_N * VIPER_TERRAIN_N;
    const int n = VIPER_TERRAIN_N;
    if (id <= 0) { for (int i = 0; i < n * n; i++) m[i] = 0.0f; return; }
    uint32_t seed = (uint32_t)id * 0x9E3779B1u ^ 0xA341316Cu;
    float raw[VIPER_TERRAIN_N * VIPER_TERRAIN_N];
    float lo = 1.0e30f, hi = -1.0e30f;
    const float cx = 0.5f * (float)(n - 1), cy = cx;
    for (int ix = 0; ix < n; ix++) for (int iy = 0; iy < n; iy++) {
        /* Ridged multifractal: 8 km, 6 km, and 4 km wavelengths at 2 km map spacing. */
        float r0 = terrain_ridge(seed, ix, iy, 4);
        float w = vclampf(r0 * 1.7f, 0.0f, 1.0f);
        float r1 = terrain_ridge(seed ^ 0xC8013EA4u, ix, iy, 3) * w;
        w = vclampf(r1 * 1.7f, 0.0f, 1.0f);
        float r2 = terrain_ridge(seed ^ 0xAD90777Du, ix, iy, 2) * w;
        float h = 0.55f * r0 + 0.30f * r1 + 0.15f * r2;

        /* Keep an 8 km flat runway basin, then smoothly meet the surrounding ranges by 20 km. */
        float dx = (float)ix - cx, dy = (float)iy - cy;
        float radius = sqrtf(dx * dx + dy * dy);
        float t = vclampf((radius - 4.0f) / 6.0f, 0.0f, 1.0f);
        float basin = t * t * (3.0f - 2.0f * t);
        h *= basin;
        raw[ix * n + iy] = h;
        if (h < lo) lo = h;
        if (h > hi) hi = h;
    }
    float range = hi - lo;
    if (range < 1.0e-6f) range = 1.0f;
    float relief = 2000.0f + 800.0f * terrain_hash(seed, 31, 47);
    for (int i = 0; i < n * n; i++) m[i] = relief * ((raw[i] - lo) / range);
#else
    (void)id;
#endif
}

void viper_terrain_pool_init(void) {
#ifndef __CUDA_ARCH__
    for (int id = 0; id < VIPER_TERRAIN_POOL; id++) viper_terrain_pool_init_slot(id);
#endif
}

static const float* world_hm(const ViperWorld* w) {
    return w->terrain_id > 0 ? viper_terrain_slot(w->terrain_id) : w->heightmap;
}

float viper_ground_height(const ViperWorld* w, float x, float y) {
    const float* h = world_hm(w);
    if (!h || w->hm_n < 2) return w->ground_elev;
    float fx = (x - w->hm_x0) / w->hm_cell, fy = (y - w->hm_y0) / w->hm_cell;
    float mx = (float)(w->hm_n - 1);
    fx = vclampf(fx, 0.0f, mx - 0.001f); fy = vclampf(fy, 0.0f, mx - 0.001f);
    int ix = (int)fx, iy = (int)fy;
    float u = fx - (float)ix, v = fy - (float)iy;
    int n = w->hm_n;
    float h00 = h[ix * n + iy], h01 = h[ix * n + iy + 1], h10 = h[(ix + 1) * n + iy], h11 = h[(ix + 1) * n + iy + 1];
    float sc = w->hm_scale > 0.0f ? w->hm_scale : 1.0f;
    return w->ground_elev + sc * ((h00 * (1 - u) + h10 * u) * (1 - v) + (h01 * (1 - u) + h11 * u) * v);
}

/* 1 if the segment a->b (NED) is unobstructed by terrain */
int viper_los_clear(const ViperWorld* w, Vec3 a, Vec3 b) {
    if (!world_hm(w)) {
        return (-a.z > w->ground_elev - 1.0f) && (-b.z > w->ground_elev - 1.0f);
    }
    for (int i = 1; i < 32; i++) {
        float t = (float)i * (1.0f / 32.0f);
        float x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t, z = a.z + (b.z - a.z) * t;
        if (-z < viper_ground_height(w, x, y) + 2.0f) return 0;
    }
    return 1;
}

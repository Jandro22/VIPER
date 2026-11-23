/* viper_terrain.c - 2D heightmap bilinear lookup + fixed 16-sample ray-marched line of sight. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

float viper_ground_height(const ViperWorld* w, float x, float y) {
    if (!w->heightmap || w->hm_n < 2) return w->ground_elev;
    float fx = (x - w->hm_x0) / w->hm_cell, fy = (y - w->hm_y0) / w->hm_cell;
    float mx = (float)(w->hm_n - 1);
    fx = vclampf(fx, 0.0f, mx - 0.001f); fy = vclampf(fy, 0.0f, mx - 0.001f);
    int ix = (int)fx, iy = (int)fy;
    float u = fx - (float)ix, v = fy - (float)iy;
    const float* h = w->heightmap;
    int n = w->hm_n;
    float h00 = h[ix * n + iy], h01 = h[ix * n + iy + 1], h10 = h[(ix + 1) * n + iy], h11 = h[(ix + 1) * n + iy + 1];
    return w->ground_elev + (h00 * (1 - u) + h10 * u) * (1 - v) + (h01 * (1 - u) + h11 * u) * v;
}

/* 1 if the segment a->b (NED) is unobstructed by terrain */
int viper_los_clear(const ViperWorld* w, Vec3 a, Vec3 b) {
    if (!w->heightmap) {
        return (-a.z > w->ground_elev - 1.0f) && (-b.z > w->ground_elev - 1.0f);
    }
    for (int i = 1; i < 16; i++) {
        float t = (float)i * (1.0f / 16.0f);
        float x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t, z = a.z + (b.z - a.z) * t;
        if (-z < viper_ground_height(w, x, y) + 2.0f) return 0;
    }
    return 1;
}

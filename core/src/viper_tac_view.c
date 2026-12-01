/* viper_tac_view.c - see viper_tac_view.h.  Compiled for the CPU and, through gen_device_src.py, for CUDA.  Every number
 * here is a game assumption (docs/PHYSICS_SOURCES.md section 8). */
#include <math.h>
#include <string.h>
#include "viper_tac_view.h"

/*                                          wheeled tracked foot    bog     optical  ir    radar  cover */
static const ViperBiome VIEW_BIOMES[10] = {
    /* water          */ { { 0.00f, 0.00f, 0.00f }, 0.00f, { 1.00f, 1.00f, 1.00f }, 0.00f },
    /* beach, cliff   */ { { 0.35f, 0.55f, 0.60f }, 0.02f, { 1.00f, 1.00f, 0.90f }, 0.20f },
    /* moor, heath    */ { { 0.45f, 0.70f, 0.80f }, 0.05f, { 0.85f, 0.85f, 0.80f }, 0.15f },
    /* grass, farm    */ { { 0.70f, 0.85f, 0.95f }, 0.02f, { 0.90f, 0.95f, 0.90f }, 0.10f },
    /* forest         */ { { 0.15f, 0.30f, 0.65f }, 0.03f, { 0.15f, 0.35f, 0.45f }, 0.45f },
    /* urban          */ { { 0.50f, 0.45f, 0.90f }, 0.00f, { 0.30f, 0.50f, 0.30f }, 0.50f },
    /* primary road   */ { { 1.00f, 1.00f, 1.00f }, 0.00f, { 1.00f, 1.00f, 1.00f }, 0.00f },
    /* secondary road */ { { 1.00f, 1.00f, 1.00f }, 0.00f, { 1.00f, 1.00f, 1.00f }, 0.00f },
    /* runway         */ { { 1.00f, 1.00f, 1.00f }, 0.00f, { 1.00f, 1.00f, 1.00f }, 0.00f },
    /* inland water   */ { { 0.00f, 0.00f, 0.00f }, 0.00f, { 1.00f, 1.00f, 1.00f }, 0.00f },
};
static const float VIEW_CROSS_COUNTRY[3] = { 12.0f, 11.0f, 1.4f };      /* m/s on good level ground */
static const float VIEW_SLOPE_LIMIT[3] = { 18.0f, 30.0f, 40.0f };       /* degrees */
static const float VIEW_FORD_FACTOR[3] = { 0.30f, 0.50f, 0.40f };
static const float VIEW_STREAM_FACTOR[3] = { 0.00f, 0.30f, 0.40f };     /* a stream away from any ford */
static const float VIEW_BUILDING_COVER[4] = { 0.75f, 0.70f, 0.45f, 0.30f };   /* by style: civic, house, industrial, hangar */
static const float VIEW_INSIDE_SEEN[3] = { 0.10f, 0.20f, 0.30f };

const ViperBiome* viper_biome(int c) { return &VIEW_BIOMES[c >= 0 && c < 10 ? c : 0]; }

int viper_view_bridge_down(const ViperBridges* b, int bridge) {
    return b && bridge >= 0 && bridge < VIPER_MAX_BRIDGES && (b->down[bridge >> 5] >> (bridge & 31) & 1u);
}

/* grid coordinates: cell (i, j) is the square of side `cell` centred on grid point (i, j) */
long viper_view_cell(const ViperTacView* v, float x, float y) {
    const float a = (x - v->x0) / v->cell + 0.5f, b = (y - v->y0) / v->cell + 0.5f;
    if (!(a >= 0.0f && b >= 0.0f && a < (float)v->n && b < (float)v->n)) return -1;
    return (long)(int)a * v->n + (int)b;
}

float viper_view_cell_speed(const ViperTacView* v, const ViperBridges* b, long c, int move) {
    if (c < 0) return 0.0f;
    const int surface = v->surface[c] & 15, water = v->water ? v->water[c] : 0;
    /* a road carries the mover over: by a culvert or causeway, or by a bridge that still stands */
    if ((water & VMAP_WATER_CROSSING) && !(v->bridge[c] != VMAP_NO_BRIDGE && viper_view_bridge_down(b, v->bridge[c])))
        return VIEW_CROSS_COUNTRY[move];
    const int open = surface == VMAP_WATER || surface == VMAP_INLAND_WATER;
    if (open || (water & (VMAP_WATER_RIVER | VMAP_WATER_CANAL)))
        return (water & VMAP_WATER_FORD) ? VIEW_CROSS_COUNTRY[move] * VIEW_FORD_FACTOR[move] : 0.0f;
    const float slope = (float)v->slope[c], limit = VIEW_SLOPE_LIMIT[move];
    if (slope > limit) return 0.0f;
    float s = VIEW_CROSS_COUNTRY[move] * VIEW_BIOMES[surface < 10 ? surface : 0].speed[move];
    s *= 1.0f - 0.8f * (slope > 5.0f ? (slope - 5.0f) / (limit - 5.0f) : 0.0f);
    if (water & VMAP_WATER_STREAM) s *= (water & VMAP_WATER_FORD) ? VIEW_FORD_FACTOR[move] : VIEW_STREAM_FACTOR[move];
    return s;
}

/* distance from a point to a footprint (0 inside); x, y relative to grid cell [0][0] */
static float view_footprint(const VMapBuilding* b, float x, float y) {
    const float yaw = (float)b->yaw * (6.2831853f / 256.0f), c = cosf(yaw), s = sinf(yaw);
    const float north = x - (float)b->cx, east = y - (float)b->cy;
    const float u = fabsf(c * north + s * east) - (float)b->half_x, w = fabsf(c * east - s * north) - (float)b->half_y;
    const float p = u > 0.0f ? u : 0.0f, q = w > 0.0f ? w : 0.0f;
    return sqrtf(p * p + q * q);
}

/* the nearest footprint within `reach` (at most VIPER_BESIDE_M) of a point, -1 if none; *distance 0 inside */
long viper_view_building(const ViperTacView* v, float x, float y, float reach, float* distance) {
    long best = -1; float least = reach;
    const float rx = x - v->x0, ry = y - v->y0;
    const int i = (int)floorf(rx / VIPER_INDEX_CELL_M), j = (int)floorf(ry / VIPER_INDEX_CELL_M), g = v->index_n;
    if (!v->index_at || i < 0 || j < 0 || i >= g || j >= g) return -1;
    for (uint32_t k = v->index_at[(size_t)i * g + j]; k < v->index_at[(size_t)i * g + j + 1]; k++) {
        const float d = view_footprint(&v->buildings[v->index_item[k]], rx, ry);
        if (d <= least) {
            if (best >= 0 && d == least && v->buildings[v->index_item[k]].height <= v->buildings[best].height) continue;
            best = (long)v->index_item[k]; least = d;
        }
    }
    if (best >= 0 && distance) *distance = least;
    return best;
}

ViperCover viper_view_cover(const ViperTacView* v, float x, float y) {
    ViperCover out;
    memset(&out, 0, sizeof out);
    out.building = -1;
    float d = 0.0f;
    const long k = viper_view_building(v, x, y, VIPER_BESIDE_M, &d);
    const long c = viper_view_cell(v, x, y);
    out.cover = c < 0 ? 0.0f : VIEW_BIOMES[(v->surface[c] & 15) < 10 ? (v->surface[c] & 15) : 0].cover;
    if (k >= 0) {
        const VMapBuilding* b = &v->buildings[k];
        out.building = (int32_t)k; out.inside = d <= 0.0f; out.beside = d > 0.0f; out.style = b->style; out.height = b->height;
        const float stops = VIEW_BUILDING_COVER[b->style < 4 ? b->style : 1] * (d <= 0.0f ? 1.0f : 0.5f);
        if (stops > out.cover) out.cover = stops;
    }
    return out;
}

float viper_view_seen(const ViperTacView* v, float x, float y, int band) {
    const long c = viper_view_cell(v, x, y);
    float f = c < 0 ? 1.0f : VIEW_BIOMES[(v->surface[c] & 15) < 10 ? (v->surface[c] & 15) : 0].seen[band];
    float d = 1.0f;
    if (viper_view_building(v, x, y, 0.0f, &d) >= 0 && VIEW_INSIDE_SEEN[band] < f) f = VIEW_INSIDE_SEEN[band];
    return f;
}

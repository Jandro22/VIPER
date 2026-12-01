/* viper_tactical.c - see viper_tactical.h.  Every number here is a game assumption (docs/PHYSICS_SOURCES.md section 8). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "viper_tac_view.h"

#define INDEX_CELL_M VIPER_INDEX_CELL_M
#define NODE_CELL_M  500.0f           /* road node index */

static const float ROAD_SPEED[VIPER_MOVE_CLASSES][VMAP_SPEED_CLASSES] = {
    { 22.0f, 16.0f, 11.0f, 6.0f }, { 17.0f, 14.0f, 10.0f, 7.0f }, { 1.5f, 1.5f, 1.5f, 1.3f } };
#define ROAD_FORD_FACTOR 0.5f

struct ViperTactical {
    const ViperVmap* map;
    uint32_t load_id;
    int n;
    float cell, x0, y0;
    uint8_t* slope;                   /* n * n degrees */
    uint8_t* water;                   /* n * n VMAP_WATER_* bits (NULL before version 3) */
    uint16_t* bridge;                 /* n * n */
    int index_n; uint32_t *index_at, *index_item;       /* buildings by 80 m cell (CSR) */
    ViperTacView view;
    int node_n; uint32_t *node_at, *node_item;          /* road nodes by 500 m cell */
    uint32_t *adj_at, *adj_edge;                        /* edges at each node */
};

float viper_road_speed(ViperMove move, int speed_class) {
    return ROAD_SPEED[move][speed_class >= 0 && speed_class < VMAP_SPEED_CLASSES ? speed_class : VMAP_SPEED_ROUGH];
}
void viper_bridge_set(ViperBridges* b, int bridge, int destroyed) {
    if (bridge < 0 || bridge >= VIPER_MAX_BRIDGES) return;
    if (destroyed) b->down[bridge >> 5] |= 1u << (bridge & 31);
    else b->down[bridge >> 5] &= ~(1u << (bridge & 31));
}
int viper_bridge_down(const ViperBridges* b, int bridge) { return viper_view_bridge_down(b, bridge); }

/* ------------------------------------------------------------------ building */
static int live(const ViperTactical* t) { return t && t->map->load_id == t->load_id; }

/* Horn's 3 x 3 slope of the heights */
static void build_slope(ViperTactical* t) {
    const int n = t->n;
    const float* h = t->map->h;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        const int u = i > 0 ? i - 1 : i, d = i < n - 1 ? i + 1 : i, l = j > 0 ? j - 1 : j, r = j < n - 1 ? j + 1 : j;
        const float north = (h[(size_t)d * n + l] + 2.0f * h[(size_t)d * n + j] + h[(size_t)d * n + r]
                             - h[(size_t)u * n + l] - 2.0f * h[(size_t)u * n + j] - h[(size_t)u * n + r]) / (8.0f * t->cell);
        const float east = (h[(size_t)u * n + r] + 2.0f * h[(size_t)i * n + r] + h[(size_t)d * n + r]
                            - h[(size_t)u * n + l] - 2.0f * h[(size_t)i * n + l] - h[(size_t)d * n + l]) / (8.0f * t->cell);
        t->slope[(size_t)i * n + j] = (uint8_t)(atanf(sqrtf(north * north + east * east)) * 57.29578f + 0.5f);
    }
}

/* items grouped by square cell: at[c] .. at[c + 1] index item[].  Two passes of the same walk. */
static int grid_of(int cells, float at_m) { int g = (int)(cells / at_m) + 1; return g < 1 ? 1 : g; }

static int build_buildings(ViperTactical* t) {
    const ViperVmap* m = t->map;
    const float extent = (t->n - 1) * t->cell;
    const int g = t->index_n = grid_of((int)extent, INDEX_CELL_M);
    t->index_at = (uint32_t*)calloc((size_t)g * g + 1, sizeof(uint32_t));
    if (!t->index_at) return 0;
    for (int pass = 0; pass < 2; pass++) {
        for (size_t k = 0; k < m->building_count; k++) {
            const VMapBuilding* b = &m->buildings[k];
            const float reach = hypotf((float)b->half_x, (float)b->half_y) + VIPER_BESIDE_M + 4.0f;
            int i0 = (int)((b->cx - reach) / INDEX_CELL_M), i1 = (int)((b->cx + reach) / INDEX_CELL_M);
            int j0 = (int)((b->cy - reach) / INDEX_CELL_M), j1 = (int)((b->cy + reach) / INDEX_CELL_M);
            if (i0 < 0) i0 = 0;
            if (j0 < 0) j0 = 0;
            for (int i = i0; i <= i1 && i < g; i++) for (int j = j0; j <= j1 && j < g; j++) {
                if (!pass) t->index_at[(size_t)i * g + j + 1]++;
                else t->index_item[t->index_at[(size_t)i * g + j]++] = (uint32_t)k;
            }
        }
        if (!pass) {
            for (size_t c = 0; c < (size_t)g * g; c++) t->index_at[c + 1] += t->index_at[c];
            t->index_item = (uint32_t*)malloc(((size_t)t->index_at[(size_t)g * g] + 1) * sizeof(uint32_t));
            if (!t->index_item) return 0;
        }
    }
    memmove(t->index_at + 1, t->index_at, (size_t)g * g * sizeof(uint32_t));       /* the fill moved each start to its end */
    t->index_at[0] = 0;
    return 1;
}

static int build_roads(ViperTactical* t) {
    const ViperVmap* m = t->map;
    if (!m->node_count) return 1;
    const float extent = (t->n - 1) * t->cell;
    const int g = t->node_n = grid_of((int)extent, NODE_CELL_M);
    t->node_at = (uint32_t*)calloc((size_t)g * g + 1, sizeof(uint32_t));
    t->node_item = (uint32_t*)malloc(m->node_count * sizeof(uint32_t));
    t->adj_at = (uint32_t*)calloc(m->node_count + 1, sizeof(uint32_t));
    t->adj_edge = (uint32_t*)malloc(2 * m->edge_count * sizeof(uint32_t));
    if (!t->node_at || !t->node_item || !t->adj_at || !t->adj_edge) return 0;
    for (int pass = 0; pass < 2; pass++) {
        for (size_t k = 0; k < m->node_count; k++) {
            int i = (int)(m->nodes[k].x / NODE_CELL_M), j = (int)(m->nodes[k].y / NODE_CELL_M);
            if (i >= g) i = g - 1;
            if (j >= g) j = g - 1;
            if (!pass) t->node_at[(size_t)i * g + j + 1]++;
            else t->node_item[t->node_at[(size_t)i * g + j]++] = (uint32_t)k;
        }
        for (size_t e = 0; e < m->edge_count; e++) {
            const uint32_t end[2] = { m->edges[e].a, m->edges[e].b };
            for (int s = 0; s < 2; s++) {
                if (!pass) t->adj_at[end[s] + 1]++;
                else t->adj_edge[t->adj_at[end[s]]++] = (uint32_t)e;
            }
        }
        if (!pass) {
            for (size_t c = 0; c < (size_t)g * g; c++) t->node_at[c + 1] += t->node_at[c];
            for (size_t k = 0; k < m->node_count; k++) t->adj_at[k + 1] += t->adj_at[k];
        }
    }
    memmove(t->node_at + 1, t->node_at, (size_t)g * g * sizeof(uint32_t));
    memmove(t->adj_at + 1, t->adj_at, m->node_count * sizeof(uint32_t));
    t->node_at[0] = 0; t->adj_at[0] = 0;
    return 1;
}

ViperTactical* viper_tactical_open(const ViperVmap* m) {
    if (!m || !m->surface || m->bridge_count > VIPER_MAX_BRIDGES) return 0;
    ViperTactical* t = (ViperTactical*)calloc(1, sizeof *t);
    if (!t) return 0;
    t->map = m; t->load_id = m->load_id; t->n = m->n; t->cell = m->cell; t->x0 = m->x0; t->y0 = m->y0;
    const size_t cells = (size_t)m->n * m->n;
    t->slope = (uint8_t*)malloc(cells);
    if (!t->slope) { viper_tactical_close(t); return 0; }
    build_slope(t);
    if (m->water_count) {
        t->water = (uint8_t*)calloc(cells, 1);
        t->bridge = (uint16_t*)malloc(cells * sizeof(uint16_t));
        if (!t->water || !t->bridge) { viper_tactical_close(t); return 0; }
        memset(t->bridge, 0xFF, cells * sizeof(uint16_t));
        for (size_t k = 0; k < m->water_count; k++) {
            t->water[m->water[k].cell] = m->water[k].flags;
            t->bridge[m->water[k].cell] = m->water[k].bridge;
        }
    }
    if (!build_buildings(t) || !build_roads(t)) { viper_tactical_close(t); return 0; }
    ViperTacView* v = &t->view;
    v->n = t->n; v->cell = t->cell; v->x0 = t->x0; v->y0 = t->y0;
    v->surface = m->surface; v->slope = t->slope; v->water = t->water; v->bridge = t->bridge;
    v->buildings = m->buildings; v->index_at = t->index_at; v->index_item = t->index_item; v->index_n = t->index_n;
    return t;
}

const ViperTacView* viper_tactical_view(const ViperTactical* t) { return live(t) ? &t->view : 0; }

void viper_tactical_close(ViperTactical* t) {
    if (!t) return;
    free(t->slope); free(t->water); free(t->bridge); free(t->index_at); free(t->index_item);
    free(t->node_at); free(t->node_item); free(t->adj_at); free(t->adj_edge); free(t);
}

/* ------------------------------------------------------------------ the ground */
static long cell_at(const ViperTactical* t, float x, float y) { return live(t) ? viper_view_cell(&t->view, x, y) : -1; }

int viper_tac_surface(const ViperTactical* t, float x, float y) {
    const long c = cell_at(t, x, y);
    return c < 0 ? VMAP_WATER : t->map->surface[c] & 15;
}
int viper_tac_slope(const ViperTactical* t, float x, float y) { const long c = cell_at(t, x, y); return c < 0 ? 0 : t->slope[c]; }
int viper_tac_water(const ViperTactical* t, float x, float y) { const long c = cell_at(t, x, y); return c < 0 || !t->water ? 0 : t->water[c]; }
int viper_tac_bridge_at(const ViperTactical* t, float x, float y) {
    const long c = cell_at(t, x, y);
    return c < 0 || !t->water || t->bridge[c] == VMAP_NO_BRIDGE ? -1 : t->bridge[c];
}

float viper_tac_speed(const ViperTactical* t, const ViperBridges* b, float x, float y, ViperMove move) {
    return live(t) ? viper_view_cell_speed(&t->view, b, cell_at(t, x, y), move) : 0.0f;
}

int viper_tac_passable(const ViperTactical* t, const ViperBridges* b, float ax, float ay, float bx, float by, ViperMove move,
                       float blocked[2]) {
    if (!live(t)) { if (blocked) { blocked[0] = ax; blocked[1] = ay; } return 0; }
    /* every cell the segment touches, in order (a corner counts for both cells beside it) */
    const float u0 = (ax - t->x0) / t->cell + 0.5f, v0 = (ay - t->y0) / t->cell + 0.5f;
    const float u1 = (bx - t->x0) / t->cell + 0.5f, v1 = (by - t->y0) / t->cell + 0.5f;
    int i = (int)floorf(u0), j = (int)floorf(v0);
    const int iend = (int)floorf(u1), jend = (int)floorf(v1), si = u1 > u0 ? 1 : -1, sj = v1 > v0 ? 1 : -1;
    const float du = fabsf(u1 - u0), dv = fabsf(v1 - v0);
    const float di = du > 1.0e-9f ? 1.0f / du : 1.0e30f, dj = dv > 1.0e-9f ? 1.0f / dv : 1.0e30f;
    float ti = du > 1.0e-9f ? (si > 0 ? (float)i + 1.0f - u0 : u0 - (float)i) * di : 1.0e30f;
    float tj = dv > 1.0e-9f ? (sj > 0 ? (float)j + 1.0f - v0 : v0 - (float)j) * dj : 1.0e30f;
    const int steps = abs(iend - i) + abs(jend - j);
#define ENTER(I, J) do { \
        const long c_ = (I) < 0 || (J) < 0 || (I) >= t->n || (J) >= t->n ? -1 : (long)(I) * t->n + (J); \
        if (viper_view_cell_speed(&t->view, b, c_, move) <= 0.0f) { \
            if (blocked) { blocked[0] = t->x0 + (float)(I) * t->cell; blocked[1] = t->y0 + (float)(J) * t->cell; } \
            return 0; } } while (0)
    ENTER(i, j);
    for (int k = 0; k < steps && (i != iend || j != jend); k++) {
        if (i != iend && j != jend && fabsf(ti - tj) < 1.0e-5f) {
            ENTER(i + si, j); ENTER(i, j + sj);
            i += si; j += sj; ti += di; tj += dj; k++;
        } else if (j == jend || (i != iend && ti < tj)) { i += si; ti += di; }
        else { j += sj; tj += dj; }
        ENTER(i, j);
    }
#undef ENTER
    return 1;
}

/* ------------------------------------------------------------------ buildings */
static long nearest_building(const ViperTactical* t, float x, float y, float reach, float* distance) {
    return live(t) ? viper_view_building(&t->view, x, y, reach, distance) : -1;
}

ViperCover viper_tac_cover(const ViperTactical* t, float x, float y) {
    if (!live(t)) { ViperCover none; memset(&none, 0, sizeof none); none.building = -1; return none; }
    return viper_view_cover(&t->view, x, y);
}

int viper_tac_street_clear(const ViperTactical* t, float ax, float ay, float bx, float by, float half_width) {
    if (!live(t)) return 0;
    const float reach = half_width < VIPER_BESIDE_M ? half_width : VIPER_BESIDE_M;
    const float length = hypotf(bx - ax, by - ay);
    const int steps = (int)length + 1;                                     /* a sample at least every metre */
    for (int k = 0; k <= steps; k++) {
        const float s = (float)k / (float)steps;
        if (nearest_building(t, ax + (bx - ax) * s, ay + (by - ay) * s, reach, 0) >= 0) return 0;
    }
    return 1;
}

float viper_tac_seen(const ViperTactical* t, float x, float y, ViperBand band) { return live(t) ? viper_view_seen(&t->view, x, y, band) : 1.0f; }

/* ------------------------------------------------------------------ roads */
void viper_tac_node(const ViperTactical* t, int node, float* x, float* y) {
    if (!live(t) || node < 0 || (size_t)node >= t->map->node_count) { *x = 0.0f; *y = 0.0f; return; }
    *x = t->x0 + (float)t->map->nodes[node].x; *y = t->y0 + (float)t->map->nodes[node].y;
}

int viper_tac_nearest_node(const ViperTactical* t, float x, float y) {
    if (!live(t) || !t->node_at) return -1;
    const float rx = x - t->x0, ry = y - t->y0;
    const int g = t->node_n;
    int ci = (int)floorf(rx / NODE_CELL_M), cj = (int)floorf(ry / NODE_CELL_M);
    ci = ci < 0 ? 0 : (ci >= g ? g - 1 : ci); cj = cj < 0 ? 0 : (cj >= g ? g - 1 : cj);
    int best = -1; float least = 1.0e30f;
    for (int ring = 0; ring < g; ring++) {
        for (int i = ci - ring; i <= ci + ring; i++) for (int j = cj - ring; j <= cj + ring; j++) {
            if (i < 0 || j < 0 || i >= g || j >= g || (abs(i - ci) != ring && abs(j - cj) != ring)) continue;
            for (uint32_t k = t->node_at[(size_t)i * g + j]; k < t->node_at[(size_t)i * g + j + 1]; k++) {
                const VMapNode* q = &t->map->nodes[t->node_item[k]];
                const float d = hypotf((float)q->x - rx, (float)q->y - ry);
                if (d < least) { least = d; best = (int)t->node_item[k]; }
            }
        }
        /* nothing in a farther ring can beat a node already nearer than the ring's inner edge (for a point on the grid) */
        if (best >= 0 && least <= (float)ring * NODE_CELL_M) break;
    }
    return best;
}

typedef struct { float f; uint32_t node; } HeapItem;

size_t viper_route_scratch_bytes(const ViperTactical* t) {
    if (!live(t)) return 0;
    const size_t nodes = t->map->node_count, edges = t->map->edge_count;
    return nodes * (sizeof(float) + sizeof(uint32_t) + 1u) + (2u * edges + 2u) * sizeof(HeapItem);
}

static void heap_push(HeapItem* h, size_t* n, float f, uint32_t node) {
    size_t i = (*n)++;
    while (i && h[(i - 1) / 2].f > f) { h[i] = h[(i - 1) / 2]; i = (i - 1) / 2; }
    h[i].f = f; h[i].node = node;
}

static HeapItem heap_pop(HeapItem* h, size_t* n) {
    const HeapItem top = h[0], last = h[--(*n)];
    size_t i = 0;
    for (;;) {
        size_t k = 2 * i + 1;
        if (k >= *n) break;
        if (k + 1 < *n && h[k + 1].f < h[k].f) k++;
        if (h[k].f >= last.f) break;
        h[i] = h[k]; i = k;
    }
    if (*n) h[i] = last;
    return top;
}

int viper_route(const ViperTactical* t, const ViperBridges* b, ViperMove move, int from, int to, void* scratch,
                uint32_t* edges, int max_edges, ViperRoute* out) {
    if (out) memset(out, 0, sizeof *out);
    if (!live(t) || !t->adj_at || !scratch || from < 0 || to < 0 || (size_t)from >= t->map->node_count ||
        (size_t)to >= t->map->node_count) return 0;
    const ViperVmap* m = t->map;
    const size_t nodes = m->node_count;
    float* cost = (float*)scratch;                         /* best time to each node so far */
    uint32_t* came = (uint32_t*)(cost + nodes);            /* the edge that gave it */
    HeapItem* heap = (HeapItem*)(came + nodes);
    uint8_t* done = (uint8_t*)(heap + 2u * m->edge_count + 2u);
    for (size_t k = 0; k < nodes; k++) cost[k] = 1.0e30f;
    memset(done, 0, nodes);
    float fastest = 0.0f;
    for (int s = 0; s < VMAP_SPEED_CLASSES; s++) if (ROAD_SPEED[move][s] > fastest) fastest = ROAD_SPEED[move][s];
    const float tx = (float)m->nodes[to].x, ty = (float)m->nodes[to].y;
    size_t n = 0;
    cost[from] = 0.0f;
    heap_push(heap, &n, 0.0f, (uint32_t)from);
    while (n) {
        const uint32_t at = heap_pop(heap, &n).node;
        if (done[at]) continue;
        done[at] = 1;
        if (at == (uint32_t)to) break;
        for (uint32_t k = t->adj_at[at]; k < t->adj_at[at + 1]; k++) {
            const VMapEdge* e = &m->edges[t->adj_edge[k]];
            if (e->bridge != VMAP_NO_BRIDGE && viper_bridge_down(b, e->bridge)) continue;
            const uint32_t next = e->a == at ? e->b : e->a;
            if (done[next]) continue;
            float v = ROAD_SPEED[move][e->speed_class];
            if (e->flags & VMAP_EDGE_FORD) v *= ROAD_FORD_FACTOR;
            /* lengths and node positions are each rounded to whole metres: never cost an edge below the straight line between
             * its ends, which keeps the straight-line estimate consistent */
            const float direct = hypotf((float)m->nodes[next].x - (float)m->nodes[at].x, (float)m->nodes[next].y - (float)m->nodes[at].y);
            const float c = cost[at] + ((float)e->length > direct ? (float)e->length : direct) / v;
            if (c < cost[next]) {
                cost[next] = c; came[next] = t->adj_edge[k];
                heap_push(heap, &n, c + hypotf((float)m->nodes[next].x - tx, (float)m->nodes[next].y - ty) / fastest, next);
            }
        }
    }
    if (!done[to]) return 0;
    int count = 0; float metres = 0.0f;
    for (uint32_t at = (uint32_t)to; at != (uint32_t)from; count++) {
        const VMapEdge* e = &m->edges[came[at]];
        metres += (float)e->length;
        at = e->a == at ? e->b : e->a;
    }
    if (edges) {
        int k = count;
        for (uint32_t at = (uint32_t)to; at != (uint32_t)from;) {
            const VMapEdge* e = &m->edges[came[at]];
            if (--k < max_edges) edges[k] = came[at];
            at = e->a == at ? e->b : e->a;
        }
    }
    if (out) { out->edges = count; out->seconds = cost[to]; out->metres = metres; }
    return 1;
}

/* ------------------------------------------------------------------ places */
const VMapSite* viper_site(const ViperVmap* m, int kind, const char* name) {
    if (!m) return 0;
    for (size_t k = 0; k < m->site_count; k++)
        if (m->sites[k].kind == kind && (!name || !strcmp(m->sites[k].name, name))) return &m->sites[k];
    return 0;
}

void viper_site_position(const ViperVmap* m, const VMapSite* s, float* x, float* y) {
    *x = m->x0 + (float)s->x; *y = m->y0 + (float)s->y;
}

/* viper_vmap.h - real-world terrain from a .vmap file (tools/build_vmap.py): a square local metric grid, x north and y east
 * in metres from the area's centre, which is the simulator's NED frame.  Beyond the grid the world is the grid's edge
 * value, so an island file gives an island in open sea.  One terrain is loaded per process and shared read-only. */
#ifndef VIPER_VMAP_H
#define VIPER_VMAP_H
#include <stddef.h>
#include "viper_types.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    VMAP_WATER, VMAP_BEACH_CLIFF, VMAP_MOOR_HEATH, VMAP_GRASS_FARM,
    VMAP_FOREST, VMAP_URBAN, VMAP_ROAD_PRIMARY, VMAP_ROAD_SECONDARY,
    VMAP_RUNWAY, VMAP_INLAND_WATER
} VMapSurfaceClass;

/* Unsigned coordinates use metres relative to (x0, y0) in NED. */
typedef struct {
    uint16_t cx, cy, half_x, half_y, base_z;
    uint8_t yaw, height, style;
} VMapBuilding;

typedef struct {
    uint16_t x0, y0, x1, y1;
    uint8_t width, road_class, flags;
} VMapRoadSeg;

enum { VMAP_ROAD_BRIDGE = 1, VMAP_ROAD_APRON = 2 };

/* ---- version 3: the tactical layers (tools/vmap_tactical.py), read by viper_tactical.h.  The file keeps the version 2
 * payload unchanged and appends sections "NODE", "EDGE", "GEOM", "WATR" and "SITE": tag[4], u32 bytes, records. ---- */
#define VMAP_NO_BRIDGE 0xFFFFu
enum { VMAP_PRIMARY, VMAP_SECONDARY, VMAP_TRACK, VMAP_ROAD_CLASSES };                 /* road class of a graph edge */
enum { VMAP_SPEED_FAST, VMAP_SPEED_MEDIUM, VMAP_SPEED_SLOW, VMAP_SPEED_ROUGH, VMAP_SPEED_CLASSES };
enum { VMAP_EDGE_BRIDGE = 1, VMAP_EDGE_FORD = 2 };
enum { VMAP_WATER_RIVER = 1, VMAP_WATER_STREAM = 2, VMAP_WATER_CANAL = 4, VMAP_WATER_FORD = 8, VMAP_WATER_CROSSING = 16 };
enum { VMAP_SITE_AIRFIELD = 1, VMAP_SITE_RUNWAY, VMAP_SITE_PORT, VMAP_SITE_TOWN, VMAP_SITE_VILLAGE, VMAP_SITE_JUNCTION };
enum { VMAP_SITE_DISUSED = 1, VMAP_SITE_UNPAVED = 2 };

typedef struct { uint16_t x, y; } VMapNode;                        /* a road junction or way end; also a polyline point */
typedef struct {
    uint32_t a, b;                  /* end nodes */
    uint32_t point;                 /* first of its polyline points (from a to b, ends included) */
    uint16_t points, length;        /* their number; length, m */
    uint16_t bridge;                /* the bridge it belongs to, or VMAP_NO_BRIDGE */
    uint8_t road_class, speed_class, flags;
} VMapEdge;
typedef struct {                    /* a grid cell with water on it, sorted by cell */
    uint32_t cell;                  /* row (north) * n + column (east) */
    uint8_t flags;                  /* VMAP_WATER_*; CROSSING: a road crosses here */
    uint16_t bridge;                /* the bridge that carries the crossing, VMAP_NO_BRIDGE if it cannot be brought down */
} VMapWaterCell;
typedef struct {
    uint16_t x, y;
    uint8_t kind, flags;            /* VMAP_SITE_* */
    uint16_t heading, length, width; /* runways and airfields (their longest runway): degrees from north 0..179, m */
    char name[28];
} VMapSite;

typedef struct {
    int n;                  /* n x n cells */
    float cell;             /* m */
    float x0, y0;           /* NED of cell [0][0] */
    double lat0, lon0;      /* the centre, degrees */
    float top;              /* highest point, m */
    char name[64], source[128];
    const float* h;         /* n * n heights, m, row = x (north) */
    const uint8_t* surface; /* NULL for v1; class in low nibble */
    size_t building_count, road_count;
    const VMapBuilding* buildings;
    const VMapRoadSeg* roads;
    /* version 3; all zero for older files */
    size_t node_count, edge_count, point_count, water_count, site_count, bridge_count;
    const VMapNode* nodes;
    const VMapEdge* edges;
    const VMapNode* points;
    const VMapWaterCell* water;
    const VMapSite* sites;
    uint32_t load_id;       /* changes with every load, so that indexes built from one terrain are not used with another */
} ViperVmap;

int  viper_vmap_load(const char* path);                    /* 1 on success; replaces any terrain loaded before */
int  viper_vmap_load_memory(const void* data, size_t size);
const ViperVmap* viper_vmap(void);                         /* NULL until a terrain is loaded */
/* put the loaded terrain into a world (no-op without one): terrain_id VIPER_TERRAIN_REAL, grid size and placement, sea level
 * elsewhere, and exact line of sight over a curved Earth (los_mode 1).  Same as viper_world_use_real. */
void viper_world_use_vmap(ViperWorld* w);
/* 1 if (x, y) NED is land on the loaded terrain */
int  viper_vmap_is_land(const ViperWorld* w, float x, float y);
#ifdef __cplusplus
}
#endif
#endif

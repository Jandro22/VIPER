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

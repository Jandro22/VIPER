/* viper_tactical.h - the ground's meaning to a unit on it: what kind of land a point is and what that does to movement,
 * to being seen and to taking cover; slope; water barriers, fords and bridges that can be destroyed; buildings; a road
 * router; and named places.  Read from a loaded .vmap (viper_vmap.h).  Slope, surface and buildings work on version 2
 * files; water, roads and sites need version 3.
 *
 * Host code (nothing in the simulator calls it yet).  A ViperTactical is built once from a terrain and only read after
 * that, so threads and environments can share it; what changes during a battle (which bridges are down) is the caller's
 * ViperBridges.  Positions are NED metres, x north and y east.  Every factor is this simulator's own assumption
 * (docs/PHYSICS_SOURCES.md). */
#ifndef VIPER_TACTICAL_H
#define VIPER_TACTICAL_H
#include "viper_vmap.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { VIPER_MOVE_WHEELED, VIPER_MOVE_TRACKED, VIPER_MOVE_FOOT, VIPER_MOVE_CLASSES } ViperMove;
typedef enum { VIPER_BAND_OPTICAL, VIPER_BAND_IR, VIPER_BAND_RADAR, VIPER_BANDS } ViperBand;

typedef struct {
    float speed[VIPER_MOVE_CLASSES];   /* multiplier on cross-country speed */
    float bog;                         /* chance per km that a vehicle bogs down */
    float seen[VIPER_BANDS];           /* multiplier on a sensor's detection range against a ground unit here */
    float cover;                       /* share of blast and fragment effect the ground itself stops */
} ViperBiome;
/* the table, by surface class (VMapSurfaceClass); an unknown class is water */
const ViperBiome* viper_biome(int surface_class);

/* which bridges are destroyed: one per world, zeroed = all standing */
#define VIPER_MAX_BRIDGES 2048
typedef struct { uint32_t down[VIPER_MAX_BRIDGES / 32]; } ViperBridges;
void viper_bridge_set(ViperBridges* b, int bridge, int destroyed);
int  viper_bridge_down(const ViperBridges* b, int bridge);             /* b may be NULL: all standing */

typedef struct ViperTactical ViperTactical;
/* NULL without a surface layer, with more than VIPER_MAX_BRIDGES bridges, or out of memory.  The terrain must stay loaded:
 * after another load the object answers as if the map were all sea and has no roads. */
ViperTactical* viper_tactical_open(const ViperVmap* m);
void viper_tactical_close(ViperTactical* t);

/* ---- the ground at a point (outside the grid: sea) ---- */
int   viper_tac_surface(const ViperTactical* t, float x, float y);     /* VMapSurfaceClass */
int   viper_tac_slope(const ViperTactical* t, float x, float y);       /* whole degrees */
int   viper_tac_water(const ViperTactical* t, float x, float y);       /* VMAP_WATER_* bits of the cell */
int   viper_tac_bridge_at(const ViperTactical* t, float x, float y);   /* the bridge carrying a crossing here, else -1 */
/* cross-country speed in m/s; 0 = cannot be entered (water without a standing bridge, ford or other crossing, or too steep) */
float viper_tac_speed(const ViperTactical* t, const ViperBridges* b, float x, float y, ViperMove move);
/* 1 if the straight line can be moved along; else 0 with the first cell that stops it (blocked may be NULL) */
int   viper_tac_passable(const ViperTactical* t, const ViperBridges* b, float ax, float ay, float bx, float by, ViperMove move,
                         float blocked[2]);

/* ---- buildings, cover and concealment ---- */
typedef struct {
    int32_t building;                  /* the building (viper_vmap()->buildings), -1 if none is inside or beside */
    uint8_t inside, beside, style;     /* beside: within VIPER_BESIDE_M of its wall */
    float height;
    float cover;                       /* share of blast and fragment effect stopped here: the better of building and ground */
} ViperCover;
#define VIPER_BESIDE_M 5.0f
ViperCover viper_tac_cover(const ViperTactical* t, float x, float y);
/* 1 if a vehicle of this half width can pass along the line without touching a building footprint */
int   viper_tac_street_clear(const ViperTactical* t, float ax, float ay, float bx, float by, float half_width);
/* multiplier on a sensor's detection range against a ground unit at the point */
float viper_tac_seen(const ViperTactical* t, float x, float y, ViperBand band);

/* ---- roads (version 3) ---- */
void  viper_tac_node(const ViperTactical* t, int node, float* x, float* y);
int   viper_tac_nearest_node(const ViperTactical* t, float x, float y);        /* -1 without a road graph */
typedef struct { int edges; float seconds, metres; } ViperRoute;
size_t viper_route_scratch_bytes(const ViperTactical* t);
/* the quickest road route for this kind of mover, avoiding destroyed bridges (A*).  1 if one exists: its edges, from
 * `from` to `to`, are written to edges[0 .. max_edges - 1] (as many as fit; edges may be NULL).  0 if there is none.
 * scratch: viper_route_scratch_bytes() bytes, one per thread. */
int   viper_route(const ViperTactical* t, const ViperBridges* b, ViperMove move, int from, int to, void* scratch,
                  uint32_t* edges, int max_edges, ViperRoute* out);
float viper_road_speed(ViperMove move, int speed_class);                       /* m/s */

/* ---- named places (version 3) ---- */
/* the first site of this kind (VMAP_SITE_*) and name; name NULL: the first of the kind.  NULL if none */
const VMapSite* viper_site(const ViperVmap* m, int kind, const char* name);
void  viper_site_position(const ViperVmap* m, const VMapSite* s, float* x, float* y);

#ifdef __cplusplus
}
#endif
#endif

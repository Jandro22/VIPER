/* viper_tac_view.h - the tactical terrain as plain arrays, and the point queries on them, compiled for the CPU and, through
 * gen_device_src.py, for CUDA.  viper_tactical.h builds a view on the host and offers the same queries; a GPU library
 * copies the arrays to the device and points a view of its own at them. */
#ifndef VIPER_TAC_VIEW_H
#define VIPER_TAC_VIEW_H
#include "viper_tactical.h"
#ifdef __cplusplus
extern "C" {
#endif

#define VIPER_INDEX_CELL_M 80.0f      /* building index */

typedef struct {
    int n;                            /* grid cells a side */
    float cell, x0, y0;
    const uint8_t* surface;           /* n * n, VMapSurfaceClass in the low nibble */
    const uint8_t* slope;             /* n * n, whole degrees */
    const uint8_t* water;             /* n * n VMAP_WATER_* bits, NULL before map version 3 */
    const uint16_t* bridge;           /* n * n */
    const VMapBuilding* buildings;
    const uint32_t* index_at;         /* index_n * index_n + 1 */
    const uint32_t* index_item;
    int index_n;
} ViperTacView;

const ViperTacView* viper_tactical_view(const ViperTactical* t);       /* host only; NULL after another load */
long  viper_view_cell(const ViperTacView* v, float x, float y);                          /* -1 outside the grid */
int   viper_view_bridge_down(const ViperBridges* b, int bridge);
float viper_view_cell_speed(const ViperTacView* v, const ViperBridges* b, long cell, int move);
long  viper_view_building(const ViperTacView* v, float x, float y, float reach, float* distance);   /* -1 none */
ViperCover viper_view_cover(const ViperTacView* v, float x, float y);
float viper_view_seen(const ViperTacView* v, float x, float y, int band);

#ifdef __cplusplus
}
#endif
#endif

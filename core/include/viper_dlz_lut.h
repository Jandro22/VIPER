/* viper_dlz_lut.h - Pk-versus-range lookup table for the fire control computer (design doc 4.3).
 * Built by batched CUDA flyouts through the real viper_weapons.c code path (tools/build_dlz_lut.cu); the file header records
 * the source key (tools/dlz_key.h), the seed and the sample count.  tests/test_dlz_drift.c fails when the key differs, when
 * re-flown cells drift from the table, or when a fixed set of flyouts no longer ends where it did (core/data/dlz_fingerprint.bin). */
#ifndef VIPER_DLZ_LUT_H
#define VIPER_DLZ_LUT_H
#include "viper_types.h"

#define DLZ_VERSION 1
#define DLZ_NWPN 2          /* 0 radar AAM, 1 IR AAM */
#define DLZ_NM   8          /* launch Mach */
#define DLZ_NA   8          /* launch altitude */
#define DLZ_NASP 8          /* target aspect: 0 = hot (head-on) ... 180 = tail */
#define DLZ_NDH  5          /* target altitude minus shooter altitude */
#define DLZ_NCLS 4          /* defender class */
#define DLZ_NR   12         /* range knots */
#define DLZ_SIZE (DLZ_NWPN * DLZ_NM * DLZ_NA * DLZ_NASP * DLZ_NDH * DLZ_NCLS * DLZ_NR)

enum { DLZ_DEF_NONE = 0, DLZ_DEF_NOTCH, DLZ_DEF_NOTCH_CM, DLZ_DEF_EVASIVE };

typedef struct {
    char     magic[4];                  /* "VDLZ" */
    uint32_t version, dims[7], seed, samples;
    char     source_key[48];            /* tools/dlz_key.h: what the table was made from */
} ViperDlzHeader;

#ifdef __cplusplus
extern "C" {
#endif
extern float viper_dlz_table[DLZ_SIZE];          /* host copy */
float viper_dlz_axis(int axis, int i);           /* 0 mach, 1 alt, 2 aspect (deg), 3 dalt */
float viper_dlz_range(int wpn, int i);           /* range knot, m */
int   viper_dlz_index(int wpn, int im, int ia, int ias, int idh, int cls, int ir);
float viper_dlz_pk(int wpn, float mach, float alt, float aspect_deg, float dalt, int cls, float range);
float viper_dlz_r50(int wpn, float mach, float alt, float aspect_deg, float dalt, int cls);   /* furthest range with Pk >= 0.5 (0 if none) */
int   viper_dlz_load(const char* path);          /* host: 1 on success */
int   viper_dlz_load_memory(const void* data, unsigned long long size);   /* host: the same file image held in memory */
int   viper_dlz_loaded(void);
const ViperDlzHeader* viper_dlz_header(void);
/* one flyout through viper_weapons.c: returns 1 if the proximity fuze fired on the target (e is scratch space) */
int   viper_dlz_flyout(ViperEnv* e, int wpn, float mach, float alt, float aspect_deg, float dalt, int cls, float range, uint32_t seed);
float viper_dlz_missile_pk(int wpn);             /* warhead Pk applied to an intercept */
#ifdef __cplusplus
}
#endif
#endif

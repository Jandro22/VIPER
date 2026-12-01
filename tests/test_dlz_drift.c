/* test_dlz_drift.c - DLZ staleness gate (design doc 4.3), on the CPU.  The table is stale if any of these fails:
 *   1. source key: the missile constants, table layout, flyout definition and builder sampling are the ones it was made
 *      from (tools/dlz_key.h).  Other weapons code (ground defences, bombs, logging) is not part of the key;
 *   2. fingerprint: 512 fixed flyouts through the current code end where they did when the table was made
 *      (core/data/dlz_fingerprint.bin: hit or miss, flight time and final missile position), which catches a change to the
 *      guidance, motor, drag, fuze, countermeasure or defender code wherever it lives;
 *   3. 200 random table knots re-flown: mean |dPk| <= 0.05 and no knot off by more than 0.15.
 * usage (from the repository root): test_dlz_drift [cells=200] [samples=128]
 *        test_dlz_drift --stamp      after building a new table: write the fingerprint, then check */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "viper_env.h"
#include "viper_alloc.h"
#include "viper_dlz_lut.h"
#include "../tools/dlz_key.h"

#define FP_N 512
#define FP_PATH "core/data/dlz_fingerprint.bin"
typedef struct { float hit, age, x, y, z; } Print;

static void knot_of(int idx, int* wpn, int* im, int* ia, int* ias, int* idh, int* cls, int* ir) {
    *ir = idx % DLZ_NR; idx /= DLZ_NR;
    *cls = idx % DLZ_NCLS; idx /= DLZ_NCLS;
    *idh = idx % DLZ_NDH; idx /= DLZ_NDH;
    *ias = idx % DLZ_NASP; idx /= DLZ_NASP;
    *ia = idx % DLZ_NA; idx /= DLZ_NA;
    *im = idx % DLZ_NM; idx /= DLZ_NM;
    *wpn = idx;
}

static int fly(ViperEnv* e, int knot, unsigned seed) {
    int w, im, ia, is, ih, c, ir;
    knot_of(knot, &w, &im, &ia, &is, &ih, &c, &ir);
    return viper_dlz_flyout(e, w, viper_dlz_axis(0, im), viper_dlz_axis(1, ia), viper_dlz_axis(2, is), viper_dlz_axis(3, ih), c,
                            viper_dlz_range(w, ir), seed);
}

static void fingerprint(Print* out) {
    ViperEnv* e = (ViperEnv*)viper_calloc64(1, sizeof(ViperEnv));
    unsigned x = 123456789u;
    for (int n = 0; n < FP_N; n++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        memset(e, 0, sizeof(*e));
        out[n].hit = (float)fly(e, (int)(x % (unsigned)DLZ_SIZE), 7000001u + (unsigned)n * 104729u);
        const MissileState* m = &e->missiles[0];
        out[n].age = m->age; out[n].x = m->pos.x; out[n].y = m->pos.y; out[n].z = m->pos.z;
    }
    viper_free64(e);
}

int main(int argc, char** argv) {
    const int stamp = argc > 1 && !strcmp(argv[1], "--stamp");
    const int cells = argc > 1 && !stamp ? atoi(argv[1]) : 200, samples = argc > 2 ? atoi(argv[2]) : 128;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ drift: table missing (run tools/build_dlz.ps1, Linux: scripts/build_dlz.sh)  FAIL\n"); return 1; }
    const ViperDlzHeader* h = viper_dlz_header();
    char key[48] = { 0 };
    const int key_ok = dlz_source_key(key) && !strncmp(key, h->source_key, sizeof(h->source_key));
    printf("[DLZ drift]  table key %.20s  current %.20s  seed %u samples %u\n", h->source_key, key, h->seed, h->samples);

    static Print now[FP_N], ref[FP_N];
    fingerprint(now);
    if (stamp) {
        FILE* f = fopen(FP_PATH, "wb");
        if (!f || fwrite(now, sizeof(Print), FP_N, f) != FP_N) { printf("DLZ drift: cannot write %s  FAIL\n", FP_PATH); return 1; }
        fclose(f);
        printf("  wrote %s\n", FP_PATH);
    }
    int moved = FP_N;
    FILE* f = fopen(FP_PATH, "rb");
    if (f && fread(ref, sizeof(Print), FP_N, f) == FP_N) {
        moved = 0;
        for (int n = 0; n < FP_N; n++) {
            const float dx = now[n].x - ref[n].x, dy = now[n].y - ref[n].y, dz = now[n].z - ref[n].z;
            moved += now[n].hit != ref[n].hit || fabsf(now[n].age - ref[n].age) > 0.15f || dx * dx + dy * dy + dz * dz > 25.0f * 25.0f;
        }
    }
    if (f) fclose(f);
    const int print_ok = moved <= FP_N / 100;
    printf("  fingerprint: %d of %d flyouts end differently (limit %d)\n", moved, FP_N, FP_N / 100);

    int* knot = (int*)malloc(sizeof(int) * (size_t)cells);
    float* diff = (float*)malloc(sizeof(float) * (size_t)cells);
    unsigned x = 987654321u;
    for (int c = 0; c < cells; c++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; knot[c] = (int)(x % (unsigned)DLZ_SIZE); }
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        ViperEnv* e = (ViperEnv*)viper_calloc64(1, sizeof(ViperEnv));
        int c;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (c = 0; c < cells; c++) {
            int hits = 0, wpn = knot[c] / (DLZ_SIZE / DLZ_NWPN);
            for (int s = 0; s < samples; s++) hits += fly(e, knot[c], 0x51u + (unsigned)(c * 100003 + s * 7919));
            diff[c] = fabsf(viper_dlz_missile_pk(wpn) * (float)hits / (float)samples - viper_dlz_table[knot[c]]);
        }
        viper_free64(e);
    }
    float mean = 0, mx = 0; int over = 0;
    for (int c = 0; c < cells; c++) { mean += diff[c]; if (diff[c] > mx) mx = diff[c]; over += diff[c] > 0.15f; }
    mean /= cells;
    printf("  cells %d x %d flyouts: mean |dPk| = %.4f (limit 0.05), max = %.4f (limit 0.15), cells over 0.15: %d\n", cells, samples, mean, mx, over);
    const int ok = key_ok && print_ok && mean <= 0.05f && mx <= 0.15f;
    if (!key_ok || !print_ok)
        printf("  %s: rebuild with tools/build_dlz.ps1 (Linux: scripts/build_dlz.sh)\n",
               !key_ok ? "the table's sources changed" : "missiles fly differently from when the table was made");
    printf("DLZ drift: %s\n", ok ? "PASS" : "FAIL");
    free(knot); free(diff);
    return ok ? 0 : 1;
}

/* test_dlz_drift.c - DLZ staleness gate (design doc 4.3): 200 random table knots re-flown on the CPU through the current
 * viper_weapons.c.  Fails if mean |dPk| > 0.05 or any knot differs by more than 0.15, or if the table was built from a
 * different weapons.c.  usage: test_dlz_drift [cells=200] [samples=128] */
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
#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

int main(int argc, char** argv) {
    int cells = argc > 1 ? atoi(argv[1]) : 200, samples = argc > 2 ? atoi(argv[2]) : 128;
    if (!viper_dlz_load("core/data/dlz_lut.bin") && !viper_dlz_load("../core/data/dlz_lut.bin")) { printf("DLZ drift: table missing (run tools/build_dlz.ps1, Linux: scripts/build_dlz.sh)  FAIL\n"); return 1; }
    const ViperDlzHeader* h = viper_dlz_header();
    char hash[64] = { 0 };
    FILE* p = popen("git hash-object core/src/viper_weapons.c", "r");
    if (p) { if (!fgets(hash, sizeof(hash), p)) hash[0] = 0; pclose(p); }
    hash[strcspn(hash, "\r\n")] = 0;
    int hash_ok = hash[0] && !strcmp(hash, h->weapons_hash);
    printf("[DLZ drift]  table weapons.c %.12s  current %.12s  seed %u samples %u\n", h->weapons_hash, hash[0] ? hash : "(git unavailable)", h->seed, h->samples);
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
            int idx = knot[c];
            int ir = idx % DLZ_NR; idx /= DLZ_NR;
            int cls = idx % DLZ_NCLS; idx /= DLZ_NCLS;
            int idh = idx % DLZ_NDH; idx /= DLZ_NDH;
            int ias = idx % DLZ_NASP; idx /= DLZ_NASP;
            int ia = idx % DLZ_NA; idx /= DLZ_NA;
            int im = idx % DLZ_NM; idx /= DLZ_NM;
            int wpn = idx, hits = 0;
            for (int s = 0; s < samples; s++)
                hits += viper_dlz_flyout(e, wpn, viper_dlz_axis(0, im), viper_dlz_axis(1, ia), viper_dlz_axis(2, ias), viper_dlz_axis(3, idh), cls,
                                         viper_dlz_range(wpn, ir), 0x51u + (unsigned)(c * 100003 + s * 7919));
            float pk = viper_dlz_missile_pk(wpn) * (float)hits / (float)samples;
            diff[c] = fabsf(pk - viper_dlz_table[knot[c]]);
        }
        viper_free64(e);
    }
    float mean = 0, mx = 0; int over = 0;
    for (int c = 0; c < cells; c++) { mean += diff[c]; if (diff[c] > mx) mx = diff[c]; over += diff[c] > 0.15f; }
    mean /= cells;
    printf("  cells %d x %d flyouts: mean |dPk| = %.4f (limit 0.05), max = %.4f (limit 0.15), cells over 0.15: %d\n", cells, samples, mean, mx, over);
    int ok = hash_ok && mean <= 0.05f && mx <= 0.15f;
    if (!hash_ok) printf("  weapons.c hash differs from the table: rebuild with tools/build_dlz.ps1 (Linux: scripts/build_dlz.sh)\n");
    printf("DLZ drift: %s\n", ok ? "PASS" : "FAIL");
    free(knot); free(diff);
    return ok ? 0 : 1;
}

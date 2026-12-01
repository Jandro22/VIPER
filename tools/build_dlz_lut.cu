// build_dlz_lut.cu - build core/data/dlz_lut.bin: Pk versus range from batched flyouts through the REAL viper_weapons.c code
// path (device copy of core/src, see bindings/cuda/gen_device_src.py) against the defender classes NONE, NOTCH, NOTCH+CM and
// EVASIVE.  Run from the repository root (the table records the source key of tools/dlz_key.h).
// usage: build_dlz_lut.exe <out.bin> [samples per knot = 128] [seed = 20261125]
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_dlz_lut.h"
#include "dlz_key.h"

__device__ float viper_terrain_pool_dev[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];
__device__ float viper_dlz_table_dev[DLZ_SIZE];
__device__ ViperRealTerrain viper_real_terrain_dev;      // named by gen/viper_terrain.c; flyouts use the flat pool only
#include "gen/viper_aero.c"
#include "gen/viper_gear.c"
#include "gen/viper_flcs.c"
#include "gen/viper_physics.c"
#include "gen/viper_terrain.c"
#include "gen/viper_traffic.c"
#include "gen/viper_rf.c"
#include "gen/viper_sensors.c"
#include "gen/viper_weapons.c"
#include "gen/viper_sam.c"
#include "gen/viper_dlz.c"
#include "gen/viper_fpec.c"
#include "gen/viper_fcc.c"
#include "gen/viper_scenarios.c"
#include "gen/viper_autopilot.c"
#include "gen/viper_env.c"

__global__ void k_fly(ViperEnv* envs, int n, long long first, int samples, unsigned seed, unsigned* hits) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    long long job = first + t;
    long long knot = job / samples;
    if (knot >= DLZ_SIZE) return;
    int s = (int)(job % samples);
    int idx = (int)knot;
    int ir = idx % DLZ_NR; idx /= DLZ_NR;
    int cls = idx % DLZ_NCLS; idx /= DLZ_NCLS;
    int idh = idx % DLZ_NDH; idx /= DLZ_NDH;
    int ias = idx % DLZ_NASP; idx /= DLZ_NASP;
    int ia = idx % DLZ_NA; idx /= DLZ_NA;
    int im = idx % DLZ_NM; idx /= DLZ_NM;
    int wpn = idx;
    // common random numbers across range knots and defender classes of one geometry: smoother curves
    unsigned sd = seed + (unsigned)(((((wpn * DLZ_NM + im) * DLZ_NA + ia) * DLZ_NASP + ias) * DLZ_NDH + idh) * 131 + s * 7919 + 1);
    int hit = viper_dlz_flyout(&envs[t], wpn, viper_dlz_axis(0, im), viper_dlz_axis(1, ia), viper_dlz_axis(2, ias), viper_dlz_axis(3, idh),
                               cls, viper_dlz_range(wpn, ir), sd);
    if (hit) atomicAdd(&hits[knot], 1u);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s out.bin [samples] [seed]\n", argv[0]); return 2; }
    int samples = argc > 2 ? atoi(argv[2]) : 128;
    unsigned seed = argc > 3 ? (unsigned)strtoul(argv[3], 0, 10) : 20261125u;
    char key[48];
    if (samples <= 0 || !dlz_source_key(key)) return 2;
    if (cudaDeviceSetLimit(cudaLimitStackSize, 16384) != cudaSuccess) { fprintf(stderr, "stack limit failed\n"); return 1; }
    const int batch = 8192;
    ViperEnv* envs = 0; unsigned* dhits = 0;
    if (cudaMalloc(&envs, sizeof(ViperEnv) * (size_t)batch) != cudaSuccess || cudaMalloc(&dhits, sizeof(unsigned) * DLZ_SIZE) != cudaSuccess) {
        fprintf(stderr, "device allocation failed (%zu bytes per env)\n", sizeof(ViperEnv)); return 1;
    }
    cudaMemset(envs, 0, sizeof(ViperEnv) * (size_t)batch);
    cudaMemset(dhits, 0, sizeof(unsigned) * DLZ_SIZE);
    long long total = (long long)DLZ_SIZE * samples;
    printf("DLZ build: %d knots x %d samples = %lld flyouts, batch %d\n", DLZ_SIZE, samples, total, batch);
    for (long long first = 0, k = 0; first < total; first += batch, k++) {
        k_fly<<<(batch + 63) / 64, 64>>>(envs, batch, first, samples, seed, dhits);
        if (k % 64 == 63 || first + batch >= total) {
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) { fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(err)); return 1; }
        }
        if (k % 200 == 199) { printf("  %.0f%%\n", 100.0 * (double)(first + batch) / (double)total); fflush(stdout); }
    }
    static unsigned hits[DLZ_SIZE];
    cudaMemcpy(hits, dhits, sizeof(hits), cudaMemcpyDeviceToHost);
    for (int i = 0; i < DLZ_SIZE; i++) {
        int wpn = i / (DLZ_SIZE / DLZ_NWPN);
        viper_dlz_table[i] = viper_dlz_missile_pk(wpn) * (float)hits[i] / (float)samples;
    }
    ViperDlzHeader h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "VDLZ", 4); h.version = DLZ_VERSION;
    h.dims[0] = DLZ_NWPN; h.dims[1] = DLZ_NM; h.dims[2] = DLZ_NA; h.dims[3] = DLZ_NASP; h.dims[4] = DLZ_NDH; h.dims[5] = DLZ_NCLS; h.dims[6] = DLZ_NR;
    h.seed = seed; h.samples = (uint32_t)samples;
    strncpy(h.source_key, key, sizeof(h.source_key) - 1);
    FILE* f = fopen(argv[1], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[1]); return 1; }
    fwrite(&h, sizeof(h), 1, f); fwrite(viper_dlz_table, sizeof(float), DLZ_SIZE, f); fclose(f);
    // summary: mean Pk per weapon and defender class
    for (int w = 0; w < DLZ_NWPN; w++) {
        printf("  weapon %d mean Pk by defender class:", w);
        for (int c = 0; c < DLZ_NCLS; c++) {
            double s = 0; long n = 0;
            for (int i = w * (DLZ_SIZE / DLZ_NWPN); i < (w + 1) * (DLZ_SIZE / DLZ_NWPN); i++) if ((i / DLZ_NR) % DLZ_NCLS == c) { s += viper_dlz_table[i]; n++; }
            printf(" %.3f", s / n);
        }
        printf("\n");
    }
    printf("wrote %s (source key %s)\n", argv[1], h.source_key);
    return 0;
}

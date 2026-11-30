// viper_cuda.cu - GPU port of the libviper physics hot path (one CUDA thread = one jet).
// The device code is the SAME C source as core/src (see gen_device_src.py), annotated __host__ __device__.
// Exposes a plain C API (ctypes-friendly) that operates on raw device pointers owned by PyTorch tensors.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

__device__ float viper_terrain_pool_dev[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];   // referenced by viper_terrain.c; this physics-only library flies flat or caller-supplied terrain
__device__ ViperRealTerrain viper_real_terrain_dev;      // referenced by viper_terrain.c too; no real terrain in this library

// generated, annotated copies of the physics sources (single translation unit)
#include "gen/viper_aero.c"
#include "gen/viper_gear.c"
#include "gen/viper_flcs.c"
#include "gen/viper_physics.c"
#include "gen/viper_terrain.c"

__global__ void k_step_jets(JetState* jets, const ViperCmd* cmds, ViperWorld world, int n, int substeps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    JetState j = jets[i];
    ViperCmd c = cmds[i];
    for (int k = 0; k < substeps; k++) viper_jet_step(&j, &c, &world, VIPER_PHYS_DT);
    jets[i] = j;
}

#ifdef _WIN32
#define VEXPORT extern "C" __declspec(dllexport)
#else
#define VEXPORT extern "C"
#endif

VEXPORT int viper_cuda_step_jets(void* jets_dev, const void* cmds_dev, int n, int substeps, float max_g, void* stream) {
    ViperWorld w;
    viper_world_default(&w);
    w.preset.max_g = max_g;
    int threads = 128, blocks = (n + threads - 1) / threads;
    k_step_jets<<<blocks, threads, 0, (cudaStream_t)stream>>>((JetState*)jets_dev, (const ViperCmd*)cmds_dev, w, n, substeps);
    return (int)cudaGetLastError();
}

VEXPORT int viper_cuda_sizeof_jet(void) { return (int)sizeof(JetState); }
VEXPORT int viper_cuda_sizeof_cmd(void) { return (int)sizeof(ViperCmd); }

// ---- host-side helpers (same annotated code compiled for the CPU) used by the equivalence test ----
VEXPORT void viper_cuda_spawn_air(void* jets, int n, float alt, float speed, unsigned seed) {
    JetState* J = (JetState*)jets;
    unsigned s = seed ? seed : 1u;
    for (int i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u; float a = (float)(s >> 8) / 16777216.0f;
        s = s * 1664525u + 1013904223u; float b = (float)(s >> 8) / 16777216.0f;
        viper_jet_spawn_air(&J[i], 0.0f, 0.0f, alt + 1500.0f * a, 6.2831853f * b, speed * (0.8f + 0.4f * b));
    }
}

VEXPORT void viper_cuda_step_jets_cpu(void* jets, const void* cmds, int n, int substeps, float max_g) {
    ViperWorld w;
    viper_world_default(&w);
    w.preset.max_g = max_g;
    JetState* J = (JetState*)jets; const ViperCmd* C = (const ViperCmd*)cmds;
    for (int i = 0; i < n; i++) {
        ViperCmd c = C[i];
        for (int k = 0; k < substeps; k++) viper_jet_step(&J[i], &c, &w, VIPER_PHYS_DT);
    }
}

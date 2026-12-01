// viper_cuda_helo.cu - the helicopter mission (core/include/viper_helo_env.h) on the GPU: one thread steps one environment.
// A library of its own, so work on it does not rebuild the jet simulator.  Device code is derived from core/src/*.c by
// gen_device_src.py.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_helo_env.h"

__device__ float viper_terrain_pool_dev[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];
__device__ ViperRealTerrain viper_real_terrain_dev;
#include "gen/viper_aero.c"
#include "gen/viper_gear.c"
#include "gen/viper_flcs.c"
#include "gen/viper_physics.c"
#include "gen/viper_terrain.c"
#include "gen/viper_rf.c"
#include "gen/viper_helo.c"
#include "gen/viper_helo_env.c"
#include "../../core/src/viper_vmap.c"

#ifdef _WIN32
#define VEXPORT extern "C" __declspec(dllexport)
#else
#define VEXPORT extern "C"
#endif

VEXPORT int viper_cuda_helo_sizeof(void) { return (int)sizeof(ViperHeloEnv); }
VEXPORT unsigned viper_cuda_helo_schema(void) { return viper_helo_schema_hash(); }

// load the real terrain on the host (episodes are made there too) and mirror heights, maxima and surface classes
VEXPORT int viper_cuda_helo_setup(const char* vmap_path) {
    viper_terrain_pool_init();
    if (cudaMemcpyToSymbol(viper_terrain_pool_dev, viper_terrain_pool_data, sizeof(viper_terrain_pool_data)) != cudaSuccess) return -1;
    if (!viper_vmap_load(vmap_path)) return -2;
    const ViperRealTerrain* R = &viper_real_terrain_host;
    const size_t cells = (size_t)R->n * R->n, blocks = (size_t)R->mn * R->mn;
    float *h = 0, *m = 0; uint8_t* s = 0;
    if (cudaMalloc(&h, cells * sizeof(float)) != cudaSuccess || cudaMalloc(&m, blocks * sizeof(float)) != cudaSuccess) return -3;
    if (R->surface && cudaMalloc(&s, cells) != cudaSuccess) return -3;
    if (cudaMemcpy(h, R->h, cells * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(m, R->hmax, blocks * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        (s && cudaMemcpy(s, R->surface, cells, cudaMemcpyHostToDevice) != cudaSuccess)) return -4;
    ViperRealTerrain D = *R; D.h = h; D.hmax = m; D.surface = s;
    if (cudaMemcpyToSymbol(viper_real_terrain_dev, &D, sizeof D) != cudaSuccess) return -5;
    return (int)cudaDeviceSetLimit(cudaLimitStackSize, 16384);
}

// host path: make N environments with the same code, then the trainer copies them to the device and binds its buffers
struct HeloBuffers { float* obs; unsigned char* mask; int32_t* act; float* rew; unsigned char *term, *trunc; };
__host__ __device__ static void bind_one(ViperHeloEnv* e, HeloBuffers b, int i) {
    e->observations = b.obs + (size_t)i * VIPER_HELO_OBS_DIM; e->masks = b.mask + (size_t)i * VIPER_HELO_MASK_DIM;
    e->actions = b.act + (size_t)i * VIPER_HELO_BRANCHES; e->rewards = b.rew + i; e->terminals = b.term + i; e->truncations = b.trunc + i;
}
VEXPORT void viper_cuda_helo_init_host(void* host, int n, unsigned seed, int level, int island, void* obs, void* mask, void* act,
                                       void* rew, void* term, void* trunc) {
    ViperHeloEnv* E = (ViperHeloEnv*)host;
    HeloBuffers b = { (float*)obs, (unsigned char*)mask, (int32_t*)act, (float*)rew, (unsigned char*)term, (unsigned char*)trunc };
    for (int i = 0; i < n; i++) {
        memset((void*)&E[i], 0, sizeof(ViperHeloEnv));
        bind_one(&E[i], b, i);
        viper_helo_env_init(&E[i], seed * 2654435761u + (unsigned)i * 40503u + 1u, level, island);
    }
}

__global__ void k_helo_bind(ViperHeloEnv* envs, int n, HeloBuffers b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { bind_one(&envs[i], b, i); viper_helo_env_write_obs(&envs[i]); }
}
VEXPORT int viper_cuda_helo_bind(void* envs, int n, void* obs, void* mask, void* act, void* rew, void* term, void* trunc, void* stream) {
    HeloBuffers b = { (float*)obs, (unsigned char*)mask, (int32_t*)act, (float*)rew, (unsigned char*)term, (unsigned char*)trunc };
    k_helo_bind<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperHeloEnv*)envs, n, b); return (int)cudaGetLastError();
}

__global__ void k_helo_step(ViperHeloEnv* envs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_helo_env_step(&envs[i]);
}
VEXPORT int viper_cuda_helo_step(void* envs, int n, void* stream) {
    k_helo_step<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperHeloEnv*)envs, n); return (int)cudaGetLastError();
}

__global__ void k_helo_script(ViperHeloEnv* envs, int n, int kind, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_helo_env_script(&envs[i], kind, out + (size_t)i * VIPER_HELO_BRANCHES);
}
VEXPORT int viper_cuda_helo_script(void* envs, int n, int kind, void* out, void* stream) {      // advances the script's memory
    k_helo_script<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperHeloEnv*)envs, n, kind, (int32_t*)out); return (int)cudaGetLastError();
}

__global__ void k_helo_priv(const ViperHeloEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_helo_env_privileged(&envs[i], out + (size_t)i * VIPER_HELO_PRIV_DIM);
}
VEXPORT int viper_cuda_helo_privileged(void* envs, int n, void* out, void* stream) {
    k_helo_priv<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((const ViperHeloEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}

// the last finished episode of every env: 11 values (HeloResult order) and the number finished
__global__ void k_helo_results(const ViperHeloEnv* envs, int n, float* out, int32_t* episodes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const HeloResult* r = &envs[i].last;
    float* o = out + (size_t)i * 11;
    o[0] = r->time_s; o[1] = r->ret; o[2] = r->min_range; o[3] = r->exposed_s; o[4] = r->end; o[5] = r->armour; o[6] = r->teams;
    o[7] = r->fired; o[8] = r->hits; o[9] = r->seekers; o[10] = r->success;
    episodes[i] = (int32_t)envs[i].episodes;
}
VEXPORT int viper_cuda_helo_results(void* envs, int n, void* out, void* episodes, void* stream) {
    k_helo_results<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((const ViperHeloEnv*)envs, n, (float*)out, (int32_t*)episodes);
    return (int)cudaGetLastError();
}

// the same generated code on the host (CPU / CUDA equivalence gate)
VEXPORT void viper_cuda_helo_step_host(void* host, int n, void* obs, void* mask, void* act, void* rew, void* term, void* trunc) {
    ViperHeloEnv* E = (ViperHeloEnv*)host;
    HeloBuffers b = { (float*)obs, (unsigned char*)mask, (int32_t*)act, (float*)rew, (unsigned char*)term, (unsigned char*)trunc };
    for (int i = 0; i < n; i++) { bind_one(&E[i], b, i); viper_helo_env_step(&E[i]); }
}

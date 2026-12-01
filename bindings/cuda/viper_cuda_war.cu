// viper_cuda_war.cu - the war environment (core/include/viper_war.h) on the GPU: one kernel per stage of a tick, parallel
// over what the stage owns (environments, entities, munitions).  A library of its own.  Device code is derived from
// core/src/*.c by gen_device_src.py; the map loader, the tactical index and the host-side state code are compiled for the
// host as they are.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_war.h"

__device__ float viper_terrain_pool_dev[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];
__device__ ViperRealTerrain viper_real_terrain_dev;
#include "gen/viper_terrain.c"
#include "gen/viper_tac_view.c"
#include "gen/viper_war.c"
#include "../../core/src/viper_vmap.c"
#include "../../core/src/viper_tactical.c"
#include "../../core/src/viper_war_host.c"

#ifdef _WIN32
#define VEXPORT extern "C" __declspec(dllexport)
#else
#define VEXPORT extern "C"
#endif

struct WarHandle {
    War host;                 // the starting state, built on the host
    War dev;                  // the same arrays in device memory, over the device copy of the map
    ViperTactical* tactical;
    void* uploads[16];
    int n_uploads;
};

__global__ void k_war_world(War w) {
    const int env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env < w.cfg.envs) war_step_world(&w, env);
}
__global__ void k_war_entity(War w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.cfg.envs * w.entities) war_step_entity(&w, i);
}
__global__ void k_war_munition(War w) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < w.cfg.envs * w.cfg.munitions) war_step_munition(&w, k);
}
__global__ void k_war_grid(War w) {
    const int env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env < w.cfg.envs) war_step_grid(&w, env);
}

static void step_stage(const War& w, int stage) {
    const int envs = w.cfg.envs, entities = envs * w.entities, munitions = envs * w.cfg.munitions;
    if (stage == 0) k_war_world<<<(envs + 31) / 32, 32>>>(w);
    else if (stage == 1) k_war_entity<<<(entities + 127) / 128, 128>>>(w);
    else if (stage == 2) k_war_munition<<<(munitions + 255) / 256, 256>>>(w);
    else k_war_grid<<<(envs + 31) / 32, 32>>>(w);
}
static int step_device(const War& w, int ticks) {
    for (int t = 0; t < ticks; t++) for (int stage = 0; stage < 4; stage++) step_stage(w, stage);
    return (int)cudaGetLastError();
}

template <typename T> static const T* upload(WarHandle* h, const T* from, size_t count) {
    T* to = 0;
    if (!from || !count) return 0;
    if (cudaMalloc(&to, count * sizeof(T)) != cudaSuccess) return 0;
    if (cudaMemcpy(to, from, count * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
    h->uploads[h->n_uploads++] = to;
    return to;
}

VEXPORT void viper_cuda_war_destroy(void* handle) {
    WarHandle* h = (WarHandle*)handle;
    if (!h) return;
    for (int i = 0; i < h->n_uploads; i++) cudaFree(h->uploads[i]);
    if (h->dev.block) cudaFree(h->dev.block);
    war_destroy(&h->host);
    viper_tactical_close(h->tactical);
    free(h);
}

// profile 0 training, 1 theatre; every environment populated with `units` units from seed + its number.  NULL on failure,
// with *error saying where.
VEXPORT void* viper_cuda_war_create(const char* vmap_path, int profile, int envs, int units, unsigned seed, int* error) {
    *error = 0;
    viper_terrain_pool_init();
    if (cudaMemcpyToSymbol(viper_terrain_pool_dev, viper_terrain_pool_data, sizeof(viper_terrain_pool_data)) != cudaSuccess) { *error = 1; return 0; }
    if (!viper_vmap_load(vmap_path)) { *error = 2; return 0; }
    WarHandle* h = (WarHandle*)calloc(1, sizeof(WarHandle));
    const ViperVmap* m = viper_vmap();
    h->tactical = viper_tactical_open(m);
    const ViperTacView* view = h->tactical ? viper_tactical_view(h->tactical) : 0;
    WarConfig c;
    if (profile) war_config_theater(&c, envs); else war_config_train(&c, envs);
    if (!view || !war_create(&h->host, &c, view)) { *error = 3; viper_cuda_war_destroy(h); return 0; }
    for (int env = 0; env < envs; env++) war_populate(&h->host, env, seed + (unsigned)env, units);

    const ViperRealTerrain* R = &viper_real_terrain_host;
    const size_t cells = (size_t)R->n * R->n;
    ViperRealTerrain D = *R;
    D.h = upload(h, R->h, cells); D.hmax = upload(h, R->hmax, (size_t)R->mn * R->mn); D.surface = upload(h, R->surface, cells);
    if (!D.h || !D.hmax || !D.surface || cudaMemcpyToSymbol(viper_real_terrain_dev, &D, sizeof D) != cudaSuccess) { *error = 4; viper_cuda_war_destroy(h); return 0; }
    h->dev = h->host;
    ViperTacView* v = &h->dev.map;
    const size_t blocks = (size_t)view->index_n * view->index_n;
    v->surface = D.surface;
    v->slope = upload(h, view->slope, cells); v->water = upload(h, view->water, cells); v->bridge = upload(h, view->bridge, cells);
    v->buildings = upload(h, view->buildings, m->building_count);
    v->index_at = upload(h, view->index_at, blocks + 1); v->index_item = upload(h, view->index_item, view->index_at[blocks]);
    if (!v->slope || !v->water || !v->bridge || !v->buildings || !v->index_at || !v->index_item) { *error = 5; viper_cuda_war_destroy(h); return 0; }
    void* block = 0;
    if (cudaMalloc(&block, h->host.bytes) != cudaSuccess || cudaMemcpy(block, h->host.block, h->host.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        *error = 6; viper_cuda_war_destroy(h); return 0;
    }
    war_bind(&h->dev, block);
    if (cudaDeviceSetLimit(cudaLimitStackSize, 8192) != cudaSuccess) { *error = 7; viper_cuda_war_destroy(h); return 0; }
    return h;
}

// out: entities per env, grid cells a side, state bytes, map bytes on the device
VEXPORT void viper_cuda_war_info(void* handle, long long* out) {
    WarHandle* h = (WarHandle*)handle;
    const ViperTacView* v = &h->host.map;
    const ViperVmap* m = viper_vmap();
    const long long cells = (long long)v->n * v->n, blocks = (long long)v->index_n * v->index_n;
    out[0] = h->host.entities; out[1] = h->host.grid_n; out[2] = (long long)h->host.bytes;
    out[3] = cells * (4 + 1 + 1 + 1 + 2) + (long long)m->building_count * sizeof(VMapBuilding) + 4 * (blocks + 1 + v->index_at[blocks]);
}

// `ticks` ticks on the device (host: the same code on one CPU thread over the host copy), timed; returns seconds, < 0 on error
VEXPORT double viper_cuda_war_run(void* handle, int ticks, int on_host) {
    WarHandle* h = (WarHandle*)handle;
    cudaDeviceSynchronize();
    const auto start = std::chrono::steady_clock::now();
    if (on_host) for (int t = 0; t < ticks; t++) war_step(&h->host);
    else if (step_device(h->dev, ticks) != 0 || cudaDeviceSynchronize() != cudaSuccess) return -1.0;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// seconds spent in each stage (world, entities, munitions, grid) over `ticks` ticks, waiting for each before the next
VEXPORT int viper_cuda_war_profile(void* handle, int ticks, double* seconds) {
    WarHandle* h = (WarHandle*)handle;
    cudaDeviceSynchronize();
    for (int s = 0; s < 4; s++) seconds[s] = 0.0;
    for (int t = 0; t < ticks; t++) for (int s = 0; s < 4; s++) {
        const auto start = std::chrono::steady_clock::now();
        step_stage(h->dev, s);
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
        seconds[s] += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    return 0;
}

// compare two states array by array: out[0] values, out[1] float values apart by more than tol (or not numbers), out[2]
// integer values that differ; worst[0] the largest float difference
static void compare_array(const float* a, const float* b, size_t n, float tol, long long* out, float* worst) {
    for (size_t k = 0; k < n; k++) {
        const float d = fabsf(a[k] - b[k]);
        if (!(d <= tol)) out[1]++;
        if (d > worst[0]) worst[0] = d;
    }
    out[0] += (long long)n;
}
template <typename T> static void compare_array(const T* a, const T* b, size_t n, float, long long* out, float*) {
    for (size_t k = 0; k < n; k++) out[2] += a[k] != b[k];
    out[0] += (long long)n;
}
static void compare(const War& a, const War& b, float tol, long long* out, float* worst) {
#define WAR_COMPARE(type, name, per) compare_array(a.name, b.name, (size_t)a.cfg.envs * (per), tol, out, worst);
    const WarConfig* c = &a.cfg;
    const size_t ENT = (size_t)a.entities, COMP = ENT * WAR_COMPONENTS, MUN = (size_t)c->munitions, TRK = 2u * (size_t)c->tracks,
                 CUE = (size_t)c->cues, ENV = 1, WIND = WAR_WIND_N * WAR_WIND_N, BRIDGE = VIPER_MAX_BRIDGES / 32, SMOKE = (size_t)c->smoke,
                 FIRE = (size_t)c->fires, CRATER = (size_t)c->craters, OBST = (size_t)c->obstructions;
    WAR_FIELDS(WAR_COMPARE)
#undef WAR_COMPARE
}

// the same-state test: every tick the device state is copied to the host, both sides take that one tick, and every array is
// compared.  Returns 0, or non-zero on a CUDA or memory error.
VEXPORT int viper_cuda_war_compare(void* handle, int ticks, float tol, long long* out, float* worst) {
    WarHandle* h = (WarHandle*)handle;
    War mirror = h->host, result = h->host;
    void* a = malloc(h->host.bytes);
    void* b = malloc(h->host.bytes);
    if (!a || !b) { free(a); free(b); return 1; }
    war_bind(&mirror, a); war_bind(&result, b);
    out[0] = out[1] = out[2] = 0; worst[0] = 0.0f;
    int rc = 0;
    for (int t = 0; t < ticks && !rc; t++) {
        if (cudaMemcpy(a, h->dev.block, h->host.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = 2; break; }
        rc = step_device(h->dev, 1);
        war_step(&mirror);
        if (cudaMemcpy(b, h->dev.block, h->host.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = 3; break; }
        compare(mirror, result, tol, out, worst);
    }
    free(a); free(b);
    return rc;
}

// run `ticks` ticks twice from the present device state; returns the number of differing bytes (< 0 on error) and leaves
// the state as after one run
VEXPORT long long viper_cuda_war_determinism(void* handle, int ticks) {
    WarHandle* h = (WarHandle*)handle;
    const size_t bytes = h->host.bytes;
    unsigned char* start = (unsigned char*)malloc(bytes);
    unsigned char* first = (unsigned char*)malloc(bytes);
    unsigned char* second = (unsigned char*)malloc(bytes);
    long long differ = -1;
    if (start && first && second && cudaMemcpy(start, h->dev.block, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
        step_device(h->dev, ticks) == 0 && cudaMemcpy(first, h->dev.block, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(h->dev.block, start, bytes, cudaMemcpyHostToDevice) == cudaSuccess && step_device(h->dev, ticks) == 0 &&
        cudaMemcpy(second, h->dev.block, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
        differ = 0;
        for (size_t k = 0; k < bytes; k++) differ += first[k] != second[k];
    }
    free(start); free(first); free(second);
    return differ;
}

// copy one environment's unit positions and postures to the caller (x, y, z, posture per entity), from the device or the
// host copy
VEXPORT int viper_cuda_war_positions(void* handle, int env, int from_host, float* out, unsigned char* used) {
    WarHandle* h = (WarHandle*)handle;
    const int E = h->dev.entities;
    if (from_host) {
        const War* w = &h->host;
        for (int s = 0; s < E; s++) {
            const int i = env * E + s;
            out[4 * s] = w->x[i]; out[4 * s + 1] = w->y[i]; out[4 * s + 2] = w->z[i]; out[4 * s + 3] = w->posture[i]; used[s] = w->used[i];
        }
        return 0;
    }
    float* axis = (float*)malloc(sizeof(float) * E);
    const float* from[3] = { h->dev.x, h->dev.y, h->dev.z };
    int rc = axis ? 0 : 1;
    for (int c = 0; c < 3 && !rc; c++) {
        rc = (int)cudaMemcpy(axis, from[c] + (size_t)env * E, sizeof(float) * E, cudaMemcpyDeviceToHost);
        for (int s = 0; s < E; s++) out[4 * s + c] = axis[s];
    }
    unsigned char* posture = (unsigned char*)malloc(E);
    if (!rc && posture) {
        rc = (int)cudaMemcpy(posture, h->dev.posture + (size_t)env * E, E, cudaMemcpyDeviceToHost);
        if (!rc) rc = (int)cudaMemcpy(used, h->dev.used + (size_t)env * E, E, cudaMemcpyDeviceToHost);
        for (int s = 0; s < E; s++) out[4 * s + 3] = posture[s];
    }
    free(axis); free(posture);
    return rc;
}

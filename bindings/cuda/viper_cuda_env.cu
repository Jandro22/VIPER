// viper_cuda_env.cu - FULL ViperEnv on the GPU: one CUDA thread steps one whole environment
// (jets, missiles, SAMs, traffic, sensors, scenarios, autopilot teacher, rewards, observations, auto-reset).
// All device code is mechanically derived from core/src/*.c by gen_device_src.py.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_env.h"
#include "viper_sim.h"

__device__ float viper_terrain_pool_dev[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];   // device mirror of the shared terrain pool
#include "gen/viper_aero.c"
#include "gen/viper_gear.c"
#include "gen/viper_flcs.c"
#include "gen/viper_physics.c"
#include "gen/viper_terrain.c"
#include "gen/viper_traffic.c"
#include "gen/viper_sensors.c"
#include "gen/viper_weapons.c"
#include "gen/viper_scenarios.c"
#include "gen/viper_autopilot.c"
#include "gen/viper_env.c"

#ifdef _WIN32
#define VEXPORT extern "C" __declspec(dllexport)
#else
#define VEXPORT extern "C"
#endif

// one thread per env; the env state lives in global memory and is stepped in place (no 10 KB local copy)
__global__ void k_bind(ViperEnv* envs, int n, int na, float* obs, int32_t* act, float* rew, unsigned char* term,
                       unsigned char* trunc, float* fobs, float* fpriv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    e->observations = obs + (size_t)i * na * VIPER_OBS_DIM;
    e->actions = act + (size_t)i * na * VIPER_ACT_BRANCHES;
    e->rewards = rew + (size_t)i * na;
    e->terminals = term + (size_t)i * na;
    e->truncations = trunc + (size_t)i * na;
    e->final_observations = fobs + (size_t)i * na * VIPER_OBS_DIM;
    e->final_privileged = fpriv + (size_t)i * na * VIPER_PRIV_DIM;
}

__global__ void k_step(ViperEnv* envs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_env_step(&envs[i]);
}

__global__ void k_write_obs(ViperEnv* envs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_env_write_obs(&envs[i]);
}

VEXPORT int viper_cuda_env_sizeof(void) { return (int)sizeof(ViperEnv); }

VEXPORT int viper_cuda_env_setup(void) {
    viper_terrain_pool_init();                                                        // host pool (identical to the CPU build's)
    if (cudaMemcpyToSymbol(viper_terrain_pool_dev, viper_terrain_pool_data, sizeof(viper_terrain_pool_data)) != cudaSuccess) return -1;
    return (int)cudaDeviceSetLimit(cudaLimitStackSize, 32768);   // default per-thread stack is far too small for env_step
}

// host path: initialise N envs with the (annotated) CPU code, then copy to the device and bind buffers
VEXPORT void viper_cuda_env_init_host(void* host_envs, int n, unsigned seed, int n_agents, int scenario, int curriculum) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int i = 0; i < n; i++) {
        memset((void*)&E[i], 0, sizeof(ViperEnv));
        viper_env_init(&E[i], seed * 2654435761u + (unsigned)i * 40503u + 1u, n_agents, scenario, curriculum);
    }
}

VEXPORT int viper_cuda_env_bind(void* envs_dev, int n, int na, void* obs, void* act, void* rew, void* term, void* trunc,
                                void* fobs, void* fpriv, void* stream) {
    int t = 128, b = (n + t - 1) / t;
    k_bind<<<b, t, 0, (cudaStream_t)stream>>>((ViperEnv*)envs_dev, n, na, (float*)obs, (int32_t*)act, (float*)rew,
                                              (unsigned char*)term, (unsigned char*)trunc, (float*)fobs, (float*)fpriv);
    k_write_obs<<<b, t, 0, (cudaStream_t)stream>>>((ViperEnv*)envs_dev, n);
    return (int)cudaGetLastError();
}

VEXPORT int viper_cuda_env_step(void* envs_dev, int n, void* stream) {
    int t = 64, b = (n + t - 1) / t;
    k_step<<<b, t, 0, (cudaStream_t)stream>>>((ViperEnv*)envs_dev, n);
    return (int)cudaGetLastError();
}

// CPU step of the SAME generated code, for generated-CPU vs GPU comparisons
VEXPORT void viper_cuda_env_step_host(void* host_envs, int n) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int i = 0; i < n; i++) viper_env_step(&E[i]);
}
VEXPORT void viper_cuda_env_bind_host(void* host_envs, int n, int na, float* obs, int32_t* act, float* rew,
                                      unsigned char* term, unsigned char* trunc, float* fobs, float* fpriv) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int i = 0; i < n; i++) {
        ViperEnv* e = &E[i];
        e->observations = obs + (size_t)i * na * VIPER_OBS_DIM;
        e->actions = act + (size_t)i * na * VIPER_ACT_BRANCHES;
        e->rewards = rew + (size_t)i * na;
        e->terminals = term + (size_t)i * na;
        e->truncations = trunc + (size_t)i * na;
        e->final_observations = fobs + (size_t)i * na * VIPER_OBS_DIM;
        e->final_privileged = fpriv + (size_t)i * na * VIPER_PRIV_DIM;
        viper_env_write_obs(e);
    }
}


// ---- debug: discrete event summary, identical code on host and device (CPU/GPU divergence forensics) ----
#define DBG_N 32
__host__ __device__ static void dbg_summary(const ViperEnv* e, float* o) {
    for (int k = 0; k < DBG_N; k++) o[k] = 0.0f;
    int na = 0, nh = 0, ns = 0, nm = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (!ms->active) continue;
        if (ms->type == MSL_SAM) ns++; else if (ms->type == MSL_HARM) nh++; else if (ms->type == MSL_AMRAAM) na++; else nm++;
    }
    o[0] = (float)ns; o[1] = (float)nh; o[2] = (float)na; o[3] = (float)nm;
    for (int s = 0; s < 3 && s < VIPER_MAX_SAMS; s++) { const SamState* sm = &e->sams[s]; o[4 + s * 4] = (float)sm->alive; o[5 + s * 4] = (float)sm->state; o[6 + s * 4] = (float)sm->missiles; o[7 + s * 4] = (float)sm->target; }
    o[16] = e->jets[0].health; o[17] = (float)e->jets[0].alive; o[18] = (float)e->jets[0].n_harm; o[19] = e->jets[0].wpn_cd; o[20] = e->jets[0].sel_t; o[21] = (float)e->jets[0].radar_on; o[22] = (float)e->tick;
    o[23] = v3len(v3sub(e->jets[0].rb.pos, e->sams[0].pos)); o[24] = v3len(v3sub(e->jets[0].rb.pos, e->sams[1].pos)); o[25] = e->jets[0].agl;
    o[26] = e->sams[0].dwell; o[27] = e->sams[1].dwell; o[28] = e->sams[0].blink_left; o[29] = e->sams[0].timer; o[30] = e->sams[0].blink_off; o[31] = e->sams[0].range_mult;
}
__global__ void k_dbg(const ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dbg_summary(&envs[i], out + (size_t)i * DBG_N);
}
VEXPORT int viper_cuda_env_debug(void* envs, int n, void* out, void* stream) {
    k_dbg<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((const ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
VEXPORT void viper_cuda_env_debug_host(void* host_envs, int n, float* out) {
    for (int i = 0; i < n; i++) dbg_summary(&((ViperEnv*)host_envs)[i], out + (size_t)i * DBG_N);
}

// ---- auxiliary device hooks for the trainer ----
__global__ void k_priv(ViperEnv* envs, int n, int na, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int a = 0; a < envs[i].n_agents && a < na; a++) viper_env_privileged(&envs[i], a, out + ((size_t)i * na + a) * VIPER_PRIV_DIM);
}
__global__ void k_aux(ViperEnv* envs, int n, int na, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int a = 0; a < envs[i].n_agents && a < na; a++)
        viper_env_auxiliary(&envs[i], a, out + ((size_t)i * na + a) * VIPER_AUX_DIM);
}
__global__ void k_episode_info(ViperEnv* envs, int n, int32_t* ints, float* rets) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const ViperEnv* e = &envs[i];
    ints[i * 4 + 0] = (int32_t)e->log.n_episodes;
    ints[i * 4 + 1] = (int32_t)e->last_episode_seed;
    ints[i * 4 + 2] = (int32_t)e->last_episode_level;
    ints[i * 4 + 3] = (int32_t)e->last_episode_success;
    rets[i] = e->last_episode_return;
}
__global__ void k_episode_samples(ViperEnv* envs, int n, const uint32_t* seeds, const int32_t* levels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        envs[i].next_episode_seed = seeds[i];
        envs[i].next_episode_level = (uint8_t)levels[i];
    }
}
__global__ void k_teacher(ViperEnv* envs, int n, int na, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int a = 0; a < envs[i].n_agents && a < na; a++) viper_autopilot_action(&envs[i], a, out + ((size_t)i * na + a) * VIPER_ACT_BRANCHES);
}
__global__ void k_curr(ViperEnv* envs, int n, int level) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].curriculum_level = (uint8_t)level;
}
__global__ void k_sub(ViperEnv* envs, int n, int sub) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].substeps = (uint8_t)sub;
}
__global__ void k_dr(ViperEnv* envs, int n, float dr, int reset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    envs[i].dr_scale = dr;
    if (reset) { viper_env_reset(&envs[i]); viper_env_write_obs(&envs[i]); envs[i].tick = 0; }   // same semantics as the CPU binding's set_dr_scale(reset=1)
}
__global__ void k_log(ViperEnv* envs, int n, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i * 4 + 0] = (int32_t)envs[i].log.n_episodes; out[i * 4 + 1] = (int32_t)envs[i].log.n_success;
    out[i * 4 + 2] = (int32_t)envs[i].log.n_crash;    out[i * 4 + 3] = (int32_t)envs[i].tick;
}
VEXPORT int viper_cuda_env_privileged(void* envs, int n, int na, void* out, void* stream) {
    k_priv<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, na, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_auxiliary(void* envs, int n, int na, void* out, void* stream) {
    k_aux<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, na, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_episode_info(void* envs, int n, void* ints, void* rets, void* stream) {
    k_episode_info<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (int32_t*)ints, (float*)rets); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_set_episode_samples(void* envs, int n, void* seeds, void* levels, void* stream) {
    k_episode_samples<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const uint32_t*)seeds, (const int32_t*)levels); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_teacher(void* envs, int n, int na, void* out, void* stream) {
    k_teacher<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, na, (int32_t*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_set_curriculum(void* envs, int n, int level, void* stream) {
    k_curr<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, level); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_set_substeps(void* envs, int n, int sub, void* stream) {
    k_sub<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, sub); return (int)cudaGetLastError();
}
__global__ void k_terrain_query(int slot, float x0, float y0, float sc, int n, const float* q, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperWorld w; viper_world_default(&w);
    w.terrain_id = slot; w.hm_n = VIPER_TERRAIN_N; w.hm_cell = 2000.0f; w.hm_x0 = x0; w.hm_y0 = y0; w.hm_scale = sc;
    const float* r = q + (size_t)i * 8;
    out[i * 2] = viper_ground_height(&w, r[6], r[7]);
    out[i * 2 + 1] = (float)viper_los_clear(&w, v3(r[0], r[1], r[2]), v3(r[3], r[4], r[5]));
}
VEXPORT int viper_cuda_terrain_query(int slot, float x0, float y0, float sc, int n, const void* q, void* out, void* stream) {
    k_terrain_query<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(slot, x0, y0, sc, n, (const float*)q, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_set_dr_scale(void* envs, int n, float dr, int reset, void* stream) {
    k_dr<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, dr, reset); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_log(void* envs, int n, void* out, void* stream) {
    k_log<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (int32_t*)out); return (int)cudaGetLastError();
}

// ---- league hooks: externally driven red jets, entirely on the device ----
__global__ void k_red_obs(ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    for (int k = 0; k < 4; k++) {
        float* o = out + ((size_t)i * 4 + k) * VIPER_OBS_DIM;
        int j = e->n_agents + k;
        if (j < e->n_jets && e->jets[j].team == 1) viper_env_write_obs_agent(e, j, o);
        else for (int q = 0; q < VIPER_OBS_DIM; q++) o[q] = 0.0f;
    }
}
__global__ void k_red_act(ViperEnv* envs, int n, const int32_t* act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    for (int k = 0; k < 4; k++) {
        int j = e->n_agents + k;
        if (j < VIPER_MAX_JETS)
            for (int b = 0; b < VIPER_ACT_BRANCHES; b++) e->red_actions[j * VIPER_ACT_BRANCHES + b] = act[((size_t)i * 4 + k) * VIPER_ACT_BRANCHES + b];
    }
}
__global__ void k_red_cfg(ViperEnv* envs, int n, const unsigned char* ext, const unsigned char* prof) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { envs[i].red_external = ext[i]; envs[i].red_profile = prof[i]; }
}
VEXPORT int viper_cuda_env_red_obs(void* envs, int n, void* out, void* stream) {
    k_red_obs<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_red_act(void* envs, int n, void* act, void* stream) {
    k_red_act<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const int32_t*)act); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_red_cfg(void* envs, int n, void* ext, void* prof, void* stream) {
    k_red_cfg<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const unsigned char*)ext, (const unsigned char*)prof); return (int)cudaGetLastError();
}

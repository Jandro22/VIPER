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
#include "viper_dlz_lut.h"
#include "viper_sam.h"

__device__ float viper_terrain_pool_dev[VIPER_TERRAIN_POOL * VIPER_TERRAIN_N * VIPER_TERRAIN_N];   // device mirror of the shared terrain pool
__device__ float viper_dlz_table_dev[DLZ_SIZE];                                                    // device mirror of the DLZ table
__device__ ViperRealTerrain viper_real_terrain_dev;                                                // device copy of the real terrain (pointers into device memory)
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
#include "../../core/src/viper_vmap.c"   // host loader: fills viper_real_terrain_host, copied to the device below

#ifdef _WIN32
#define VEXPORT extern "C" __declspec(dllexport)
#else
#define VEXPORT extern "C"
#endif

// one thread per env; the env state lives in global memory and is stepped in place (no large local copy)
__global__ void k_bind(ViperEnv* envs, int n, float* obs, unsigned char* mask, int32_t* act, float* rew, unsigned char* term,
                       unsigned char* trunc, float* fobs, unsigned char* fmask, float* fpriv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    e->observations = obs + (size_t)i * VIPER_OBS_DIM;
    e->masks = mask + (size_t)i * VIPER_MASK_DIM;
    e->actions = act + (size_t)i * VIPER_ACT_BRANCHES;
    e->rewards = rew + (size_t)i;
    e->terminals = term + (size_t)i;
    e->truncations = trunc + (size_t)i;
    e->final_observations = fobs + (size_t)i * VIPER_OBS_DIM;
    e->final_masks = fmask + (size_t)i * VIPER_MASK_DIM;
    e->final_privileged = fpriv + (size_t)i * VIPER_PRIV_DIM;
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

VEXPORT int viper_cuda_env_setup(const char* dlz_path) {
    viper_terrain_pool_init();                                                        // host pool (identical to the CPU build's)
    if (cudaMemcpyToSymbol(viper_terrain_pool_dev, viper_terrain_pool_data, sizeof(viper_terrain_pool_data)) != cudaSuccess) return -1;
    if (!viper_dlz_load(dlz_path)) return -2;
    if (cudaMemcpyToSymbol(viper_dlz_table_dev, viper_dlz_table, sizeof(float) * DLZ_SIZE) != cudaSuccess) return -3;
    return (int)cudaDeviceSetLimit(cudaLimitStackSize, 40960);   // default per-thread stack is far too small for env_step
}
VEXPORT unsigned viper_cuda_env_schema(void) { return viper_schema_hash(); }

// real-world terrain: load a .vmap on the host (host-side init and scenario code use it there) and mirror heights and the
// block-maximum pyramid into device memory.  0 on success.
static float *g_real_h_dev, *g_real_max_dev;
VEXPORT int viper_cuda_env_load_vmap(const char* path) {
    if (!viper_vmap_load(path)) return -1;
    const ViperRealTerrain* R = &viper_real_terrain_host;
    size_t nh = (size_t)R->n * R->n, nm = (size_t)R->mn * R->mn;
    cudaFree(g_real_h_dev); cudaFree(g_real_max_dev); g_real_h_dev = g_real_max_dev = 0;
    if (cudaMalloc(&g_real_h_dev, nh * sizeof(float)) != cudaSuccess || cudaMalloc(&g_real_max_dev, nm * sizeof(float)) != cudaSuccess) return -2;
    if (cudaMemcpy(g_real_h_dev, R->h, nh * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (cudaMemcpy(g_real_max_dev, R->hmax, nm * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    ViperRealTerrain D = *R; D.h = g_real_h_dev; D.hmax = g_real_max_dev; D.surface = 0;   // no jet code reads the surface
    return cudaMemcpyToSymbol(viper_real_terrain_dev, &D, sizeof D) == cudaSuccess ? 0 : -4;
}

// Restart every env, for the settings that can ask for it.  One kernel they share: inlining the reset into each of them
// cost the assembler more than 20 s of build time per copy.
__global__ void k_reset(ViperEnv* envs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { viper_env_reset(&envs[i]); viper_env_write_obs(&envs[i]); envs[i].tick = 0; }
}
static int reset_after(void* envs, int n, int reset, void* stream) {
    const int rc = (int)cudaGetLastError();
    if (rc || !reset) return rc;
    k_reset<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n); return (int)cudaGetLastError();
}

// episodes over the real terrain (and exact line of sight on every terrain) from now on; reset restarts every env
__global__ void k_vmap(ViperEnv* envs, int n, int on, int los) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { envs[i].use_vmap = (uint8_t)on; envs[i].terrain_los = (uint8_t)los; }
}
VEXPORT int viper_cuda_env_set_vmap(void* envs, int n, int on, int los, int reset, void* stream) {
    k_vmap<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, on, los);
    return reset_after(envs, n, reset, stream);
}
__global__ void k_cas_start(ViperEnv* envs, int n, ViperCasStart c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].cas = c;
}
VEXPORT int viper_cuda_env_set_cas_start(void* envs, int n, float offaxis, float inside, float eye_lo, void* stream) {
    ViperCasStart c; c.offaxis_deg = offaxis; c.inside_frac = inside; c.eye_lo = eye_lo;
    k_cas_start<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, c); return (int)cudaGetLastError();
}
// the privileged extension: where each env writes it at an episode end (0 = not wanted), and the current state's
__global__ void k_bind_privx(ViperEnv* envs, int n, float* fprivx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].final_privx = fprivx ? fprivx + (size_t)i * VIPER_PRIVX_DIM : 0;
}
VEXPORT int viper_cuda_env_bind_privx(void* envs, int n, void* fprivx, void* stream) {
    k_bind_privx<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)fprivx); return (int)cudaGetLastError();
}
__global__ void k_privx(const ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_env_privx(&envs[i], 0, out + (size_t)i * VIPER_PRIVX_DIM);
}
VEXPORT int viper_cuda_env_privx(void* envs, int n, void* out, void* stream) {
    k_privx<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((const ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
__global__ void k_sam_doctrine(ViperEnv* envs, int n, int d, float coast) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { envs[i].sam_doctrine = (uint8_t)d; envs[i].sam_coast_s = coast; }
}
VEXPORT int viper_cuda_env_set_sam_doctrine(void* envs, int n, int d, float coast, void* stream) {
    k_sam_doctrine<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, d, coast); return (int)cudaGetLastError();
}
__global__ void k_rf(ViperEnv* envs, int n, ViperRF rf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].rf = rf;
}
VEXPORT int viper_cuda_env_set_rf(void* envs, int n, unsigned flags, const float* p, void* stream) {   // p: the 9 values
    ViperRF r; r.flags = flags; r.notch_ms = p[0]; r.clutter_db = p[1]; r.jam_erp_w[0] = p[2]; r.jam_erp_w[1] = p[3];
    r.sidelobe_db = p[4]; r.cloud_base_m = p[5]; r.cloud_top_m = p[6]; r.cloud_beta = p[7]; r.eccm_db = p[8];
    k_rf<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, r); return (int)cudaGetLastError();
}
__global__ void k_sep(ViperEnv* envs, int n, float lo, float hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { envs[i].sep_min = lo; envs[i].sep_max = hi; }
}
VEXPORT int viper_cuda_env_set_separation(void* envs, int n, float lo, float hi, void* stream) {
    k_sep<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, lo, hi); return (int)cudaGetLastError();
}
VEXPORT void viper_cuda_env_set_vmap_host(void* host_envs, int n, int on, int los) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int i = 0; i < n; i++) { E[i].use_vmap = (uint8_t)on; E[i].terrain_los = (uint8_t)los; }
}

// host path: initialise N envs with the (annotated) CPU code, then copy to the device and bind buffers
VEXPORT void viper_cuda_env_init_host(void* host_envs, int n, unsigned seed, int scenario, int curriculum) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int i = 0; i < n; i++) {
        memset((void*)&E[i], 0, sizeof(ViperEnv));
        viper_env_init(&E[i], seed * 2654435761u + (unsigned)i * 40503u + 1u, 1, scenario, curriculum);
    }
}

VEXPORT int viper_cuda_env_bind(void* envs_dev, int n, void* obs, void* mask, void* act, void* rew, void* term, void* trunc,
                                void* fobs, void* fmask, void* fpriv, void* stream) {
    int t = 128, b = (n + t - 1) / t;
    k_bind<<<b, t, 0, (cudaStream_t)stream>>>((ViperEnv*)envs_dev, n, (float*)obs, (unsigned char*)mask, (int32_t*)act, (float*)rew,
                                              (unsigned char*)term, (unsigned char*)trunc, (float*)fobs, (unsigned char*)fmask, (float*)fpriv);
    k_write_obs<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs_dev, n);
    return (int)cudaGetLastError();
}

VEXPORT int viper_cuda_env_write_obs(void* envs, int n, void* stream) {
    k_write_obs<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n);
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
VEXPORT void viper_cuda_env_bind_host(void* host_envs, int n, float* obs, unsigned char* mask, int32_t* act, float* rew,
                                      unsigned char* term, unsigned char* trunc, float* fobs, unsigned char* fmask, float* fpriv) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int i = 0; i < n; i++) {
        ViperEnv* e = &E[i];
        e->observations = obs + (size_t)i * VIPER_OBS_DIM;
        e->masks = mask + (size_t)i * VIPER_MASK_DIM;
        e->actions = act + (size_t)i * VIPER_ACT_BRANCHES;
        e->rewards = rew + (size_t)i;
        e->terminals = term + (size_t)i;
        e->truncations = trunc + (size_t)i;
        e->final_observations = fobs + (size_t)i * VIPER_OBS_DIM;
        e->final_masks = fmask + (size_t)i * VIPER_MASK_DIM;
        e->final_privileged = fpriv + (size_t)i * VIPER_PRIV_DIM;
        e->final_privx = 0;                 // a copied device state may point at device memory
        viper_env_write_obs(e);
    }
}

// flat per-env state vector of the FPEC / FCC outputs, identical code on host and device (CPU/CUDA equivalence gate)
#define DBG_N 40
__host__ __device__ static void dbg_summary(const ViperEnv* e, float* o) {
    const JetState* j = &e->jets[0];
    const FpecState* f = &e->fpec[0];
    const FccState* c = &e->fcc[0];
    int k = 0;
    o[k++] = j->rb.pos.x; o[k++] = j->rb.pos.y; o[k++] = j->rb.pos.z; o[k++] = j->rb.vel.x; o[k++] = j->rb.vel.y; o[k++] = j->rb.vel.z;
    o[k++] = f->d_hat.x; o[k++] = f->d_hat.y; o[k++] = f->d_hat.z; o[k++] = f->a_turn.x; o[k++] = f->a_turn.y; o[k++] = f->a_turn.z;
    o[k++] = f->g_lim; o[k++] = f->v_tgt; o[k++] = f->nz_ceiling; o[k++] = (float)f->push; o[k++] = (float)f->floor_active; o[k++] = (float)f->gcas_active;
    o[k++] = c->ps; o[k++] = c->ttt; o[k++] = c->fan[2]; o[k++] = c->fan[10]; o[k++] = c->fan[19];
    float pk = 0, rn = 0, tti = 0, nl = 0; int nt = 0;
    for (int s = 0; s < VIPER_N_SLOTS; s++) { const FccTrack* t = &c->trk[s]; if (t->code < 0) continue; nt++; pk += t->pk_aam + t->pk_ir + t->pk_harm; rn += t->rn[0] + t->rn[3]; tti += t->tti; nl += t->notch_l.x + t->notch_l.y; }
    o[k++] = (float)nt; o[k++] = pk; o[k++] = rn; o[k++] = tti; o[k++] = nl; o[k++] = (float)c->fire_state; o[k++] = (float)c->n_launch;
    o[k++] = c->ccip_valid ? c->ccip_x : 0.0f; o[k++] = c->ccip_valid ? c->ccip_y : 0.0f; o[k++] = (float)e->tick; o[k++] = (float)j->alive;
    while (k < DBG_N) o[k++] = 0.0f;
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
__global__ void k_priv(ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    viper_env_privileged(&envs[i], 0, out + (size_t)i * VIPER_PRIV_DIM);
}
__global__ void k_aux(ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    viper_env_auxiliary(&envs[i], 0, out + (size_t)i * VIPER_AUX_DIM);
}
__global__ void k_metrics(ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) viper_env_metrics(&envs[i], out + (size_t)i * VIPER_METRICS);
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
// scripted tactician on the current observation and mask (script-from-obs); legacy-observation envs build the v2 view on the fly
__global__ void k_teacher(ViperEnv* envs, int n, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    if (e->obs_mode == 0) viper_tactician(e->observations, e->masks, 0, out + (size_t)i * VIPER_ACT_BRANCHES);
    else viper_autopilot_action(e, 0, out + (size_t)i * VIPER_ACT_BRANCHES);
}
__global__ void k_config(ViperEnv* envs, int n, int frame, int mode, int commit, int radar, int crank, float smooth, float rtau) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    e->frame_cfg = (uint8_t)frame; e->obs_mode = (uint8_t)mode; e->commit_head = (uint8_t)commit; e->radar_head = (uint8_t)radar;
    e->crank_refs = (uint8_t)crank; e->smooth_tau = smooth; e->reward_gamma_tau = rtau;
}
__global__ void k_noise(ViperEnv* envs, int n, FccNoise noise) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].noise = noise;
}
__global__ void k_curr(ViperEnv* envs, int n, int level) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].curriculum_level = (uint8_t)level;
}
__global__ void k_sub(ViperEnv* envs, int n, int sub) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].substeps = (uint8_t)sub;
}
__global__ void k_dr(ViperEnv* envs, int n, float dr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) envs[i].dr_scale = dr;
}
__global__ void k_log(ViperEnv* envs, int n, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i * 4 + 0] = (int32_t)envs[i].log.n_episodes; out[i * 4 + 1] = (int32_t)envs[i].log.n_success;
    out[i * 4 + 2] = (int32_t)envs[i].log.n_crash;    out[i * 4 + 3] = (int32_t)envs[i].tick;
}
VEXPORT int viper_cuda_env_privileged(void* envs, int n, void* out, void* stream) {
    k_priv<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_auxiliary(void* envs, int n, void* out, void* stream) {
    k_aux<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_metrics(void* envs, int n, void* out, void* stream) {
    k_metrics<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_config(void* envs, int n, int frame, int mode, int commit, int radar, int crank, float smooth, float rtau, void* stream) {
    k_config<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, frame, mode, commit, radar, crank, smooth, rtau);
    return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_noise(void* envs, int n, float wind, float mass, float pos, float vel, float drop, int latency, void* stream) {
    FccNoise ns; ns.wind_err = wind; ns.mass_err = mass; ns.pos_per_km = pos; ns.vel_noise = vel; ns.gimbal_drop = drop; ns.latency = (uint8_t)latency;
    k_noise<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, ns); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_episode_info(void* envs, int n, void* ints, void* rets, void* stream) {
    k_episode_info<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (int32_t*)ints, (float*)rets); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_set_episode_samples(void* envs, int n, void* seeds, void* levels, void* stream) {
    k_episode_samples<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const uint32_t*)seeds, (const int32_t*)levels); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_teacher(void* envs, int n, void* out, void* stream) {
    k_teacher<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (int32_t*)out); return (int)cudaGetLastError();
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
    k_dr<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, dr);
    return reset_after(envs, n, reset, stream);      // same semantics as the CPU binding's set_dr_scale(reset=1)
}
VEXPORT int viper_cuda_env_log(void* envs, int n, void* out, void* stream) {
    k_log<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (int32_t*)out); return (int)cudaGetLastError();
}

// ---- ground-defence operators (viper_sam.h): every array is [n_envs, VIPER_SAM_AGENTS, ...] ----
__global__ void k_sam_external(ViperEnv* envs, int n, int on) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    e->sam_external = (uint8_t)on; viper_sam_reset_actions(e);
    for (int s = 0; s < VIPER_MAX_SAMS; s++) e->sam_rew[s] = 0.0f;
}
__global__ void k_sam_obs(const ViperEnv* envs, int n, float* obs, unsigned char* mask) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * VIPER_SAM_AGENTS) return;
    viper_sam_write_obs(&envs[t / VIPER_SAM_AGENTS], t % VIPER_SAM_AGENTS, obs + (size_t)t * VIPER_SAM_OBS_DIM,
                        mask + (size_t)t * VIPER_SAM_MASK_DIM);
}
__global__ void k_sam_teacher(const ViperEnv* envs, int n, int32_t* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n * VIPER_SAM_AGENTS) viper_sam_script_action(&envs[t / VIPER_SAM_AGENTS], t % VIPER_SAM_AGENTS, out + (size_t)t * VIPER_SAM_BRANCHES);
}
__global__ void k_sam_act(ViperEnv* envs, int n, const int32_t* act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        for (int s = 0; s < VIPER_SAM_AGENTS; s++) viper_sam_set_action(&envs[i], s, act + ((size_t)i * VIPER_SAM_AGENTS + s) * VIPER_SAM_BRANCHES);
}
__global__ void k_sam_rew(ViperEnv* envs, int n, float* out) {            // each site's reward since the last call
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        for (int s = 0; s < VIPER_SAM_AGENTS; s++) { out[(size_t)i * VIPER_SAM_AGENTS + s] = envs[i].sam_rew[s]; envs[i].sam_rew[s] = 0.0f; }
}
__global__ void k_sam_setup(ViperEnv* envs, int n, int sites, int harms, float eo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { envs[i].def_sites = (uint8_t)sites; envs[i].def_harms = (uint8_t)harms; envs[i].sam_eo_m = eo; }
}
VEXPORT int viper_cuda_env_sam_setup(void* envs, int n, int sites, int harms, float eo, void* stream) {    // defended asset, optics
    k_sam_setup<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, sites, harms, eo); return (int)cudaGetLastError();
}
VEXPORT unsigned viper_cuda_env_sam_schema(void) { return viper_sam_schema_hash(); }
VEXPORT int viper_cuda_env_sam_external(void* envs, int n, int on, void* stream) {
    k_sam_external<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, on); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_sam_obs(void* envs, int n, void* obs, void* mask, void* stream) {
    k_sam_obs<<<(n * VIPER_SAM_AGENTS + 63) / 64, 64, 0, (cudaStream_t)stream>>>((const ViperEnv*)envs, n, (float*)obs, (unsigned char*)mask);
    return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_sam_teacher(void* envs, int n, void* out, void* stream) {
    k_sam_teacher<<<(n * VIPER_SAM_AGENTS + 63) / 64, 64, 0, (cudaStream_t)stream>>>((const ViperEnv*)envs, n, (int32_t*)out);
    return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_sam_act(void* envs, int n, void* act, void* stream) {
    k_sam_act<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const int32_t*)act); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_sam_rewards(void* envs, int n, void* out, void* stream) {
    k_sam_rew<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
// the same on the host copies (CPU/CUDA equivalence gate)
VEXPORT void viper_cuda_env_sam_obs_host(void* host_envs, int n, float* obs, unsigned char* mask) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int t = 0; t < n * VIPER_SAM_AGENTS; t++)
        viper_sam_write_obs(&E[t / VIPER_SAM_AGENTS], t % VIPER_SAM_AGENTS, obs + (size_t)t * VIPER_SAM_OBS_DIM, mask + (size_t)t * VIPER_SAM_MASK_DIM);
}
VEXPORT void viper_cuda_env_sam_teacher_host(void* host_envs, int n, int32_t* out) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int t = 0; t < n * VIPER_SAM_AGENTS; t++)
        viper_sam_script_action(&E[t / VIPER_SAM_AGENTS], t % VIPER_SAM_AGENTS, out + (size_t)t * VIPER_SAM_BRANCHES);
}
VEXPORT void viper_cuda_env_sam_act_host(void* host_envs, int n, const int32_t* act) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int t = 0; t < n * VIPER_SAM_AGENTS; t++)
        viper_sam_set_action(&E[t / VIPER_SAM_AGENTS], t % VIPER_SAM_AGENTS, act + (size_t)t * VIPER_SAM_BRANCHES);
}
VEXPORT void viper_cuda_env_sam_rewards_host(void* host_envs, int n, float* out) {
    ViperEnv* E = (ViperEnv*)host_envs;
    for (int t = 0; t < n * VIPER_SAM_AGENTS; t++) {
        out[t] = E[t / VIPER_SAM_AGENTS].sam_rew[t % VIPER_SAM_AGENTS]; E[t / VIPER_SAM_AGENTS].sam_rew[t % VIPER_SAM_AGENTS] = 0.0f;
    }
}

// ---- league hooks: externally driven red jets, entirely on the device ----
__global__ void k_red_obs(ViperEnv* envs, int n, float* out, unsigned char* mout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ViperEnv* e = &envs[i];
    for (int k = 0; k < 4; k++) {
        float* o = out + ((size_t)i * 4 + k) * VIPER_OBS_DIM;
        unsigned char* m = mout + ((size_t)i * 4 + k) * VIPER_MASK_DIM;
        int j = e->n_agents + k;
        if (j < e->n_jets && e->jets[j].team == 1) viper_env_write_obs_agent(e, j, 0, o, m);
        else {
            for (int q = 0; q < VIPER_OBS_DIM; q++) o[q] = 0.0f;
            for (int q = 0; q < VIPER_MASK_DIM; q++) m[q] = 0;
        }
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
VEXPORT int viper_cuda_env_red_obs(void* envs, int n, void* out, void* mout, void* stream) {
    k_red_obs<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out, (unsigned char*)mout); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_red_act(void* envs, int n, void* act, void* stream) {
    k_red_act<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const int32_t*)act); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_red_cfg(void* envs, int n, void* ext, void* prof, void* stream) {
    k_red_cfg<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (const unsigned char*)ext, (const unsigned char*)prof); return (int)cudaGetLastError();
}

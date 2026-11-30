/* test_sps_benchmark.c - headless C steps/sec profiler for viper_env_step() (one step = one 5 Hz brain decision).
 * usage: test_sps_benchmark [--threads N] [--secs S] [--envs-per-thread M] [--scenario K] [--agents A]
 *                           [--level L] [--policy random|autopilot] [--check]
 * Reports env steps/s (10 Hz decisions) and agent steps/s (x n_agents). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_alloc.h"
#include "viper_sim.h"
#include "viper_dlz_lut.h"
#ifdef _WIN32
#include <windows.h>
#include <process.h>
typedef HANDLE thr_t;
#else
#include <pthread.h>
#include <unistd.h>
typedef pthread_t thr_t;
#endif

typedef struct {
    int id, n_envs, n_agents, scenario, level, autopilot, check;
    double secs;
    long long steps, agent_steps; long bad; long oob; long episodes;
} Work;

static double now_s(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

#ifdef _WIN32
static unsigned __stdcall worker(void* p)
#else
static void* worker(void* p)
#endif
{
    Work* w = (Work*)p;
    int na = w->n_agents;
    ViperEnv* envs = (ViperEnv*)viper_calloc64((size_t)w->n_envs, sizeof(ViperEnv));
    float* obs = (float*)calloc((size_t)w->n_envs * na * VIPER_OBS_DIM, sizeof(float));
    int32_t* act = (int32_t*)calloc((size_t)w->n_envs * na * VIPER_ACT_BRANCHES, sizeof(int32_t));
    float* rew = (float*)calloc((size_t)w->n_envs * na, sizeof(float));
    unsigned char* term = (unsigned char*)calloc((size_t)w->n_envs * na, 1);
    unsigned char* trunc = (unsigned char*)calloc((size_t)w->n_envs * na, 1);
    static const int BINS[VIPER_ACT_BRANCHES] = { VIPER_N_TGT, VIPER_N_WPN, VIPER_N_REF, VIPER_N_DAZ, VIPER_N_DEL, VIPER_N_GFRAC, VIPER_N_SPEED,
                                                  VIPER_N_FLOOR, VIPER_N_CM, VIPER_N_RADAR, VIPER_N_COMMIT };
    uint32_t rs = 0x9E3779B9u * (uint32_t)(w->id + 1);
    for (int i = 0; i < w->n_envs; i++) {
        ViperEnv* e = &envs[i];
        e->observations = obs + (size_t)i * na * VIPER_OBS_DIM;
        e->actions = act + (size_t)i * na * VIPER_ACT_BRANCHES;
        e->rewards = rew + (size_t)i * na; e->terminals = term + (size_t)i * na; e->truncations = trunc + (size_t)i * na;
        viper_env_init(e, 1234u + (uint32_t)(w->id * 1000 + i), na, w->scenario, w->level);
    }
    double t0 = now_s(), t1 = t0;
    long long it = 0;
    while (t1 - t0 < w->secs) {
        for (int i = 0; i < w->n_envs; i++) {
            ViperEnv* e = &envs[i];
            for (int a = 0; a < na; a++) {
                int32_t* ac = e->actions + a * VIPER_ACT_BRANCHES;
                if (w->autopilot) viper_autopilot_action(e, a, ac);
                else for (int b = 0; b < VIPER_ACT_BRANCHES; b++) {
                    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
                    ac[b] = (int32_t)(rs % (uint32_t)BINS[b]);
                }
            }
            viper_env_step(e);
            w->steps++; w->agent_steps += na;
            if (w->check) {
                for (int k = 0; k < na * VIPER_OBS_DIM; k++) {
                    float v = e->observations[k];
                    if (!isfinite(v)) w->bad++; else if (v < -3.0001f || v > 3.0001f) w->oob++;
                }
                for (int a = 0; a < na; a++) if (!isfinite(e->rewards[a]) || fabsf(e->rewards[a]) > 4.0001f) w->bad++;
            }
        }
        if ((++it & 15) == 0) t1 = now_s();
    }
    for (int i = 0; i < w->n_envs; i++) w->episodes += envs[i].log.n_episodes;
    w->secs = now_s() - t0;
    viper_free64(envs); free(obs); free(act); free(rew); free(term); free(trunc);
#ifdef _WIN32
    return 0;
#else
    return 0;
#endif
}

int main(int argc, char** argv) {
    int threads = 0, envs_per = 32, scenario = SCEN_MIXED, agents = 1, level = 3, autopilot = 0, check = 0;
    double secs = 3.0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--secs") && i + 1 < argc) secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "--envs-per-thread") && i + 1 < argc) envs_per = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--scenario") && i + 1 < argc) scenario = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--agents") && i + 1 < argc) agents = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--level") && i + 1 < argc) level = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--policy") && i + 1 < argc) autopilot = !strcmp(argv[++i], "autopilot");
        else if (!strcmp(argv[i], "--check")) check = 1;
    }
#ifdef _WIN32
    if (threads <= 0) { SYSTEM_INFO si; GetSystemInfo(&si); threads = (int)si.dwNumberOfProcessors; }
#else
    if (threads <= 0) threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (threads > 64) threads = 64;
    Work* W = (Work*)calloc((size_t)threads, sizeof(Work));
    thr_t* T = (thr_t*)calloc((size_t)threads, sizeof(thr_t));
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 2; }
    viper_terrain_pool_init();
    printf("VIPER SPS benchmark: threads=%d envs/thread=%d agents/env=%d scenario=%d level=%d policy=%s secs=%.1f\n",
           threads, envs_per, agents, scenario, level, autopilot ? "autopilot" : "random", secs);
    double t0 = now_s();
    for (int t = 0; t < threads; t++) {
        W[t] = (Work){ t, envs_per, agents, scenario, level, autopilot, check, secs, 0, 0, 0, 0, 0 };
#ifdef _WIN32
        T[t] = (HANDLE)_beginthreadex(0, 0, worker, &W[t], 0, 0);
#else
        pthread_create(&T[t], 0, worker, &W[t]);
#endif
    }
    long long steps = 0, asteps = 0; long bad = 0, oob = 0, eps = 0;
    for (int t = 0; t < threads; t++) {
#ifdef _WIN32
        WaitForSingleObject(T[t], INFINITE); CloseHandle(T[t]);
#else
        pthread_join(T[t], 0);
#endif
        steps += W[t].steps; asteps += W[t].agent_steps; bad += W[t].bad; oob += W[t].oob; eps += W[t].episodes;
    }
    double dt = now_s() - t0;
    printf("env steps: %lld  agent steps: %lld  wall: %.2fs  episodes: %ld\n", steps, asteps, dt, eps);
    printf("SPS (env steps/s, all threads):   %.0f\n", (double)steps / dt);
    printf("SPS (agent steps/s, all threads): %.0f\n", (double)asteps / dt);
    printf("per-thread agent SPS: %.0f\n", (double)asteps / dt / threads);
    if (check) printf("obs check: non-finite=%ld out-of-[-3,3]=%ld\n", bad, oob);
    free(W); free(T);
    return (bad || oob) ? 1 : 0;
}

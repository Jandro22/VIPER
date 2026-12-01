/* bench_step.c - Sprint 1 gates i and j:
 *   i) compute micro-benchmark: random-weight brain of the target shape, 1e6 calls, p50 / p99 latency (single thread).
 *      Criterion (train/prereg.yaml, brain_budget_*): with every jet of an env running the brain on one thread, inference
 *      takes at most 1 % of the shortest decision period (10 Hz): p99 <= 0.01 * 100 ms / VIPER_MAX_JETS.  This replaces
 *      the 0.05 ms design estimate, which no requirement depended on;
 *   j) cost profile per brain decision: env_ms, fcc_ms, fpec_ms, teacher_ms and infer_ms at 5 and 10 Hz.
 * usage: bench_step [calls=1000000] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
static double now_s(void) { static double f = 0; LARGE_INTEGER c; if (f == 0) { LARGE_INTEGER q; QueryPerformanceFrequency(&q); f = (double)q.QuadPart; } QueryPerformanceCounter(&c); return c.QuadPart / f; }
#else
#include <time.h>
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#endif
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_fcc.h"
#include "viper_fpec.h"
#include "viper_nn.h"
#include "viper_dlz_lut.h"

#define BUDGET_P99_MS (0.01f * 100.0f / (float)VIPER_MAX_JETS)

static int cmpf(const void* a, const void* b) { float x = *(const float*)a, y = *(const float*)b; return (x > y) - (x < y); }

static ViperEnv E;
static float OBS[VIPER_OBS_DIM], REW[1]; static unsigned char MASK[VIPER_MASK_DIM], TERM[1], TRUNC[1]; static int32_t ACT[VIPER_ACT_BRANCHES];

int main(int argc, char** argv) {
    int calls = argc > 1 ? atoi(argv[1]) : 1000000, over = 0;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    memset(&E, 0, sizeof(E));
    E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
    viper_env_init(&E, 5u, 1, SCEN_SEAD, 2);
    /* a realistic, crowded observation: mid-episode mixed SEAD */
    for (int s = 0; s < 150; s++) { viper_tactician(OBS, MASK, 0, ACT); viper_env_step(&E); }
    int nent = 0; for (int k = 0; k < VIPER_N_SLOTS; k++) nent += OBS[V2_OWN_DIM + k * V2_ENT_DIM + E_VALID] > 0.5f;
    static float sixteen[VIPER_OBS_DIM]; memcpy(sixteen, OBS, sizeof(OBS));
    for (int k = 0; k < VIPER_N_SLOTS; k++) if (sixteen[V2_OWN_DIM + k * V2_ENT_DIM + E_VALID] < 0.5f)
        memcpy(sixteen + V2_OWN_DIM + k * V2_ENT_DIM, sixteen + V2_OWN_DIM, sizeof(float) * V2_ENT_DIM);   /* worst case: all 16 slots valid */
    printf("[gate i: brain micro-benchmark, single thread; worst case 16 valid entities (this scene has %d)]  budget p99 <= %.3f ms\n", nent, BUDGET_P99_MS);
    float* lat = (float*)malloc(sizeof(float) * (size_t)calls);
    static const ViperNNShape SHAPES[15] = { { 24, 64, 128, 128, 0, 0 }, { 24, 64, 128, 128, 1, 0 }, { 12, 32, 64, 64, 0, 0 }, { 48, 128, 256, 256, 0, 0 },
                                            { 24, 64, 128, 192, 0, 1 }, { 24, 64, 128, 192, 1, 1 }, { 24, 64, 128, 256, 0, 1 }, { 24, 64, 128, 256, 1, 2 },
                                            /* the ablation arms: the v3 shape reading the extension, one option at a time, then all */
                                            { 24, 64, 128, 192, 0, 1, 15 }, { 24, 64, 128, 192, 1, 1, 15 }, { 24, 64, 128, 192, 0, 1, 15, 1, 0 },
                                            { 24, 64, 128, 192, 0, 1, 15, 0, 1 }, { 24, 64, 128, 192, 1, 1, 15, 1, 1 }, { 24, 64, 128, 128, 0, 0, 15 },
                                            /* the brain v2 arm: the v3 shape reading the extension, with FiLM and the LN-GRU */
                                            { 24, 64, 128, 192, 0, 1, 15, 1, 1 } };
    static const char* NM[15] = { "target (width 1)", "target + self-attention", "width 0.5", "width 2",
                                 "H192 + 1 block", "H192 + 1 block + self-att", "H256 + 1 block", "H256 + 2 blocks + self-att",
                                 "v3 + ext", "v3 + ext + self-att", "v3 + ext + FiLM", "v3 + ext + LN-GRU", "v3 + ext + all three", "target + ext",
                                 "brain v2 (ext+FiLM+LN)" };
    for (int v = 0; v < 15; v++) {
        ViperNN* nn = viper_nn_random(SHAPES[v], 7u);
        float h[VNN_MAX_H]; memset(h, 0, sizeof(h)); int32_t act[VIPER_ACT_BRANCHES];
        int n = v == 0 ? calls : calls / 10; long sink = 0;
        for (int k = 0; k < 2000; k++) viper_nn_step(nn, sixteen, MASK, h, 0, act);
        double t0 = now_s();
        for (int k = 0; k < n; k++) { double a = now_s(); viper_nn_step(nn, sixteen, MASK, h, 0, act); lat[k] = (float)((now_s() - a) * 1000.0); sink += act[A_REF]; if ((k & 1023) == 0) memset(h, 0, sizeof(h)); }
        double tot = (now_s() - t0) / n * 1000.0;
        qsort(lat, (size_t)n, sizeof(float), cmpf);
        printf("  %-24s params %7ld  MACs %7ld  calls %7d  mean %.4f ms  p50 %.4f ms  p99 %.4f ms  (%.1f GMAC/s) %s  [%ld]\n", NM[v], viper_nn_params(nn), viper_nn_macs(nn), n, tot,
               lat[n / 2], lat[(int)(n * 0.99)], viper_nn_macs(nn) / (lat[n / 2] * 1e6), (lat[(int)(n * 0.99)] <= BUDGET_P99_MS ? "within" : "OVER"), sink & 1);
        if (v == 0) over = lat[(int)(n * 0.99)] > BUDGET_P99_MS;
        viper_nn_free(nn);
    }
    free(lat);

    printf("[gate j: cost per brain decision, tactician-driven episodes, single thread]\n");
    printf("  %-8s %-6s %10s %10s %10s %10s %10s %10s\n", "scen", "Hz", "env_ms", "fcc_ms", "fpec_ms", "phys_ms", "teacher", "infer_ms");
    static const char* SN[5] = { "traffic", "bvr", "wvr", "sead", "cas" };
    ViperNN* nn = viper_nn_random(SHAPES[0], 7u);
    for (int sc = 0; sc < 5; sc++)
        for (int hz = 5; hz <= 10; hz += 5) {
            memset(&E, 0, sizeof(E));
            E.observations = OBS; E.masks = MASK; E.actions = ACT; E.rewards = REW; E.terminals = TERM; E.truncations = TRUNC;
            viper_env_init(&E, 11u + sc, 1, sc, 2); E.substeps = (uint8_t)(hz == 5 ? 20 : 10); viper_env_reset(&E); viper_env_write_obs(&E);
            const int N = 4000;
            double t_env = 0, t_teach = 0, t_inf = 0, t_fcc = 0, t_fpec = 0;
            float h[VNN_MAX_H]; memset(h, 0, sizeof(h));
            for (int k = 0; k < N; k++) {
                int32_t dummy[VIPER_ACT_BRANCHES];
                double a = now_s(); viper_tactician(OBS, MASK, 0, ACT); double b = now_s(); viper_nn_step(nn, OBS, MASK, h, 0, dummy); double c = now_s(); viper_env_step(&E); double d = now_s();
                t_teach += b - a; t_inf += c - b; t_env += d - c;
                if (k % 4 == 0) {                                  /* attribute the layers by re-running them on copies */
                    static ViperEnv C;
                    const int ticks = hz == 5 ? 2 : 1;
                    memcpy(&C, &E, sizeof(E));
                    double x = now_s(); for (int t = 0; t < ticks; t++) for (int i = 0; i < C.n_jets; i++) { viper_fcc_fire_step(&C, i, 0.1f); viper_fcc_update(&C, i, 0.1f); } double y = now_s();
                    static unsigned char m[VIPER_MASK_DIM]; viper_fcc_masks(&C, 0, 0, m); static float o[VIPER_OBS_DIM]; viper_env_write_obs_agent(&C, 0, 0, o, m); double y2 = now_s();
                    for (int t = 0; t < ticks; t++) for (int i = 0; i < C.n_jets; i++) {
                        JetState* j = &C.jets[i]; if (!j->alive) continue; FpecRef r; viper_fcc_ref(&C, i, C.fpec[i].cmd.ref, C.fpec[i].cmd.tgt, &r);
                        viper_fpec_guidance(&C.fpec[i], j, &C.world, &C.runway, &r, C.frame_cfg, 0.0f, 0.1f);
                        ViperCmd cmd; for (int s = 0; s < 10; s++) viper_fpec_track(&C.fpec[i], j, &C.world, &C.runway, &cmd, 0.01f);
                    }
                    double z = now_s();
                    t_fcc += (y2 - x) * 4.0; t_fpec += (z - y2) * 4.0;
                }
            }
            printf("  %-8s %-6d %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f\n", SN[sc], hz, t_env / N * 1e3, t_fcc / N * 1e3, t_fpec / N * 1e3,
                   (t_env - t_fcc - t_fpec) / N * 1e3, t_teach / N * 1e3, t_inf / N * 1e3);
        }
    viper_nn_free(nn);
    return over;
}

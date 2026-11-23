/* bench_step.c - nanoseconds per 100 Hz physics tick and per component. usage: bench_step [iterations] */
#include <stdio.h>
#include <stdlib.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#ifdef _WIN32
#include <windows.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#else
#include <time.h>
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif

int main(int argc, char** argv) {
    long n = argc > 1 ? atol(argv[1]) : 2000000;
    ViperWorld w; viper_world_default(&w);
    JetState j; ViperCmd c; viper_cmd_neutral(&c); c.throttle = 0.5f;
    viper_jet_spawn_air(&j, 0, 0, 5000.0f, 0.0f, 220.0f);
    double t0 = now_s();
    for (long i = 0; i < n; i++) {
        c.pitch = 1.0f + 0.002f * (5000.0f + j.rb.pos.z) - 0.1f * (-j.rb.vel.z);
        viper_jet_step(&j, &c, &w, 0.01f);
        if (j.crashed) viper_jet_spawn_air(&j, 0, 0, 5000.0f, 0.0f, 220.0f);
    }
    double dt = now_s() - t0;
    printf("jet_step: %.0f ns/tick (%.2f us per 10-tick env step)\n", dt / n * 1e9, dt / n * 1e7);

    ViperAeroOut ao; Vec3 vb = v3(220, 5, 20), om = v3(0.1f, 0.05f, 0.02f);
    t0 = now_s();
    for (long i = 0; i < n; i++) { vb.x = 220.0f + (i & 7); viper_aero_eval(&j, vb, om, 5000.0f, 5000.0f, &w, &ao); }
    printf("aero_eval: %.0f ns\n", (now_s() - t0) / n * 1e9);

    ViperGearOut go;
    t0 = now_s();
    for (long i = 0; i < n; i++) viper_gear_eval(&j, &j.rb, &w, &go);
    printf("gear_eval: %.0f ns\n", (now_s() - t0) / n * 1e9);

    int hc = 0;
    t0 = now_s();
    for (long i = 0; i < n; i++) hc += viper_hull_contact(&j.rb, &w);
    printf("hull_contact: %.0f ns (%d)\n", (now_s() - t0) / n * 1e9, hc);

    t0 = now_s();
    for (long i = 0; i < n; i++) viper_flcs_update(&j, &c, &w, 0.01f);
    printf("flcs_update: %.0f ns\n", (now_s() - t0) / n * 1e9);

    float acc = 0;
    t0 = now_s();
    for (long i = 0; i < n; i++) { float r, T, a, p; viper_atmosphere(5000.0f + (float)(i & 15), &r, &T, &a, &p); acc += r; }
    printf("atmosphere: %.0f ns (%f)\n", (now_s() - t0) / n * 1e9, acc);
    return 0;
}

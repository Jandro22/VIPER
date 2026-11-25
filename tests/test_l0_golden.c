/* test_l0_golden.c - pins the Layer 0 contract the FPEC relies on (design doc 3), so a physics / FLCS / GCAS change cannot
 * silently shift behaviour:
 *   1. golden trace: a fixed raw-stick sequence must reproduce the recorded states (tests/golden/l0_trace.txt);
 *   2. the read-only replica viper_gcas_predict() agrees with the override inside viper_flcs_update();
 *   3. viper_g_avail() matches the FLCS lift ceiling.
 * usage: test_l0_golden [--update] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_fpec.h"

#define N_ROW 60

static void trace(const ViperWorld* w, float out[N_ROW][10]) {
    JetState j; viper_jet_spawn_air(&j, 0, 0, 5000.0f, 0.3f, 240.0f);
    int row = 0;
    for (int k = 0; k < 6000; k++) {
        ViperCmd c; viper_cmd_neutral(&c);
        float t = k * 0.01f;
        c.throttle = 1.0f; c.ab = t > 20.0f ? 1.0f : 0.0f;
        if (t < 5.0f) c.pitch = 1.0f;
        else if (t < 8.0f) c.roll = 1.5f;
        else if (t < 16.0f) c.pitch = 6.0f;
        else if (t < 19.0f) c.roll = -3.84f;
        else if (t < 28.0f) { c.pitch = 9.0f; c.speedbrake = 1.0f; }
        else if (t < 33.0f) c.pitch = -1.5f;
        else if (t < 36.0f) c.roll = 3.0f;
        else if (t < 50.0f) c.pitch = 3.0f;            /* descending slice: exercises GCAS near the ground */
        else { c.gear = 1; c.pitch = 0.08f; c.roll = 0.0f; }
        viper_jet_step(&j, &c, w, VIPER_PHYS_DT);
        if (k % 100 == 99) {
            float v[10] = { j.rb.pos.x, j.rb.pos.y, j.rb.pos.z, j.rb.vel.x, j.rb.vel.y, j.rb.vel.z, j.alpha, j.nz, j.rb.omega.x, j.power };
            memcpy(out[row++], v, sizeof(v));
        }
    }
}

int main(int argc, char** argv) {
    ViperWorld w; viper_world_default(&w);
    static float tr[N_ROW][10];
    trace(&w, tr);
    const char* path = "tests/golden/l0_trace.txt";
    int fail = 0;
    if (argc > 1 && !strcmp(argv[1], "--update")) {
        FILE* f = fopen(path, "w"); if (!f) { printf("cannot write %s\n", path); return 1; }
        for (int r = 0; r < N_ROW; r++) { for (int k = 0; k < 10; k++) fprintf(f, "%.6g ", tr[r][k]); fprintf(f, "\n"); }
        fclose(f); printf("golden trace written to %s\n", path);
    }
    FILE* f = fopen(path, "r");
    if (!f) { printf("L0 golden: %s missing (run with --update)  FAIL\n", path); return 1; }
    float worst = 0.0f;
    for (int r = 0; r < N_ROW; r++) for (int k = 0; k < 10; k++) {
        float v; if (fscanf(f, "%f", &v) != 1) { printf("short golden file  FAIL\n"); fclose(f); return 1; }
        float tol = 1e-3f * (1.0f + fabsf(v)), d = fabsf(tr[r][k] - v) / tol;
        if (d > worst) worst = d;
    }
    fclose(f);
    printf("[L0 golden trace]  %d samples, worst deviation %.3f of tolerance (1e-3 relative)  %s\n", N_ROW, worst, worst <= 1.0f ? "ok" : "FAIL");
    fail += worst > 1.0f;

    /* GCAS replica: command a push through a dive; the FLCS may only depart from the stick when the replica says so */
    int agree = 0, total = 0, fired = 0;
    for (int s = 0; s < 40; s++) {
        JetState j; viper_jet_spawn_air(&j, 0, 0, 900.0f + 40.0f * s, 0.0f, 220.0f + 2.0f * s);
        float gam = (10.0f + s) * 0.017453293f;
        j.rb.vel = v3(j.V * cosf(gam), 0.0f, j.V * sinf(gam)); j.rb.q = qfrom_euler(0.0f, -gam + 0.03f, 0.0f);
        viper_jet_refresh(&j, &w); viper_flcs_prime(&j);
        for (int k = 0; k < 600 && !j.crashed; k++) {
            ViperCmd c; viper_cmd_neutral(&c); c.pitch = 0.5f; c.throttle = 0.3f;
            int pred = viper_gcas_predict(&j, &w);
            float before = j.flcs_nzc;
            viper_jet_step(&j, &c, &w, VIPER_PHYS_DT);
            /* with the stick at 0.5 G the rate-limited command only climbs above 1.05 G while GCAS pulls */
            if (pred && before > 0.55f && j.flcs_nzc > before + 0.05f) { agree++; total++; fired = 1; }
            else if (pred && before < 4.0f && fabsf(j.roll) < 1.2f && j.flcs_nzc <= before + 1e-4f) total++;
            else if (!pred && before <= 0.55f) { total++; agree += j.flcs_nzc <= 0.56f; }
        }
    }
    float frac = total ? (float)agree / total : 0.0f;
    printf("[GCAS replica]  agreement with the FLCS override on %d ticks: %.4f (need >= 0.995), override exercised: %s  %s\n", total, frac, fired ? "yes" : "no",
           frac >= 0.995f && fired ? "ok" : "FAIL");
    fail += !(frac >= 0.995f && fired);

    /* g_avail vs the FLCS schedule */
    float gworst = 0.0f;
    for (int a = 0; a < 4; a++) for (int v = 0; v < 5; v++) {
        JetState j; viper_jet_spawn_air(&j, 0, 0, 1000.0f + 3000.0f * a, 0.0f, 130.0f + 40.0f * v);
        ViperCmd c; viper_cmd_neutral(&c);
        for (int k = 0; k < 8; k++) viper_jet_step(&j, &c, &w, VIPER_PHYS_DT);
        float hi = fminf(j.flcs_nz_hi, 9.0f), g = viper_g_avail(&j, &w);
        float d = fabsf(hi - g) / fmaxf(hi, 1.0f);
        if (d > gworst) gworst = d;
    }
    printf("[g_avail]  worst difference from the FLCS lift ceiling %.4f (need <= 0.01)  %s\n", gworst, gworst <= 0.01f ? "ok" : "FAIL");
    fail += gworst > 0.01f;
    printf("L0 contract: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}

/* trace_departure.c - 100 Hz open-loop departure trace. usage: trace_departure <case 0..5> [alt_m] [V] [seconds]
 *  0: +6G pull   1: +4G & +45 dps   2: +1G & -220 dps roll   3: +9G pull   4: +5G & +120 dps   5: +6G -> -2G -> +6G reversal */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"

int main(int argc, char** argv) {
    int cs = argc > 1 ? atoi(argv[1]) : 0; float alt = argc > 2 ? (float)atof(argv[2]) : 5000.0f, V = argc > 3 ? (float)atof(argv[3]) : 240.0f, T = argc > 4 ? (float)atof(argv[4]) : 5.0f;
    ViperWorld W; viper_world_default(&W);
    JetState j; ViperCmd c; viper_cmd_neutral(&c);
    viper_jet_spawn_air(&j, 0, 0, alt, 0.0f, V);
    printf("case %d alt %.0f V %.0f\n    t      V   alpha   beta      p      q      r     nz  nz_cmd     de     da     dr    cl\n", cs, alt, V);
    float amax = -99, amin = 99, bmax = 0, vmin = 1e9f;
    for (int i = 0; i <= (int)(T * 100); i++) {
        float t = i * 0.01f;
        c.throttle = 1.0f; c.ab = 1.0f; c.roll = 0.0f; c.pitch = 1.0f;
        if (t > 0.5f) {
            switch (cs) {
            case 0: c.pitch = 6.0f; break;
            case 1: c.pitch = 4.0f; c.roll = 45.0f * 0.017453293f; break;
            case 2: c.pitch = 1.0f; c.roll = -220.0f * 0.017453293f; break;
            case 3: c.pitch = 9.0f; break;
            case 4: c.pitch = 5.0f; c.roll = 120.0f * 0.017453293f; break;
            case 5: c.pitch = (t < 3.0f) ? 6.0f : (t < 4.5f ? -2.0f : 6.0f); break;
            case 6: c.pitch = 1.2f; c.roll = ((int)(t / 0.4f) & 1 ? 1.0f : -1.0f) * 45.0f * 0.017453293f; break;   /* teacher-like bank chatter */
            case 7: c.pitch = 3.0f; c.roll = ((int)(t / 0.4f) & 1 ? 1.0f : -1.0f) * 120.0f * 0.017453293f; break;
            }
        }
        if (i % 10 == 0) printf("%5.2f %6.1f %7.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %5.2f\n", t, j.V, j.alpha / 0.017453293f, j.beta / 0.017453293f,
                                j.rb.omega.x / 0.017453293f, j.rb.omega.y / 0.017453293f, j.rb.omega.z / 0.017453293f, j.nz, c.pitch, j.de / 0.017453293f, j.da / 0.017453293f, j.dr / 0.017453293f, j.cl);
        viper_jet_step(&j, &c, &W, VIPER_PHYS_DT);
        float a = j.alpha / 0.017453293f, b = fabsf(j.beta / 0.017453293f);
        if (a > amax) amax = a; if (a < amin) amin = a; if (b > bmax) bmax = b; if (j.V < vmin) vmin = j.V;
        if (j.crashed) { printf("CRASHED t=%.2f\n", t); break; }
    }
    printf("SUMMARY alpha[%.1f..%.1f] |beta|max %.1f Vmin %.1f\n", amin, amax, bmax, vmin);
    return 0;
}

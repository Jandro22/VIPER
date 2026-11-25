/* test_live_harness.c - drives viper_step_live() like a game loop (variable frame dt, a "player" jet flown through
 * viper_set_player, allied wingman intent overrides, getters/HUD) and dumps a Tacview .acmi.
 * usage: test_live_harness [scenario 0..5] [seconds] [arcade 0/1]   -> exit 0 if finite, monotonic and fast. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "viper_live.h"
#include "viper_sim.h"
#include "viper_math.h"
#include "viper_acmi.h"
#include "viper_dlz_lut.h"
#ifdef _WIN32
#include <windows.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#else
#include <time.h>
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif

static ViperEnv E;

int main(int argc, char** argv) {
    int scenario = argc > 1 ? atoi(argv[1]) : SCEN_MIXED;
    float secs = argc > 2 ? (float)atof(argv[2]) : 120.0f;
    int arcade = argc > 3 ? atoi(argv[3]) : 0;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 2; }
    viper_live_init(&E, 4242u, 2, scenario, 4, arcade);
    ViperAcmi A; int rec = viper_acmi_open(&A, "live_harness.acmi", "VIPER live harness", 36.2, -115.0);
    viper_set_player(&E, 0, 0, 0, 0);
    float t = 0, worst_ms = 0, total_ms = 0; long frames = 0; int bad = 0, intent_sent = 0, fired = 0;
    uint32_t rs = 12345, last_tick = 0xFFFFFFFFu;
    double wall0 = now_s();
    while (t < secs) {
        rs = rs * 1664525u + 1013904223u;
        float dt = 1.0f / 60.0f + ((rs >> 16) % 8) * 0.001f;          /* jittery 50-60 fps */
        /* "player" input: a raw-stick altitude hold with periodic weapon / countermeasure presses through the player ABI */
        static ViperCmd pc; int w = 0, c = 0;
        if (E.tick != last_tick && E.jets[0].alive) {
            const JetState* pj = &E.jets[0];
            last_tick = E.tick;
            viper_cmd_neutral(&pc);
            if (pj->wow) { pc.gear = 1; pc.throttle = 1.0f; pc.ab = 1.0f; pc.pitch = pj->V > 72.0f ? 0.12f : 0.0f; }
            else if (pj->gear_pos > 0.5f) { pc.gear = pj->agl < 60.0f; pc.throttle = 1.0f; pc.pitch = 0.20f; }
            else { pc.pitch = 1.0f + 0.002f * (3000.0f + pj->rb.pos.z) + 0.02f * pj->rb.vel.z; pc.pitch = vclampf(pc.pitch, 0.0f, 4.0f);
                   pc.roll = -1.5f * (pj->roll - 0.25f); pc.throttle = pj->V < 240.0f ? 1.0f : 0.6f; }
            if (E.tick % 97 == 0) w = VWPN_AAM;
            if (E.tick % 131 == 0) c = 1;
            viper_set_player(&E, 0, &pc, w, c);
        } else viper_set_player(&E, 0, &pc, 0, 0);
        if (w) fired++;
        if (getenv("DBG") && frames < 5) printf("f%ld phase=%d pc.gear=%d thr=%.2f pitch=%.2f wow=%d gearpos=%.2f\n", frames, E.live_phase, pc.gear, pc.throttle, pc.pitch, E.jets[0].wow, E.jets[0].gear_pos);
        if (!intent_sent && t > 20.0f) {                              /* radio command to the wingman */
            viper_set_intent(&E, 1, MODE_ESCORT, 0, 0.5f, E.jets[0].rb.pos.x + 5000.0f, E.jets[0].rb.pos.y, E.jets[0].rb.pos.z, 3000.0f, 230.0f);
            intent_sent = 1;
        }
        double a = now_s();
        viper_step_live(&E, dt);
        float ms = (float)((now_s() - a) * 1000.0);
        total_ms += ms; if (ms > worst_ms) worst_ms = ms;
        t += dt; frames++;
        if (getenv("DBG") && frames % 120 == 0 && t < 40) printf("t=%.1f x=%.0f y=%.1f agl=%.1f V=%.1f pitch=%.1f wow=%d gear=%.2f alive=%d atc=%d thr=%.2f pcg=%d\n", t, E.jets[0].rb.pos.x, E.jets[0].rb.pos.y, E.jets[0].agl, E.jets[0].V, E.jets[0].pitch*57.3f, E.jets[0].wow, E.jets[0].gear_pos, E.jets[0].alive, E.agent[0].atc, pc.throttle, pc.gear);
        if (rec && (frames % 6) == 0) {
            viper_acmi_time(&A, (double)E.time_s);
            for (int i = 0; i < E.n_jets; i++) viper_acmi_jet(&A, 0x100 + i, i == 0 ? "Player" : "AI", &E.jets[i], E.jets[i].team == 0);
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
                ViperEntityView v;
                if (viper_get_entity(&E, VIPER_ENT_MISSILE, m, &v)) viper_acmi_point(&A, 0x500 + m, "Missile", "Weapon+Missile", (Vec3){ v.pos[0], v.pos[1], v.pos[2] }, v.team == 0);
            }
        }
        for (int i = 0; i < E.n_jets; i++) {
            ViperJetView jv;
            viper_get_jet(&E, i, &jv);
            if (!isfinite(jv.pos[0]) || !isfinite(jv.quat[0]) || !isfinite(jv.vel[2])) bad++;
        }
    }
    ViperHud h; viper_get_hud(&E, 0, &h);
    ViperJetView p; viper_get_jet(&E, 0, &p);
    printf("scenario=%d arcade=%d sim_time=%.1fs frames=%ld wall=%.2fs avg_step=%.3f ms worst=%.3f ms\n", scenario, arcade, E.time_s, frames, now_s() - wall0, total_ms / (float)frames, worst_ms);
    printf("player crash_reason=%d wow=%d gear=%.2f | ", E.jets[0].crash_reason, p.wow, p.gear);
    printf("player: alive=%d alt=%.0f m V=%.0f m/s nz=%.1f | HUD tracks=%d rwr=%d ccip_valid=%d | ticks=%u\n", p.alive, -p.pos[2], sqrtf(p.vel[0]*p.vel[0]+p.vel[1]*p.vel[1]+p.vel[2]*p.vel[2]), p.nz, h.n_tracks, h.n_rwr, h.ccip_valid, E.tick);
    if (rec) viper_acmi_close(&A);
    int ok = (bad == 0) && (fabsf(E.time_s - t) < 0.15f) && (total_ms / (float)frames < 1.0f);
    printf("LIVE HARNESS: %s (non-finite=%d)\n", ok ? "PASS" : "FAIL", bad);
    return ok ? 0 : 1;
}

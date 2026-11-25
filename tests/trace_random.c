/* trace_random.c - what does a uniform-random-action policy do in each combat scenario?  Diagnostic, not part of build.bat.
   build: cl /nologo /std:c11 /O2 /Icore\include core\src\*.c tests\trace_random.c /Fe:build\trace_random.exe
   usage: trace_random <bvr|wvr|sead> <dr_scale> [episodes=20] [seed=7] [verbose=1]
   Per episode: duration, ordnance/chaff used in the first 3 s, decoy-spoofed missiles, outcome and how the red/blue jets ended. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_math.h"

static unsigned long long rs = 88172645463325252ULL;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 33); }

int main(int argc, char** argv) {
    const char* sc = argc > 1 ? argv[1] : "bvr";
    float dr = argc > 2 ? (float)atof(argv[2]) : 0.0f;
    int episodes = argc > 3 ? atoi(argv[3]) : 20, seed = argc > 4 ? atoi(argv[4]) : 7, verbose = argc > 5 ? atoi(argv[5]) : 1;
    int scen = !strcmp(sc, "wvr") ? SCEN_WVR : !strcmp(sc, "sead") ? SCEN_SEAD : SCEN_BVR;
    rs ^= (unsigned long long)seed * 0x9E3779B97F4A7C15ULL;
    static ViperEnv e; static float obs[4 * VIPER_OBS_DIM], rew[4]; static int32_t act[28]; static unsigned char te[4], tr[4];
    e.observations = obs; e.actions = act; e.rewards = rew; e.terminals = te; e.truncations = tr;
    viper_env_init(&e, (uint32_t)seed, 1, scen, 2); e.dr_scale = dr; viper_env_reset(&e);
    static const int bins[7] = { 11, 11, 7, 5, 2, 5, 4 };
    int ep = 0, wins = 0, timeouts = 0, tot_fired3 = 0, tot_cm3 = 0, tot_spoof = 0, red_dead = 0, blue_crash = 0, blue_shot = 0;
    int fired3 = 0, cm3 = 0, spoof = 0, ticks = 0, ammo0[3], cm_ch0;
    int w0 = (int)e.log.n_success;
    JetState b0 = e.jets[0]; ammo0[0] = b0.n_amraam; ammo0[1] = b0.n_aim9; ammo0[2] = b0.n_harm + b0.n_bomb; cm_ch0 = b0.cm_charges;
    unsigned char spoofed[VIPER_MAX_MISSILES]; memset(spoofed, 0, sizeof(spoofed));
    float red_first = -1.0f, t_first_fire = -1.0f, min_agl = 1e9f; JetState red_prev = e.jets[1], blue_prev = e.jets[0];
    int max_steps = 20000000, steps = 0;
    while (ep < episodes && steps++ < max_steps) {
        for (int k = 0; k < 7; k++) act[k] = (int)(rnd() % (unsigned)bins[k]);
        red_prev = e.jets[1]; blue_prev = e.jets[0];
        if (e.jets[0].agl < min_agl) min_agl = e.jets[0].agl;
        if (verbose >= 2 && ep == 0 && ticks % (verbose >= 3 ? 5 : 20) == 0) {
            const JetState* b_ = &e.jets[0]; const JetState* r_ = &e.jets[1];
            int nm = 0, nw = 0, nb = 0; float mind = 1e9f;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) { const MissileState* ms = &e.missiles[m]; if (ms->active && ms->target == 0) nb++; if (ms->active && ms->target == 1) { nm++; if (e.rwr[1][ENT_MISSILE0 + m] == 3) nw++; float d = v3len(v3sub(ms->pos, r_->rb.pos)); if (d < mind) mind = d; } }
            printf("  t %5.1f range %6.0f blue V %3.0f alt %5.0f | red V %3.0f nz %.1f roll %5.1f alt %5.0f radar %d cm_t %.1f cm %d | msl->red %d nearest %.0f | rwr_red_missile %d\n",
                   ticks * 0.1f, v3len(v3sub(b_->rb.pos, r_->rb.pos)), b_->V, b_->agl, r_->V, r_->nz, r_->roll * 57.3f, r_->agl, r_->radar_on, r_->cm_timer, r_->cm_charges, nm, nm ? mind : -1.0f,
                   nw, nb, r_->n_amraam, r_->n_aim9);
        }
        viper_env_step(&e); ticks++;
        JetState* b = &e.jets[0];
        if (ticks <= 30) {
            fired3 = (ammo0[0] - b->n_amraam) + (ammo0[1] - b->n_aim9) + (ammo0[2] - (b->n_harm + b->n_bomb));
            cm3 = cm_ch0 - b->cm_charges;
            if (fired3 > 0 && t_first_fire < 0) t_first_fire = ticks * 0.1f;
        }
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
            const MissileState* ms = &e.missiles[m];
            if (ms->active && ms->team == 1 && ms->age < 0.06f && ms->type != MSL_SAM && red_first < 0) red_first = ticks * 0.1f;
            if (ms->active && ms->rolled && ms->target == ENT_NONE && !spoofed[m]) { spoofed[m] = 1; spoof++; }
            if (!ms->active) spoofed[m] = 0;
        }
        if (te[0] || tr[0]) {
            int win = (int)e.log.n_success - w0; w0 = (int)e.log.n_success;
            int crash = (int)e.log.last_crash;
            wins += win; timeouts += tr[0] ? 1 : 0; tot_fired3 += fired3; tot_cm3 += cm3; tot_spoof += spoof;
            if (!win && !tr[0]) { if (crash == CRASH_SHOT) blue_shot++; else blue_crash++; }
            if (win && !red_prev.alive == 0) red_dead++;
            if (verbose)
                printf("ep %2d %s dur %5.1fs fired<=3s %d (first at %.1fs) chaff<=3s %d spoofed %d | %s | blue crash_reason %d min_AGL %.0fm | red alive(prev) %d hp %.2f blue hp %.2f\n",
                       ep, sc, ticks * 0.1f, fired3, t_first_fire, cm3, spoof,
                       win ? "WIN" : tr[0] ? "TIMEOUT" : (crash == CRASH_SHOT ? "SHOT DOWN" : "CRASHED/OTHER"), crash, min_agl, red_prev.alive, red_prev.health, blue_prev.health, red_first);
            ep++; ticks = 0; fired3 = cm3 = spoof = 0; t_first_fire = -1.0f; red_first = -1.0f; min_agl = 1e9f; memset(spoofed, 0, sizeof(spoofed));
            JetState* nb = &e.jets[0]; ammo0[0] = nb->n_amraam; ammo0[1] = nb->n_aim9; ammo0[2] = nb->n_harm + nb->n_bomb; cm_ch0 = nb->cm_charges;
        }
    }
    printf("SUMMARY %s dr %.2f: %d episodes, wins %d (%.0f%%), timeouts %d, shot down %d, crashed/other %d | mean ordnance fired in first 3 s %.2f, chaff %.2f, spoofed missiles/ep %.2f\n",
           sc, dr, ep, wins, 100.0 * wins / (ep ? ep : 1), timeouts, blue_shot, blue_crash, (double)tot_fired3 / (ep ? ep : 1), (double)tot_cm3 / (ep ? ep : 1), (double)tot_spoof / (ep ? ep : 1));
    return 0;
}

/* viper_lookahead.c - test-time tactical lookahead. Clones the live ViperEnv (a plain ~7 KB struct), flies N candidate
   manoeuvres for a few seconds through the real simulator (all other jets, missiles and SAMs keep running their own
   logic) and scores the outcomes. Call it when a missile launch / SAM spike is detected and execute the winner for a while. */
#include <math.h>
#include <string.h>
#include "viper_env.h"
#include "viper_lookahead.h"
#include "viper_nn.h"

static const char* const NAMES[VIPER_LA_N] = { "continue(autopilot)", "break-left-6G", "break-right-6G", "split-S", "unload-dive", "zoom-climb" };
const char* viper_lookahead_name(int k) { return (k >= 0 && k < VIPER_LA_N) ? NAMES[k] : "?"; }

/* candidate action for step s (10 Hz decisions); -1 = hand over to the scripted autopilot */
int viper_lookahead_cand_action(int k, int s, int hold, int32_t* a) {
    if (k == 0 || s >= hold) return -1;
    a[0] = 4; a[1] = 5; a[2] = 6; a[3] = 4; a[4] = 0; a[5] = 0; a[6] = 0;
    switch (k) {
    case 1: a[0] = 9; a[1] = 0; if (s == 0) a[6] = 1; break;                  /* 7.5 G, -220 deg/s, chaff */
    case 2: a[0] = 9; a[1] = 10; if (s == 0) a[6] = 1; break;
    case 3: if (s < 8) { a[0] = 4; a[1] = 0; } else { a[0] = 10; a[1] = 5; } if (s == 0) a[6] = 1; break;   /* roll inverted, pull */
    case 4: a[0] = 3; a[1] = 5; break;                                         /* 0.5 G unload, full AB */
    case 5: a[0] = 8; a[1] = 5; break;                                         /* 6 G wings-level pull */
    }
    return 0;
}

int viper_lookahead_nn(const ViperEnv* live, int agent, int horizon, int hold, const ViperNN* nn, const float* h_in, float* scores, int32_t* best_first_action) {
    if (agent < 0 || agent >= live->n_agents || !live->jets[agent].alive) return -1;
    if (horizon < 1) horizon = 30;
    if (hold < 0 || hold > horizon) hold = horizon / 2;
    int threats0 = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (live->missiles[m].active && live->missiles[m].team != live->jets[agent].team && live->missiles[m].target == agent) threats0++;
    int best = 0; float best_s = -1e30f;
    for (int k = 0; k < VIPER_LA_N; k++) {
        ViperEnv e = *live;                                    /* the clone */
        float obs[VIPER_MAX_JETS * VIPER_OBS_DIM], fobs[VIPER_MAX_JETS * VIPER_OBS_DIM], fpriv[VIPER_MAX_JETS * VIPER_PRIV_DIM], rew[VIPER_MAX_JETS];
        int32_t act[VIPER_MAX_JETS * VIPER_ACT_BRANCHES]; unsigned char term[VIPER_MAX_JETS], trunc[VIPER_MAX_JETS];
        e.observations = obs; e.final_observations = fobs; e.final_privileged = fpriv; e.actions = act;
        e.rewards = rew; e.terminals = term; e.truncations = trunc;
        float hh[VNN_MAX_H]; if (nn) memcpy(hh, h_in, sizeof(float) * (size_t)viper_nn_hidden(nn));
        float minagl = 1e9f, emin = 1e9f, mdist = 1e9f; int dead = 0, t_dead = horizon;
        for (int s = 0; s < horizon; s++) {
            for (int i = 0; i < e.n_agents; i++) {
                int32_t* a = act + i * VIPER_ACT_BRANCHES;
                if (i == agent && viper_lookahead_cand_action(k, s, hold, a) >= 0) continue;
                if (i == agent && nn) { float o[VIPER_OBS_DIM]; viper_env_write_obs_agent(&e, i, o); viper_nn_step(nn, o, hh, NULL, a); }   /* the real policy flies the rest */
                else viper_autopilot_action(&e, i, a);
            }
            viper_env_step(&e);
            if (term[agent] || trunc[agent]) { dead = !e.jets[agent].alive || term[agent]; t_dead = s; break; }
            const JetState* j = &e.jets[agent];
            if (j->agl < minagl) minagl = j->agl;
            if (j->V < emin) emin = j->V;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
                const MissileState* ms = &e.missiles[m];
                if (ms->active && ms->team != j->team && ms->target == agent) {
                    float dx = ms->pos.x - j->rb.pos.x, dy = ms->pos.y - j->rb.pos.y, dz = ms->pos.z - j->rb.pos.z;
                    float d = sqrtf(dx * dx + dy * dy + dz * dz); if (d < mdist) mdist = d;
                }
            }
        }
        float sc = 0.0f;
        if (dead) sc = -100.0f + 0.5f * (float)t_dead;
        else {
            const JetState* j = &e.jets[agent];
            int threats1 = 0;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (e.missiles[m].active && e.missiles[m].team != j->team && e.missiles[m].target == agent) threats1++;
            sc += 4.0f * (float)(threats0 - threats1) - 2.0f * (float)threats1;             /* missiles defeated vs. still inbound */
            if (mdist < 1e8f) sc += fminf(mdist, 3000.0f) / 1000.0f;                           /* stand-off from the nearest threat */
            sc += fminf(j->V, 300.0f) / 100.0f + fminf(emin, 200.0f) / 100.0f;                 /* end energy and floor of the energy */
            if (minagl < 250.0f) sc -= 4.0f * (250.0f - minagl) / 250.0f;                      /* never skim the ground */
            if (j->agl < 150.0f && j->rb.vel.z > 20.0f) sc -= 6.0f;
        }
        if (scores) scores[k] = sc;
        if (sc > best_s) { best_s = sc; best = k; }
    }
    if (best_first_action) {
        int32_t a[VIPER_ACT_BRANCHES];
        if (viper_lookahead_cand_action(best, 0, hold, a) < 0) { ViperEnv e = *live; if (nn) { float o[VIPER_OBS_DIM], hh[VNN_MAX_H]; memcpy(hh, h_in, sizeof(float) * (size_t)viper_nn_hidden(nn)); viper_env_write_obs_agent(&e, agent, o); viper_nn_step(nn, o, hh, NULL, a); } else viper_autopilot_action(&e, agent, a); }
        memcpy(best_first_action, a, sizeof(a));
    }
    return best;
}

int viper_lookahead(const ViperEnv* live, int agent, int horizon, int hold, float* scores, int32_t* best_first_action) {
    return viper_lookahead_nn(live, agent, horizon, hold, NULL, NULL, scores, best_first_action);
}

/* trace_sead.c - forensic trace of domain-randomised SEAD episodes: why do they end at the 3000-tick timeout?  Diagnostic, not part of build.bat.
   build: cl /nologo /std:c11 /O2 /arch:AVX2 /fp:precise /D_CRT_SECURE_NO_WARNINGS /Icore\include core\src\*.c tests\trace_sead.c /Fe:build\trace_sead.exe
   usage: trace_sead <scripted | policy.bin> [timeouts_to_print=10] [episodes=400] [seed=101] [dr=1.0]
   Per traced timeout: SAMs / HARMs carried, HARMs fired and their fate, share of ticks with a SAM emitting / terrain-clear / both / present in the jet's
   observation, SAM siting (share of a ring of observer points with line of sight to the radar), closest approach, peak AGL, and why launch requests did
   not produce a launch. The aggregate over all episodes splits outcomes by whether the loadout can kill every SAM at all. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_nn.h"

#define NSAM VIPER_MAX_SAMS
enum { R_DWELL, R_NOHARM, R_COOLDOWN, R_NOT_EMITTING, R_OFF_AXIS, R_FIRE, R_N };
static const char* RNAME[R_N] = { "dwell<0.4s", "no HARM left", "cooldown", "all sites silent", "radiating site off-axis", "launch" };
enum { F_KILL, F_PK_MISS, F_TERRAIN, F_EXPIRED, F_DEAD_TGT, F_N };

typedef struct {
    int ns, harm0, fired, fate[F_N], ticks, emit, los, both, inobs, masked_inobs, cmd_ticks, run, max_run, reason[R_N];
    int any_other_valid;          /* refused launches where ANOTHER SAM was emitting and inside the cone */
    float min_d, max_agl, sector[NSAM], pit[NSAM];
    int kills;
} Ep;

static float off_axis(const JetState* j, Vec3 p) {
    Vec3 d = v3sub(p, j->rb.pos); float r = v3len(d); if (r < 1.0f) return 0.0f;
    return acosf(vclampf(v3dot(d, qrot(j->rb.q, v3(1, 0, 0))) / r, -1.0f, 1.0f));
}

static void siting(const ViperEnv* e, Ep* ep) {
    for (int s = 0; s < ep->ns; s++) {
        const SamState* sm = &e->sams[s];
        Vec3 radar = v3add(sm->pos, v3(0, 0, -12.0f));
        int n = 0, clear = 0; float ring = 0.0f;
        for (int b = 0; b < 36; b++) {
            float a = (float)b * 0.17453293f;
            ring += viper_ground_height(&e->world, sm->pos.x + 4000.0f * cosf(a), sm->pos.y + 4000.0f * sinf(a));
            for (int k = 1; k <= 3; k++) {
                float d = 10000.0f * (float)k, x = sm->pos.x + d * cosf(a), y = sm->pos.y + d * sinf(a);
                for (int h = 0; h < 2; h++) {
                    float z = viper_ground_height(&e->world, x, y) + (h ? 3000.0f : 800.0f);
                    n++; clear += viper_los_clear(&e->world, radar, v3(x, y, -z));
                }
            }
        }
        ep->sector[s] = (float)clear / (float)n;
        ep->pit[s] = ring / 36.0f - (-sm->pos.z);               /* > 0: mean terrain 4 km around the site is higher than the site */
    }
}

int main(int argc, char** argv) {
    const char* pilot = argc > 1 ? argv[1] : "scripted";
    int want = argc > 2 ? atoi(argv[2]) : 10, episodes = argc > 3 ? atoi(argv[3]) : 400;
    unsigned seed = argc > 4 ? (unsigned)atoi(argv[4]) : 101u; float dr = argc > 5 ? (float)atof(argv[5]) : 1.0f;
    ViperNN* nn = 0; float* h = 0; int nh = 0;
    if (strcmp(pilot, "scripted")) {
        nn = viper_nn_load(pilot); if (!nn) { printf("cannot load %s\n", pilot); return 1; }
        nh = viper_nn_hidden(nn); h = (float*)calloc((size_t)nh, sizeof(float));
    }
    static ViperEnv e; static float obs[4 * VIPER_OBS_DIM], rew[4], logits[64]; static int32_t act[4 * VIPER_ACT_BRANCHES]; static unsigned char te[4], tr[4];
    e.observations = obs; e.actions = act; e.rewards = rew; e.terminals = te; e.truncations = tr;
    viper_env_init(&e, seed, 1, SCEN_SEAD, 2); e.dr_scale = dr; viper_env_reset(&e); viper_env_write_obs(&e);
    int done_eps = 0, printed = 0;
    /* aggregate: [winnable][outcome 0 win,1 timeout,2 dead] */
    int agg[2][3] = { { 0 } }; int fired_hist_to[5] = { 0 }; long to_reason[R_N] = { 0 }; long to_other_valid = 0;
    double to_emit = 0, to_los = 0, to_both = 0, to_inobs = 0, to_sector = 0, to_pit = 0, to_mind = 0, to_maxagl = 0; int n_to = 0, to_fate[F_N] = { 0 }, to_unwin = 0;
    Ep ep; memset(&ep, 0, sizeof(ep)); int fresh = 1;
    /* every HARM of every episode: launch geometry and where it ended */
    static float l_rng[VIPER_MAX_MISSILES], l_agl[VIPER_MAX_MISSILES]; static int l_los[VIPER_MAX_MISSILES];
    int launches = 0, redundant = 0, hn[F_N] = { 0 }, h_los[2][2] = { { 0 } }; double hr[F_N] = { 0 }, ha[F_N] = { 0 }, hd[F_N] = { 0 }, hage[F_N] = { 0 }, hlos[F_N] = { 0 };
    while (done_eps < episodes) {
        if (fresh) {
            memset(&ep, 0, sizeof(ep)); ep.min_d = 1e9f; ep.ns = e.sams_total; ep.harm0 = e.jets[0].n_harm; siting(&e, &ep);
            if (nn) memset(h, 0, sizeof(float) * (size_t)nh);
            fresh = 0;
        }
        if (nn) viper_nn_step(nn, obs, h, logits, act); else viper_autopilot_action(&e, 0, act);
        const JetState* j = &e.jets[0];
        int anyE = 0, anyL = 0, anyB = 0;
        for (int s = 0; s < NSAM; s++) {
            const SamState* sm = &e.sams[s]; if (!sm->alive) continue;
            int em = sm->state != SAM_RADAR_OFF, lc = viper_los_clear(&e.world, v3add(sm->pos, v3(0, 0, -12.0f)), j->rb.pos);
            anyE |= em; anyL |= lc; anyB |= em && lc;
            float d = v3len(v3sub(sm->pos, j->rb.pos)); if (d < ep.min_d) ep.min_d = d;
            int in = 0; for (int k = 0; k < 16; k++) if (e.agent[0].ent[k] == ENT_SAM0 + s) in = 1;
            if (in && !lc) ep.masked_inobs++;
        }
        { int in = 0; for (int k = 0; k < 16; k++) if (e.agent[0].ent[k] >= ENT_SAM0 && e.agent[0].ent[k] < ENT_GROUND0) in = 1; ep.inobs += in; }
        ep.ticks++; ep.emit += anyE; ep.los += anyL; ep.both += anyB; if (j->agl > ep.max_agl) ep.max_agl = j->agl;
        if (act[5] == 4) {
            ep.cmd_ticks++; ep.run++; if (ep.run > ep.max_run) ep.max_run = ep.run;
            int r;
            if (!(j->sel_w == 4 && j->sel_t + 0.1f >= VIPER_LAUNCH_DWELL - 1e-3f)) r = R_DWELL;
            else if (j->n_harm <= 0) r = R_NOHARM;
            else {
                int ok = 0, radiating = 0;                                   /* same eligibility rule the launch code uses */
                for (int q = 0; q < NSAM; q++) if (e.sams[q].alive) { radiating |= e.sams[q].emit_age <= VIPER_HARM_MEMORY; ok |= viper_harm_eligible(&e, 0, q); }
                if (j->wpn_cd > 0.1f) r = R_COOLDOWN;
                else if (ok) r = R_FIRE;
                else r = radiating ? R_OFF_AXIS : R_NOT_EMITTING;
            }
            ep.reason[r]++;
        } else ep.run = 0;
        static MissileState prev[VIPER_MAX_MISSILES]; static uint8_t alive_prev[NSAM];
        memcpy(prev, e.missiles, sizeof(prev)); for (int s = 0; s < NSAM; s++) alive_prev[s] = e.sams[s].alive;
        int harm_before = j->n_harm;
        viper_env_step(&e);
        if (!(te[0] || tr[0])) {
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
                const MissileState* ms = &e.missiles[m];
                if (ms->active && ms->type == MSL_HARM && !prev[m].active) {       /* launched this step */
                    int s = ms->target - ENT_SAM0; const JetState* jj = &e.jets[0];
                    launches++; for (int q = 0; q < VIPER_MAX_MISSILES; q++) if (q != m && prev[q].active && prev[q].type == MSL_HARM && prev[q].target == ms->target) { redundant++; break; }
                    Vec3 sp = e.sams[s].pos; l_rng[m] = v3len(v3sub(sp, jj->rb.pos)); l_agl[m] = jj->agl;
                    l_los[m] = viper_los_clear(&e.world, v3add(sp, v3(0, 0, -12.0f)), jj->rb.pos);
                }
            }
            if (e.jets[0].n_harm < harm_before) ep.fired += harm_before - e.jets[0].n_harm;
            for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
                if (!(prev[m].active && prev[m].type == MSL_HARM && !e.missiles[m].active)) continue;
                int s = prev[m].target - ENT_SAM0, f;
                if (s >= 0 && s < NSAM && alive_prev[s] && !e.sams[s].alive) { f = F_KILL; ep.kills++; }
                else if (s >= 0 && s < NSAM && !alive_prev[s]) f = F_DEAD_TGT;
                else {
                    float d = v3len(v3sub(prev[m].mem, prev[m].pos));
                    float agl = -prev[m].pos.z - viper_ground_height(&e.world, prev[m].pos.x, prev[m].pos.y);
                    f = d < 250.0f ? F_PK_MISS : (agl < 150.0f ? F_TERRAIN : F_EXPIRED);
                }
                ep.fate[f]++;
                hn[f]++; hr[f] += l_rng[m]; ha[f] += l_agl[m]; hlos[f] += l_los[m]; hd[f] += v3len(v3sub(prev[m].mem, prev[m].pos)); hage[f] += prev[m].age;
                h_los[l_los[m]][f == F_KILL]++;
            }
        } else {
            int win = !tr[0] && rew[0] > 0.5f, timeout = tr[0] != 0;
            if (!win && !timeout && e.log.last_crash == 0) timeout = 0;
            int winnable = ep.harm0 >= ep.ns;
            agg[winnable][win ? 0 : (timeout ? 1 : 2)]++;
            if (timeout) {
                n_to++; to_unwin += !winnable; fired_hist_to[ep.fired > 4 ? 4 : ep.fired]++;
                for (int r = 0; r < R_N; r++) to_reason[r] += ep.reason[r];
                to_other_valid += ep.any_other_valid;
                for (int f = 0; f < F_N; f++) to_fate[f] += ep.fate[f];
                float sec = 0, pit = 0; for (int s = 0; s < ep.ns; s++) { sec += ep.sector[s]; pit += ep.pit[s]; }
                sec /= (float)ep.ns; pit /= (float)ep.ns;
                double T = ep.ticks ? ep.ticks : 1;
                to_emit += ep.emit / T; to_los += ep.los / T; to_both += ep.both / T; to_inobs += ep.inobs / T; to_sector += sec; to_pit += pit; to_mind += ep.min_d; to_maxagl += ep.max_agl;
                if (printed < want) {
                    int top = R_DWELL; for (int r = 1; r < R_FIRE; r++) if (ep.reason[r] > ep.reason[top]) top = r;
                    printf("ep%-3d SAM %d HARM %d fired %d [kill %d pk-miss %d terrain %d expired %d] | emit %3.0f%% los %3.0f%% both %3.0f%% SAM-in-obs %3.0f%% (masked-but-shown %4d) | site LOS %2.0f%% pit %+5.0fm | closest %5.1fkm peakAGL %5.0fm | HARM cmd %4d ticks longest %3d: dwell %d none %d cd %d silent %d offaxis %d fire-ok %d (other SAM valid %d)\n",
                           done_eps, ep.ns, ep.harm0, ep.fired, ep.fate[F_KILL], ep.fate[F_PK_MISS], ep.fate[F_TERRAIN], ep.fate[F_EXPIRED],
                           100 * ep.emit / T, 100 * ep.los / T, 100 * ep.both / T, 100 * ep.inobs / T, ep.masked_inobs, 100 * sec, pit, ep.min_d / 1000.0f, ep.max_agl,
                           ep.cmd_ticks, ep.max_run, ep.reason[R_DWELL], ep.reason[R_NOHARM], ep.reason[R_COOLDOWN], ep.reason[R_NOT_EMITTING], ep.reason[R_OFF_AXIS], ep.reason[R_FIRE], ep.any_other_valid);
                    printed++;
                }
            }
            done_eps++; fresh = 1;
        }
    }
    printf("== %s, dr %.1f, %d episodes\n", pilot, dr, done_eps);
    { static const char* FN[F_N] = { "kill", "pk-miss", "terrain", "expired", "dead-tgt" };
      printf("   HARM launches %d, of which %.1f%% at a site that already had a HARM on the way (a 'kill' fate also counts such a missile if it vanishes on the killing tick)\n", launches, launches ? 100.0 * redundant / launches : 0.0);
      printf("   every HARM (all episodes; shots whose episode ended on the same tick are not counted):\n");
      for (int f = 0; f < F_N; f++) if (hn[f]) printf("     %-8s %4d | launch range %5.1fkm AGL %6.0fm LOS-at-launch %3.0f%% | ended %6.0fm from target after %4.1fs\n", FN[f], hn[f], hr[f] / hn[f] / 1000, ha[f] / hn[f], 100 * hlos[f] / hn[f], hd[f] / hn[f], hage[f] / hn[f]);
      for (int l = 1; l >= 0; l--) { int n = h_los[l][0] + h_los[l][1]; printf("     kill rate with %s at launch: %.0f%% of %d\n", l ? "clear LOS " : "masked LOS", n ? 100.0 * h_los[l][1] / n : 0.0, n); } }
    for (int w = 1; w >= 0; w--) {
        int n = agg[w][0] + agg[w][1] + agg[w][2];
        printf("   loadout %s (HARMs %s SAMs): %3d eps (%4.1f%%) -> win %5.1f%%  timeout %5.1f%%  dead %5.1f%%\n", w ? "sufficient  " : "INSUFFICIENT", w ? ">=" : "< ", n, 100.0 * n / done_eps,
               n ? 100.0 * agg[w][0] / n : 0, n ? 100.0 * agg[w][1] / n : 0, n ? 100.0 * agg[w][2] / n : 0);
    }
    if (n_to) {
        printf("   timeouts: %d; with insufficient loadout %.0f%%; HARMs fired 0/1/2/3/4+: %d/%d/%d/%d/%d; fates kill %d pk-miss %d terrain %d expired %d dead-target %d\n",
               n_to, 100.0 * to_unwin / n_to, fired_hist_to[0], fired_hist_to[1], fired_hist_to[2], fired_hist_to[3], fired_hist_to[4], to_fate[0], to_fate[1], to_fate[2], to_fate[3], to_fate[4]);
        printf("   timeout means: emit %.0f%% los %.0f%% both %.0f%% SAM-in-obs %.0f%% | site LOS %.0f%% pit %+.0fm | closest %.1fkm peakAGL %.0fm\n",
               100 * to_emit / n_to, 100 * to_los / n_to, 100 * to_both / n_to, 100 * to_inobs / n_to, 100 * to_sector / n_to, to_pit / n_to, to_mind / n_to / 1000.0, to_maxagl / n_to);
        long tot = 0; for (int r = 0; r < R_N; r++) tot += to_reason[r];
        printf("   HARM-request ticks in timeouts (%ld):", tot); for (int r = 0; r < R_N; r++) printf(" %s %.1f%%", RNAME[r], tot ? 100.0 * to_reason[r] / tot : 0.0);
        printf(" | refused while another SAM was valid: %ld ticks\n", to_other_valid);
    }
    return 0;
}

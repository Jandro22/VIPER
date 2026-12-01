/* test_helo_env.c - the anti-armour helicopter mission (core/src/viper_helo_env.c).
 *   1. a new episode: units, observation and mask
 *   2. missiles: a hit with the target held in sight, a miss when it is not, a lofted shot beyond the direct range
 *   3. air defence: sight, the acoustic cue, a launch, and its seeker
 *   4. scripted baselines over the Isle of Man: doing nothing, flying in high, nap of the earth with pop-ups
 * Run from the repository root: build\test_helo_env.exe [episodes per baseline, default 64] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_vmap.h"
#include "viper_helo_env.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); fails += !ok_; } while (0)

static ViperHeloEnv e, copy;
static float obs[VIPER_HELO_OBS_DIM], rew[1];
static unsigned char mask[VIPER_HELO_MASK_DIM], term[1], trunc_[1];
static int32_t act[VIPER_HELO_BRANCHES];

static void bind(ViperHeloEnv* x) { x->observations = obs; x->masks = mask; x->actions = act; x->rewards = rew; x->terminals = term; x->truncations = trunc_; }
static void start(uint32_t seed, int level, int island) { bind(&e); viper_helo_env_init(&e, seed, level, island); }
static void command(int tgt, int fwd, int lat, int alt, int turn, int fire) {
    act[HA_TGT] = tgt; act[HA_FWD] = fwd; act[HA_LAT] = lat; act[HA_ALT] = alt; act[HA_TURN] = turn; act[HA_FIRE] = fire;
}
/* the helicopter hovering `range` m south of the first vehicle, `height` m up, facing it */
static void post(float range, float height) {
    const Vec3 t = e.armour[0].pos;
    const float x = t.x - range, y = t.y;
    viper_helo_reset(&e.heli, &e.params, &e.world, v3(x, y, -(viper_ground_height(&e.world, x, y) + height)), 0.0f, 0.0f);
    viper_helo_env_write_obs(&e);
}
static const float* entity(int slot) { return obs + VIPER_HELO_OWN_DIM + slot * VIPER_HELO_ENT_DIM; }
static int fire_legal(int slot) { return mask[VIPER_HELO_VM_FIRE + slot * VIPER_HELO_N_FIRE + 1]; }

static void test_start(void) {
    printf("[a new episode]\n");
    start(7u, 3, 0);
    int armour = 0, teams = 0, finite = 1;
    for (int k = 0; k < HELO_ARMOUR; k++) armour += e.armour[k].alive;
    for (int k = 0; k < HELO_SHORADS; k++) teams += e.team[k].alive;
    for (int k = 0; k < VIPER_HELO_OBS_DIM; k++) finite &= isfinite(obs[k]) != 0;
    const float r = sqrtf(powf(e.heli.rb.pos.x - e.objective.x, 2) + powf(e.heli.rb.pos.y - e.objective.y, 2));
    CHECK(armour == 4 && teams >= 1 && teams <= 3 && e.radar.alive && r > 8900.0f && r < 12100.0f,
          "4 vehicles, %d air-defence teams and the radar; the helicopter starts %.1f km out", teams, r / 1000.0f);
    CHECK(finite && entity(0)[0] == 1.0f && entity(0)[1 + HT_ARMOUR] == 1.0f && entity(VIPER_HELO_SLOT_SHORAD)[0] == 0.0f &&
          mask[VIPER_HELO_VM_TGT + 0] && !fire_legal(0) && obs[11] == 1.0f,
          "observation finite; vehicles briefed, unseen teams absent, no shot from beyond 8 km, four missiles");
}

static void test_missiles(void) {
    printf("[anti-armour missiles]\n");
    int killed = 0, tries = 0; float got = 0.0f, flown = 0.0f;
    for (uint32_t seed = 11u; seed < 17u && !killed; seed++, tries++) {
        start(seed, 0, 0); post(5000.0f, 60.0f);
        CHECK(fire_legal(0), "at 5 km, facing it, a shot is legal");
        command(0, 1, 2, 4, 0, 1); viper_helo_env_step(&e); got = rew[0];
        command(0, 1, 2, 4, 0, 0);
        for (int k = 0; k < 150 && e.armour[0].alive; k++) { viper_helo_env_step(&e); got += rew[0]; flown = e.time_s; }
        killed = !e.armour[0].alive;
    }
    CHECK(killed && flown > 10.0f && flown < 25.0f && fabsf(got - (HELO_R_ARMOUR - HELO_R_MISSILE - HELO_R_TIME * flown / HELO_DECISION_S)) < 0.02f,
          "held in sight it hits after %.1f s of flight (reward %+.2f, %d shot%s)", flown, got, tries, tries == 1 ? "" : "s");
    int blind = 0;
    for (uint32_t seed = 21u; seed < 27u; seed++) {
        start(seed, 0, 0); post(5000.0f, 60.0f);
        command(0, 1, 2, 4, 0, 1); viper_helo_env_step(&e);
        command(0, 1, 2, 4, 8, 0);                      /* face 150 degrees off the target: the designator leaves it */
        for (int k = 0; k < 150; k++) viper_helo_env_step(&e);
        blind += !e.armour[0].alive;
    }
    CHECK(blind == 0, "turned away before the terminal phase, six shots out of six miss");
    start(31u, 0, 0); post(7600.0f, 60.0f);
    command(0, 1, 2, 4, 0, 1); viper_helo_env_step(&e);
    int lofted = 0; float top = 0.0f;
    command(0, 1, 2, 4, 0, 0);
    for (int k = 0; k < 140 && e.shot[0].active; k++) {
        lofted |= e.shot[0].lofted;
        top = fmaxf(top, -e.shot[0].pos.z - viper_ground_height(&e.world, e.shot[0].pos.x, e.shot[0].pos.y)); viper_helo_env_step(&e);
    }
    CHECK(lofted && top > 150.0f, "beyond 7.1 km the shot is lofted (up to %.0f m)", top);
    start(32u, 0, 0); post(9000.0f, 60.0f);
    CHECK(!fire_legal(0), "no shot from 9 km");
}

static void test_defences(void) {
    printf("[air defence]\n");
    int fired = 0, lost = 0; float first = 0.0f, firsts = 0.0f;
    for (uint32_t seed = 41u; seed < 57u; seed++) {
        start(seed, 1, 0);
        const Vec3 t = e.team[0].pos;
        viper_helo_reset(&e.heli, &e.params, &e.world, v3(t.x - 3500.0f, t.y, -(viper_ground_height(&e.world, t.x - 3500.0f, t.y) + 60.0f)), 0.0f, 0.0f);
        command(VIPER_NONE_SLOT, 1, 2, 4, 0, 0);
        first = -1.0f;
        for (int k = 0; k < 200; k++) {
            viper_helo_env_step(&e);
            if (term[0] || trunc_[0]) break;
            if (first < 0.0f && e.now.seekers) first = e.time_s;
        }
        fired += first >= 0.0f; firsts += fmaxf(first, 0.0f); lost += e.episodes > 0 && e.last.end == HELO_END_SHOT;
    }
    CHECK(fired == 16 && firsts / 16.0f > 3.5f && firsts / 16.0f < 6.0f && lost >= 10,
          "a helicopter hovering in sight 3.5 km away is fired on after %.1f s and shot down in %d of 16", firsts / 16.0f, lost);
    start(61u, 1, 0);
    const Vec3 t = e.team[0].pos;
    viper_helo_reset(&e.heli, &e.params, &e.world, v3(t.x - 1500.0f, t.y, -(viper_ground_height(&e.world, t.x - 1500.0f, t.y) + 60.0f)), 0.0f, 0.0f);
    command(VIPER_NONE_SLOT, 1, 2, 4, 0, 0); viper_helo_env_step(&e);
    CHECK(e.team[0].cue_s > 9.0f, "within earshot a team is cued");
    for (int k = 0; k < 60 && !e.now.seekers; k++) viper_helo_env_step(&e);
    CHECK(e.now.seekers && e.time_s < 2.9f, "and fires after %.1f s", e.time_s);

    ViperHeloEnv* a = &e;
    start(71u, 3, 0); command(0, 4, 2, 1, 0, 0);
    for (int k = 0; k < 100; k++) viper_helo_env_step(a);
    memcpy(&copy, a, sizeof copy);
    static float first_obs[VIPER_HELO_OBS_DIM];
    for (int k = 0; k < 50; k++) viper_helo_env_step(a);
    memcpy(first_obs, obs, sizeof obs);
    memcpy(a, &copy, sizeof copy);
    for (int k = 0; k < 50; k++) viper_helo_env_step(a);
    CHECK(!memcmp(first_obs, obs, sizeof obs), "the same state and actions give the same observation, bit for bit");
}

typedef struct { float ret, success, shot, crash, vehicles, fired, time, exposed; } Sum;

static Sum baseline(int kind, int episodes) {
    Sum s; memset(&s, 0, sizeof s);
    for (int n = 0; n < episodes; n++) {
        start(900001u + 7919u * (uint32_t)n, 2, 1);
        for (int k = 0; k < 1600; k++) {
            viper_helo_env_script(&e, kind, act);
            viper_helo_env_step(&e);
            if (term[0] || trunc_[0]) break;
        }
        const HeloResult* r = &e.last;
        s.ret += r->ret; s.success += r->success; s.shot += r->end == HELO_END_SHOT; s.crash += r->end == HELO_END_CRASH;
        s.vehicles += r->armour; s.fired += r->fired; s.time += r->time_s; s.exposed += r->exposed_s;
    }
    const float k = 1.0f / (float)episodes;
    s.ret *= k; s.success *= k; s.shot *= k; s.crash *= k; s.vehicles *= k; s.fired *= k; s.time *= k; s.exposed *= k;
    return s;
}

static void test_baselines(int episodes) {
    printf("[scripted baselines, Isle of Man, level 2, %d episodes each]\n", episodes);
    const char* name[3] = { "do nothing", "fly in high", "nap of the earth + pop-up" };
    Sum s[3];
    for (int k = 0; k < 3; k++) {
        s[k] = baseline(k, episodes);
        printf("    %-26s reward %+.2f  vehicles %.2f of 4  success %.2f  shot down %.2f  crashed %.2f  missiles %.2f  exposed %.0f s  %.0f s\n",
               name[k], s[k].ret, s[k].vehicles, s[k].success, s[k].shot, s[k].crash, s[k].fired, s[k].exposed, s[k].time);
    }
    CHECK(s[2].ret > s[0].ret + 0.5f && s[2].vehicles > 0.5f, "the pop-up attack beats doing nothing and destroys vehicles");
    CHECK(s[2].ret > s[1].ret && s[2].shot < s[1].shot, "and it beats flying in high, with fewer helicopters shot down");
    CHECK(s[2].crash < 0.1f, "the pop-up script rarely flies into anything (%.2f)", s[2].crash);
}

int main(int argc, char** argv) {
    printf("helicopter mission (observation %d, mask %d, schema %08x)\n", VIPER_HELO_OBS_DIM, VIPER_HELO_MASK_DIM, viper_helo_schema_hash());
    test_start(); test_missiles(); test_defences();
    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { printf("  FAIL  core/data/isle_of_man.vmap missing\n"); return 1; }
    test_baselines(argc > 1 ? atoi(argv[1]) : 64);
    printf(fails ? "FAILED: %d\n" : "all ok\n", fails);
    return fails != 0;
}

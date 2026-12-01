/* test_sam.c - the ground-defence operator interface (core/src/viper_sam.c).
 *
 *   1. observation and mask: what an operator is told, and what it may target
 *   2. the executor: search, track, launch, a new target, shutdown, silence
 *   3. the scripted doctrine said in the same actions
 *   4. rewards: interceptor spent, damage done, site lost
 *   5. the optical tracker, and ground attack on a defended convoy
 * Run from the repository root: build\test_sam.exe */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_sam.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); fails += !ok_; } while (0)

static ViperEnv e, copy;
static float obs[VIPER_OBS_DIM], rew[1];
static unsigned char mask[VIPER_MASK_DIM], term[1], trunc_[1];
static int32_t act[VIPER_ACT_BRANCHES];
static float so[VIPER_SAM_OBS_DIM];
static unsigned char sm_[VIPER_SAM_MASK_DIM];
static const float DEG = 0.017453293f, DT = 0.1f;

static void place(int i, float x, float y, float alt, float hdg_deg) {
    JetState* j = &e.jets[i];
    const float h = hdg_deg * DEG;
    j->rb.pos = v3(x, y, -alt); j->rb.q = qfrom_euler(0.0f, 0.0f, h); j->rb.vel = v3(250.0f * cosf(h), 250.0f * sinf(h), 0.0f);
    j->yaw = h; j->alive = 1; j->health = 1.0f; j->radar_on = 1; j->target = ENT_NONE; j->cm_timer = 0.0f;
    j->agl = alt - viper_ground_height(&e.world, x, y);
}

/* flat ground, one externally controlled site at the origin, two blue jets 20 and 25 km east, high and coming in */
static void fresh(void) {
    memset(&e, 0, sizeof e);
    e.observations = obs; e.masks = mask; e.actions = act; e.rewards = rew; e.terminals = term; e.truncations = trunc_;
    viper_env_init(&e, 4242u, 1, SCEN_BVR, 2);
    e.dr_scale = 0.0f; e.next_episode_seed = 4242u; e.next_episode_level = 2; viper_env_reset(&e);
    viper_world_default(&e.world);
    e.n_jets = 2; e.jets[0].team = 0; e.jets[1].team = 0;
    memset(e.missiles, 0, sizeof e.missiles); memset(e.sams, 0, sizeof e.sams); memset(e.ground, 0, sizeof e.ground);
    e.n_traffic = 0; memset(e.traffic, 0, sizeof e.traffic);
    SamState* s = &e.sams[0];
    s->pos = v3(0, 0, -viper_ground_height(&e.world, 0, 0)); s->alive = 1; s->missiles = 8; s->state = SAM_SEARCH; s->target = -1;
    s->range_mult = 1.0f; s->pk_mult = 1.0f; s->blink_on = 20.0f; s->blink_off = 0.0f; s->blink_left = 20.0f;
    e.sam_external = 1; memset(e.sam_rew, 0, sizeof e.sam_rew); viper_sam_reset_actions(&e);
    place(0, 20000.0f, 0.0f, 6000.0f, 180.0f); place(1, 25000.0f, 3000.0f, 6000.0f, 180.0f);
}

static void command(int tgt, int radar, int launch, int shut) {
    const int32_t a[4] = { tgt, radar, launch, shut };
    viper_sam_set_action(&e, 0, a);
}

static void run(float seconds) { for (float t = 0.0f; t < seconds - 0.5f * DT; t += DT) viper_defenses_step(&e, DT); }

static const float* entity(int slot) { return so + VIPER_SAM_OWN_DIM + slot * VIPER_SAM_ENT_DIM; }
static int launch_ok(int tgt) { return sm_[VIPER_SAM_VM_LAUNCH + tgt * VIPER_SAM_N_LAUNCH + 1]; }

static void test_obs(void) {
    printf("[observation and mask]\n");
    fresh();
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(so[SAM_SEARCH] == 1.0f && so[4] == 1.0f && so[30] == 1.0f, "own state: searching, 8 missiles, alive");
    CHECK(entity(0)[0] == 1.0f && entity(0)[1 + SAMT_AIRCRAFT] == 1.0f && entity(0)[18] == 1.0f && entity(1)[0] == 1.0f,
          "both jets seen by the site's own radar");
    CHECK(sm_[VIPER_SAM_VM_TGT + 0] && sm_[VIPER_SAM_VM_TGT + 1] && !sm_[VIPER_SAM_VM_TGT + 2] && sm_[VIPER_SAM_VM_TGT + VIPER_NONE_SLOT],
          "legal targets: the two jets and none");
    CHECK(!launch_ok(0), "no launch before a track");
    e.sams[0].state = SAM_RADAR_OFF; e.sams[0].timer = 10.0f;
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(entity(0)[0] == 1.0f && entity(0)[21] == 1.0f && entity(0)[9] == 0.0f && !sm_[VIPER_SAM_VM_TGT + 0],
          "radar off: a radiating jet is a bearing only, and cannot be targeted");
    e.jets[0].radar_on = 0;
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(entity(0)[0] == 0.0f, "radar off and the jet silent: nothing");
    SamState* ally = &e.sams[1];
    *ally = e.sams[0]; ally->pos = v3(0, 8000.0f, -viper_ground_height(&e.world, 0, 8000.0f)); ally->state = SAM_SEARCH; ally->timer = 0.0f;
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(entity(0)[20] == 1.0f && sm_[VIPER_SAM_VM_TGT + 0] && entity(VIPER_SAM_SLOT_ALLY)[1 + SAMT_ALLY] == 1.0f,
          "a radiating neighbour supplies the position over the network");
    e.sams[0].alive = 0;
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(so[30] == 0.0f && !sm_[VIPER_SAM_VM_TGT + 0] && sm_[VIPER_SAM_VM_RADAR + SAMR_OFF] && !sm_[VIPER_SAM_VM_RADAR + SAMR_TRACK],
          "a dead site reports nothing and may do nothing");
}

static void test_executor(void) {
    printf("[executor]\n");
    fresh(); command(0, SAMR_TRACK, 0, 0);
    run(1.5f); CHECK(e.sams[0].state == SAM_SEARCH && e.sams[0].target == 0, "still acquiring after 1.5 s");
    run(1.0f); CHECK(e.sams[0].state == SAM_TRACK, "tracking after 2.5 s");
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(launch_ok(0) && !launch_ok(1) && entity(0)[24] == 1.0f, "a launch may be ordered on the tracked jet only");
    run(2.0f); CHECK(e.sams[0].state == SAM_LAUNCH && e.sams[0].missiles == 8, "ready after 4.5 s, holding fire");
    command(0, SAMR_TRACK, 1, 0); run(0.2f);
    CHECK(e.sams[0].missiles == 7 && e.sam_act[SA_LAUNCH] == 0 && fabsf(e.sam_rew[0] + VIPER_SAM_LAUNCH_COST) < 1e-6f,
          "one launch ordered, one flown, charged %.2f", -e.sam_rew[0]);
    run(8.0f); CHECK(e.sams[0].missiles == 7, "the order is used up: no second launch");
    command(1, SAMR_TRACK, 1, 0); run(0.2f);
    CHECK(e.sams[0].state == SAM_SEARCH && e.sams[0].target == 1 && e.sams[0].missiles == 7, "a new target restarts the sequence");
    fresh(); command(0, SAMR_SEARCH, 1, 0); run(6.0f);
    CHECK(e.sams[0].state == SAM_SEARCH && e.sams[0].dwell > 5.0f && e.sams[0].missiles == 8, "search mode only builds acquisition time");
    command(0, SAMR_TRACK, 0, 0); run(0.1f); CHECK(e.sams[0].state == SAM_TRACK, "the cued track is immediate");
    command(0, SAMR_TRACK, 0, 1); run(0.2f);
    CHECK(e.sams[0].state == SAM_RADAR_OFF && e.sams[0].target < 0 && e.sam_act[SA_SHUT] == 0, "shutdown ordered");
    run(4.0f); CHECK(e.sams[0].state == SAM_RADAR_OFF && e.sams[0].emit_age > 3.5f, "silent for the 5 s");
    run(1.5f); CHECK(e.sams[0].state != SAM_RADAR_OFF, "back on afterwards");
    command(0, SAMR_OFF, 1, 0); run(30.0f);
    CHECK(e.sams[0].state == SAM_RADAR_OFF && e.sams[0].missiles == 8, "off stays off and does not shoot");
    fresh(); place(0, 90000.0f, 0.0f, 6000.0f, 180.0f); command(0, SAMR_TRACK, 1, 0); run(6.0f);
    CHECK(e.sams[0].state == SAM_SEARCH && e.sams[0].target < 0 && e.sams[0].missiles == 8, "an unseen target cannot be tracked");
}

static void test_doctrine(void) {
    printf("[scripted doctrine in the same actions]\n");
    fresh();
    int32_t a[4];
    memcpy(&copy, &e, sizeof e);
    viper_sam_script_action(&e, 0, a);
    CHECK(memcmp(&copy, &e, sizeof e) == 0, "asking for the action changes nothing");
    CHECK(a[SA_TGT] == 0 && a[SA_RADAR] == SAMR_TRACK && a[SA_LAUNCH] == 0, "nearest jet, track, no launch yet");
    for (int k = 0; k < 6; k++) { viper_sam_script_action(&e, 0, a); viper_sam_set_action(&e, 0, a); run(1.0f); }
    CHECK(e.sams[0].missiles < 8, "it fires once ready (%d left)", e.sams[0].missiles);
    MissileState* h = &e.missiles[20];
    h->active = 1; h->type = MSL_HARM; h->target = ENT_SAM0; h->age = 3.0f; h->pos = v3(10000.0f, 0, -3000.0f); h->vel = v3(-500.0f, 0, 0);
    viper_sam_script_action(&e, 0, a);
    CHECK(a[SA_RADAR] == SAMR_OFF && a[SA_SHUT] > 0, "shuts down for an inbound anti-radiation missile");
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(so[28] == 1.0f && so[29] < 1.0f && entity(VIPER_SAM_SLOT_ARM)[1 + SAMT_ARM] == 1.0f, "and sees it in its observation");
}

static void test_rewards(void) {
    printf("[rewards]\n");
    int hits = 0; float got = 0.0f;
    for (int trial = 0; trial < 6 && !hits; trial++) {
        fresh(); e.rng_state = 99u + (uint32_t)trial * 7919u;
        command(0, SAMR_TRACK, 1, 0);
        for (int k = 0; k < 700 && !hits; k++) {
            viper_defenses_step(&e, DT); viper_weapons_step(&e, DT);
            for (int i = 0; i < e.n_jets; i++) e.jets[i].rb.pos = v3add(e.jets[i].rb.pos, v3scale(e.jets[i].rb.vel, DT));
            if (e.jets[0].health < 1.0f) { hits = 1; got = e.sam_rew[0]; }
        }
    }
    const float dmg = 1.0f - fmaxf(e.jets[0].health, 0.0f);
    const float want = dmg + (e.jets[0].alive ? 0.0f : VIPER_SAM_KILL_BONUS) - VIPER_SAM_LAUNCH_COST * (8 - e.sams[0].missiles);
    CHECK(hits && fabsf(got - want) < 1e-5f, "an interceptor hit pays damage and kill minus the missiles spent (%.3f, expected %.3f)", got, want);
    fresh();
    MissileState* b = &e.missiles[0];
    b->active = 1; b->type = MSL_BOMB; b->owner = 0; b->target = ENT_NONE;
    b->pos = v3add(e.sams[0].pos, v3(0, 0, -2.0f)); b->vel = v3(0, 0, 100.0f);
    viper_weapons_step(&e, DT);
    CHECK(!e.sams[0].alive && fabsf(e.sam_rew[0] + VIPER_SAM_LOSS) < 1e-6f, "losing the site costs %.1f", -e.sam_rew[0]);
    viper_env_reset(&e);
    CHECK(e.sam_act[SA_TGT] == VIPER_NONE_SLOT && e.sam_act[SA_RADAR] == SAMR_SEARCH && !e.sam_act[SA_LAUNCH], "a new episode starts searching");
}

static void drop_bomb(Vec3 at) {
    MissileState* b = &e.missiles[0];
    memset(b, 0, sizeof *b);
    b->active = 1; b->type = MSL_BOMB; b->owner = 0; b->target = ENT_NONE; b->pos = v3add(at, v3(0, 0, -2.0f)); b->vel = v3(0, 0, 100.0f);
    viper_weapons_step(&e, DT);
}

static void test_defended_asset(void) {
    printf("[optical tracker and defended convoy]\n");
    fresh(); place(0, 12000.0f, 0.0f, 3000.0f, 180.0f); e.sams[0].state = SAM_RADAR_OFF; e.sams[0].timer = 0.0f; e.jets[0].radar_on = 0;
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(entity(0)[0] == 0.0f, "dark site, silent jet, no tracker: nothing");
    e.sam_eo_m = 20000.0f;
    viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(entity(0)[0] == 1.0f && entity(0)[30] == 1.0f && entity(0)[21] == 0.0f && fabsf(entity(0)[9] - 0.155f) < 0.01f &&
          sm_[VIPER_SAM_VM_TGT + 0] && so[31] == 0.5f, "the optical tracker places it with the radar off, and it may be targeted");
    e.jets[1].radar_on = 0; viper_sam_write_obs(&e, 0, so, sm_);
    CHECK(!viper_sam_optical(&e, 0, 1) && entity(1)[0] == 0.0f, "a silent jet beyond the tracker's range: nothing");
    command(0, SAMR_TRACK, 1, 0); run(4.6f);
    CHECK(e.sams[0].missiles == 7, "lighting up on it from dark: a launch within 4.6 s");

    memset(&e, 0, sizeof e);
    e.observations = obs; e.masks = mask; e.actions = act; e.rewards = rew; e.terminals = term; e.truncations = trunc_;
    viper_env_init(&e, 99u, 1, SCEN_CAS, 4);
    int sites = 0, harms0 = e.jets[0].n_harm;
    CHECK(e.sams_total == 0 && harms0 == 0, "by default ground attack has no sites and no anti-radiation missiles");
    e.def_sites = 3; e.def_harms = 2; e.next_episode_seed = 99u; e.next_episode_level = 4; viper_env_reset(&e);
    for (int s = 0; s < VIPER_MAX_SAMS; s++) sites += e.sams[s].alive;
    CHECK(sites >= 1 && sites <= 3 && sites == e.sams_total && e.jets[0].n_harm == 2 && e.jets[0].n_bomb > 0,
          "defended: %d sites, the bomber carries %d bombs and %d anti-radiation missiles", sites, e.jets[0].n_bomb, e.jets[0].n_harm);
    int armor = -1, flak = -1;
    for (int g = 0; g < VIPER_MAX_GROUND; g++) {
        if (armor < 0 && e.ground[g].alive && e.ground[g].type == GU_HOSTILE_ARMOR) armor = g;
        if (flak < 0 && e.ground[g].alive && e.ground[g].type == GU_HOSTILE_AAA) flak = g;
    }
    float far_m = 1.0e9f;
    for (int s = 0; s < sites; s++) far_m = fminf(far_m, v3len(v3sub(e.sams[s].pos, e.ground[armor].pos)));
    CHECK(far_m < 9000.0f, "the nearest site stands %.1f km from the convoy", far_m / 1000.0f);
    memset(e.sam_rew, 0, sizeof e.sam_rew);
    e.ground[flak].pos.x += 500.0f; drop_bomb(e.ground[flak].pos);
    CHECK(!e.ground[flak].alive && e.sam_rew[0] == 0.0f, "a flak unit is not the asset");
    e.ground[armor].pos.y += 700.0f; drop_bomb(e.ground[armor].pos);
    int equal = 1; for (int s = 1; s < sites; s++) equal &= e.sam_rew[s] == e.sam_rew[0];
    CHECK(!e.ground[armor].alive && equal && fabsf(e.sam_rew[0] * sites + VIPER_SAM_ASSET_LOSS / 4.0f) < 1e-5f,
          "one of four vehicles: the sites together lose %.2f, shared equally", -e.sam_rew[0] * sites);
}

int main(void) {
    printf("ground-defence interface (observation %d, mask %d, schema %08x)\n", VIPER_SAM_OBS_DIM, VIPER_SAM_MASK_DIM, viper_sam_schema_hash());
    test_obs(); test_executor(); test_doctrine(); test_rewards(); test_defended_asset();
    printf(fails ? "FAILED: %d\n" : "all ok\n", fails);
    return fails != 0;
}

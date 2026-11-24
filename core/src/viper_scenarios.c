/* viper_scenarios.c - procedural scenario generators: Traffic ops, BVR, WVR, SEAD, CAS, Mixed. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"

static void arm(JetState* j, int team, int amraam, int aim9, int harm, int bomb) {
    j->team = (uint8_t)team; j->health = 1.0f; j->radar_on = 1; j->target = ENT_NONE;
    j->n_amraam = (int16_t)amraam; j->n_aim9 = (int16_t)aim9; j->n_harm = (int16_t)harm; j->n_bomb = (int16_t)bomb;
    j->gun_rounds = 511; j->cm_charges = 30; j->cm_timer = 0.0f;
    j->n_stores = (uint8_t)(amraam + aim9 + harm + bomb);
    j->stores_kg = 110.0f * (amraam + aim9) + 360.0f * harm + 230.0f * bomb + 200.0f;
    j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
}

static void spawn_air(ViperEnv* e, int i, float x, float y, float alt, float hdg, float spd, int team,
                      int am, int a9, int hm, int bm) {
    JetState* j = &e->jets[i];
    viper_jet_spawn_air(j, x, y, alt + e->world.ground_elev, hdg, spd);
    arm(j, team, am, a9, hm, bm);
    viper_jet_refresh(j, &e->world);
    viper_flcs_prime(j);
}

static void red_pilot(ViperEnv* e, int i, Vec3 wp) {
    AgentState* a = &e->agent[i];
    a->intent.mode = MODE_ENGAGE_AIR; a->intent.roe = 1; a->intent.override_ok = 1;
    a->intent.aggr = vclampf(0.35f + 0.06f * (float)e->curriculum_level, 0.0f, 1.0f);
    a->intent.wp = wp; a->intent.des_alt = 5000.0f; a->intent.des_speed = 250.0f;
}

static void agent_intent(ViperEnv* e, int i, int mode, Vec3 wp, float alt, float spd, int roe) {
    AgentState* a = &e->agent[i];
    a->intent.mode = (uint8_t)mode; a->intent.wp = wp; a->intent.des_alt = alt; a->intent.des_speed = spd;
    a->intent.roe = (uint8_t)roe; a->intent.aggr = 0.7f; a->intent.override_ok = 1;
}

static void gen_traffic_ops(ViperEnv* e) {
    int landing = (viper_rnd(e) % 100) < 50;
    e->n_jets = e->n_agents;
    int nt = e->curriculum_level / 2; if (nt > 5) nt = 5;
    float final_range = e->curriculum_level == 0 ? 1800.0f :
                        e->curriculum_level == 1 ? 2400.0f :
                        e->curriculum_level == 2 ? 4000.0f : 6500.0f;
    for (int i = 0; i < e->n_agents; i++) {
        AgentState* a = &e->agent[i];
        if (!landing) {
            JetState* j = &e->jets[i];
            viper_jet_spawn_ground(j, -150.0f * (float)i, 0.0f, e->runway.heading, &e->world);
            arm(j, 0, 0, 0, 0, 0); j->stores_kg = 400.0f; j->n_stores = 2; j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
            viper_jet_refresh(j, &e->world); viper_flcs_prime(j); j->flcs_ground_mode = 1;
            a->atc = ATC_HOLD_SHORT; a->hold_timer = 1.0f + 6.0f * (float)i + viper_rndf(e, 0, 3.0f);
            agent_intent(e, i, MODE_TAKEOFF_TRANSIT, v3(9000.0f, viper_rndf(e, -3000, 3000), -2000.0f), 1500.0f, 200.0f, 0);
        } else {
            /* Arrivals enter on a stabilized final; lateral pattern variation
               belongs in ATC/pattern-entry scenarios, not the landing teacher gate. */
            float along_start = final_range + 700.0f * (float)i;
            float alt_start = (along_start + 300.0f) * tanf(3.0f * 0.017453293f) + 20.0f;
            spawn_air(e, i, -along_start, 0.0f, alt_start,
                      e->runway.heading, 110.0f, 0, 0, 0, 0, 0);
            e->jets[i].stores_kg = 400.0f; e->jets[i].n_stores = 2;
            e->jets[i].gear_pos = 1.0f; e->jets[i].gear_cmd = 1;
            e->jets[i].flcs_ground_mode = 1;
            a->atc = ATC_CLEARED_LAND; a->takeoff_done = 1;
            agent_intent(e, i, MODE_LAND, v3(300.0f, 0, 0), 0.0f, 78.0f, 0);
        }
    }
    viper_traffic_spawn(e, nt);
    e->max_ticks = 2400;
}

static void gen_air_combat(ViperEnv* e, int wvr) {
    int n = e->n_agents;
    int nr = n; if (n + nr > VIPER_MAX_JETS) nr = VIPER_MAX_JETS - n;
    e->n_jets = (uint8_t)(n + nr);
    float L = (float)e->curriculum_level / 10.0f;
    float sep = wvr ? viper_rndf(e, 3000.0f, 6000.0f) : (20000.0f + 50000.0f * L * viper_rndf(e, 0.5f, 1.0f));
    float alt = wvr ? 4000.0f : viper_rndf(e, 5000.0f, 8000.0f);
    for (int i = 0; i < n; i++) {
        spawn_air(e, i, -sep * 0.5f, ((float)i - 0.5f * (float)(n - 1)) * 1500.0f, alt + 300.0f * (float)i, 0.0f, 250.0f, 0,
                  wvr ? 0 : 4, 2, 0, 0);
        agent_intent(e, i, MODE_ENGAGE_AIR, v3(sep * 0.5f, 0, -alt), alt, 250.0f, 1);
    }
    for (int k = 0; k < nr; k++) {
        float yaw_off = wvr ? viper_rndf(e, -2.5f, 2.5f) : viper_rndf(e, -0.2f, 0.2f);
        spawn_air(e, n + k, sep * 0.5f, ((float)k - 0.5f * (float)(nr - 1)) * 1500.0f + viper_rndf(e, -500, 500), alt, 3.14159f + yaw_off,
                  250.0f, 1, wvr ? 0 : 4, 2, 0, 0);
        red_pilot(e, n + k, v3(-sep, 0, -alt));
    }
    e->max_ticks = 3000;
}

static void gen_sead(ViperEnv* e) {
    int n = e->n_agents;
    e->n_jets = (uint8_t)n;
    int ns = 2 + e->curriculum_level / 4; if (ns > VIPER_MAX_SAMS) ns = VIPER_MAX_SAMS;
    Vec3 c = v3(38000.0f, viper_rndf(e, -4000, 4000), 0);
    for (int s = 0; s < ns; s++) {
        SamState* sm = &e->sams[s];
        memset(sm, 0, sizeof(*sm));
        sm->pos = v3(c.x + viper_rndf(e, -5000, 5000), c.y + viper_rndf(e, -8000, 8000), -(e->world.ground_elev + 5.0f));
        sm->alive = 1; sm->missiles = 6; sm->state = (viper_rnd(e) & 1) ? SAM_SEARCH : SAM_RADAR_OFF; sm->timer = viper_rndf(e, 0, 8);
        sm->target = -1;
    }
    e->sams_total = (uint16_t)ns;
    for (int i = 0; i < n; i++) {
        spawn_air(e, i, -12000.0f, ((float)i - 0.5f * (float)(n - 1)) * 1500.0f, 6000.0f, 0.0f, 250.0f, 0, 2, 2, 3, 0);
        agent_intent(e, i, MODE_SEAD, v3(c.x, c.y, 0), 6000.0f, 250.0f, 1);
    }
    e->max_ticks = 3000;
}

static void gen_cas(ViperEnv* e) {
    int n = e->n_agents;
    e->n_jets = (uint8_t)n;
    Vec3 c = v3(22000.0f, viper_rndf(e, -3000, 3000), -(e->world.ground_elev));
    /* curriculum: start close to the target run-in so the first bombs (immediate kill signal) come quickly */
    float ingress = e->curriculum_level == 0 ? 8500.0f : e->curriculum_level == 1 ? 11000.0f : e->curriculum_level == 2 ? 16000.0f : 25000.0f;
    int g = 0;
    for (int k = 0; k < 4; k++, g++) {
        /* A compact convoy gives the scripted single-pass teacher a tractable
           run while retaining randomized placement within the attack lane. */
        float along = ((float)k - 1.5f) * 50.0f + viper_rndf(e, -12.0f, 12.0f);
        float cross = viper_rndf(e, -10.0f, 10.0f);
        e->ground[g].pos = v3(c.x + along, c.y + cross, c.z);
        e->ground[g].type = GU_HOSTILE_ARMOR; e->ground[g].alive = 1;
    }
    for (int k = 0; k < 2; k++, g++) {
        e->ground[g].pos = v3(c.x + viper_rndf(e, -250, 250), c.y + viper_rndf(e, -250, 250), c.z);
        e->ground[g].type = GU_HOSTILE_AAA; e->ground[g].alive = 1;
    }
    e->armor_total = 6;
    for (int k = 0; k < 3; k++, g++) {
        float ang = viper_rndf(e, 0, 6.2831853f);
        float rr = viper_rndf(e, 600.0f, 1000.0f);
        e->ground[g].pos = v3(c.x + rr * cosf(ang), c.y + rr * sinf(ang), c.z);
        e->ground[g].type = GU_FRIENDLY_TROOPS; e->ground[g].alive = 1;
    }
    for (int i = 0; i < n; i++) {
        spawn_air(e, i, c.x - ingress - 600.0f * (float)i, c.y + ((float)i - 0.5f * (float)(n - 1)) * 300.0f, 3000.0f, 0.0f, 220.0f, 0, 0, 2, 0, 4);
        agent_intent(e, i, MODE_CAS, v3(c.x, c.y, 0), 3000.0f, 220.0f, 1);
    }
    e->max_ticks = 3000;
}

void viper_scenario_generate(ViperEnv* e) {
    memset(e->jets, 0, sizeof(e->jets));
    memset(e->missiles, 0, sizeof(e->missiles));
    memset(e->sams, 0, sizeof(e->sams));
    memset(e->ground, 0, sizeof(e->ground));
    memset(e->traffic, 0, sizeof(e->traffic));
    memset(e->agent, 0, sizeof(e->agent));
    memset(e->ev, 0, sizeof(e->ev));
    e->n_traffic = 0; e->sams_total = 0; e->armor_total = 0;
    e->world.heightmap = e->heightmap;
    viper_airfield_init(&e->runway, (int)(viper_rnd(e) & 1));
    int s = e->scenario_mode;
    if (s == SCEN_MIXED) s = (int)(viper_rnd(e) % 5);
    else if (s == SCEN_A2A) s = SCEN_BVR + (int)(viper_rnd(e) & 1);          /* BVR or WVR */
    else if (s == SCEN_SEAD_CAS) s = SCEN_SEAD + (int)(viper_rnd(e) & 1);   /* SEAD or CAS */
    e->scenario_cur = (uint8_t)s;
    switch (s) {
    case SCEN_TRAFFIC_OPS: gen_traffic_ops(e); break;
    case SCEN_BVR: gen_air_combat(e, 0); break;
    case SCEN_WVR: gen_air_combat(e, 1); break;
    case SCEN_SEAD: gen_sead(e); break;
    case SCEN_CAS: gen_cas(e); break;
    default: gen_traffic_ops(e); break;
    }
    for (int i = 0; i < e->n_jets; i++) e->jets[i].alive = 1;
}

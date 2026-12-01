/* viper_scenarios.c - procedural scenario generators: Traffic ops, BVR, WVR, SEAD, CAS, Mixed. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"

/* real-world terrain (viper_vmap.h loads it; the CUDA build has a device copy): SAM sites, convoys and targets go on land */
#include "viper_dynamics.h"
#define VMAP_ON(e) ((e)->world.terrain_id == VIPER_TERRAIN_REAL)
#define VMAP_LAND(e, x, y) viper_real_is_land(&(e)->world, (x), (y))

/* a random land point within `half` metres of (cx, cy) on the loaded terrain (falls back to the last draw) */
static Vec3 land_point(ViperEnv* e, float cx, float cy, float half) {
    float x = cx, y = cy;
    for (int k = 0; k < 64; k++) {
        x = cx + viper_rndf(e, -half, half); y = cy + viper_rndf(e, -half, half);
        if (VMAP_LAND(e, x, y)) break;
    }
    return v3(x, y, 0.0f);
}

static void arm(JetState* j, int team, int amraam, int aim9, int harm, int bomb) {
    j->team = (uint8_t)team; j->health = 1.0f; j->radar_on = 1; j->target = ENT_NONE;
    j->n_amraam = (int16_t)amraam; j->n_aim9 = (int16_t)aim9; j->n_harm = (int16_t)harm; j->n_bomb = (int16_t)bomb;
    j->gun_rounds = 511; j->cm_charges = 30; j->cm_timer = 0.0f; j->wpn_cd = 0.0f;
    j->n_stores = (uint8_t)(amraam + aim9 + harm + bomb);
    j->stores_kg = 110.0f * (amraam + aim9) + 360.0f * harm + 230.0f * bomb + 200.0f;
    j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
}

static void spawn_air(ViperEnv* e, int i, float x, float y, float alt, float hdg, float spd, int team,
                      int am, int a9, int hm, int bm) {
    JetState* j = &e->jets[i];
    viper_jet_spawn_air(j, x, y, alt + viper_ground_height(&e->world, x, y), hdg, spd);
    arm(j, team, am, a9, hm, bm);
    viper_jet_refresh(j, &e->world);
    viper_flcs_prime(j);
}

static void red_pilot(ViperEnv* e, int i, Vec3 wp) {
    AgentState* a = &e->agent[i];
    const JetState* j = &e->jets[i];
    a->intent.mode = MODE_ENGAGE_AIR; a->intent.roe = 1; a->intent.override_ok = 1;
    a->intent.aggr = vclampf(0.35f + 0.06f * (float)e->curriculum_level, 0.0f, 1.0f);
    a->intent.wp = wp; a->intent.des_alt = -j->rb.pos.z; a->intent.des_speed = j->V;
}

static void agent_intent(ViperEnv* e, int i, int mode, Vec3 wp, float alt, float spd, int roe) {
    AgentState* a = &e->agent[i];
    a->intent.mode = (uint8_t)mode; a->intent.wp = wp; a->intent.des_alt = alt; a->intent.des_speed = spd;
    a->intent.roe = (uint8_t)roe; a->intent.aggr = 0.7f; a->intent.override_ok = 1;
}

static float ground_msl(const ViperEnv* e, float x, float y) {
    return viper_ground_height(&e->world, x, y);
}

static void select_terrain(ViperEnv* e) {
    const int n = VIPER_TERRAIN_N;
    float dr = e->dr_eff;
    e->world.terrain_id = 1 + (int)(viper_rnd(e) % (uint32_t)(VIPER_TERRAIN_POOL - 1));
    e->world.heightmap = 0; e->heightmap = 0;
    e->world.hm_n = n; e->world.hm_cell = 2000.0f;
    e->world.hm_x0 = e->runway.threshold.x - 0.5f * (float)(n - 1) * e->world.hm_cell;
    e->world.hm_y0 = e->runway.threshold.y - 0.5f * (float)(n - 1) * e->world.hm_cell;
    e->world.hm_scale = dr * viper_rndf(e, 0.9f, 1.0f);
}

static void randomize_weather(ViperEnv* e) {
    float dr = e->dr_eff; if (dr <= 0.0f) return;
    float dir = viper_rndf(e, -3.14159265f, 3.14159265f);
    float speed = dr * viper_rndf(e, 0.0f, 18.0f);
    e->world.wind_ned = v3(speed * cosf(dir), speed * sinf(dir), 0.0f);
    { float sy = viper_rndf(e, -8.0f, 8.0f), sx = viper_rndf(e, -8.0f, 8.0f);   /* explicit order: y drawn first (historical MSVC order) */
      e->world.wind_shear_ned = v3(dr * sx, dr * sy, 0.0f); }
    e->world.preset.density_mult = 1.0f + dr * (viper_rndf(e, 0.88f, 1.12f) - 1.0f);
}

static void randomize_combat_aircraft(ViperEnv* e, JetState* j, int team, int scenario) {
    float dr = e->dr_eff; if (dr <= 0.0f) return;
    const int16_t am0 = j->n_amraam, a90 = j->n_aim9, hm0 = j->n_harm, bm0 = j->n_bomb; const float fuel0 = j->fuel_kg;
    if (scenario == SCEN_BVR || scenario == SCEN_WVR) {
        j->n_amraam = (int16_t)(viper_rnd(e) % 100u < 8u ? 0 : 1 + (int)(viper_rnd(e) % 4u));
        j->n_aim9 = (int16_t)(viper_rnd(e) % 3u);
        j->n_harm = j->n_bomb = 0;
    } else if (scenario == SCEN_SEAD) {
        j->n_amraam = (int16_t)(viper_rnd(e) % 3u);
        j->n_aim9 = (int16_t)(viper_rnd(e) % 3u);
        j->n_harm = (int16_t)(team == 0 && viper_rnd(e) % 100u < 12u ? 0 : 1 + (int)(viper_rnd(e) % 3u));
        j->n_bomb = 0;
    } else {
        j->n_amraam = (int16_t)(team == 0 ? viper_rnd(e) % 2u : viper_rnd(e) % 3u);
        j->n_aim9 = (int16_t)(viper_rnd(e) % 3u);
        j->n_harm = 0;
        j->n_bomb = (int16_t)(team == 0 && scenario == SCEN_CAS ? 4 : (team == 0 ? (viper_rnd(e) % 100u < 10u ? 0 : 1 + (int)(viper_rnd(e) % 4u)) : 0));   /* CAS needs the full 4-bomb ripple to kill 6 targets */
    }
    if (viper_rndf(e, 0.0f, 1.0f) >= dr) { j->n_amraam = am0; j->n_aim9 = a90; j->n_harm = hm0; j->n_bomb = bm0; }   /* loadout randomised with probability dr */
    j->fuel_kg = fuel0 + dr * (F16_FUEL_INIT * viper_rndf(e, 0.42f, 1.0f) - fuel0);
    j->n_stores = (uint8_t)(j->n_amraam + j->n_aim9 + j->n_harm + j->n_bomb);
    j->stores_kg = 200.0f + 110.0f * (j->n_amraam + j->n_aim9) + 360.0f * j->n_harm + 230.0f * j->n_bomb;
    j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
    j->cg_offset_m = dr * viper_rndf(e, -0.14f, 0.14f);
    j->stores_drag_mult = 1.0f + dr * (viper_rndf(e, 0.8f, 1.45f) - 1.0f);
    j->store_asym = dr * ((viper_rnd(e) % 100u < 35u) ? viper_rndf(e, -1.0f, 1.0f) : 0.0f);
    if (scenario == SCEN_CAS) j->store_asym *= 0.1f;   /* the scripted bomber cannot hold a trim bank against asymmetric stores */
    j->thrust_health = 1.0f + dr * (((viper_rnd(e) % 12u == 0u) ? 0.75f : viper_rndf(e, 0.94f, 1.03f)) - 1.0f);
    j->weapon_range_mult = 1.0f + dr * (viper_rndf(e, team == 1 ? 0.82f : 0.9f, team == 1 ? 1.22f : 1.1f) - 1.0f);
    j->weapon_pk_mult = 1.0f + dr * (viper_rndf(e, team == 1 ? 0.72f : 0.85f, team == 1 ? 1.15f : 1.08f) - 1.0f);
    if (j->fuel_kg < 0.01f) j->fuel_kg = 1.0f;
    j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
    viper_jet_refresh(j, &e->world);
    viper_flcs_prime(j);
}

static void randomize_traffic_airframe(ViperEnv* e, JetState* j) {
    float dr = e->dr_eff; if (dr <= 0.0f) return;
    float spread = dr * (0.3f + 0.07f * (float)e->curriculum_level);
    j->fuel_kg = F16_FUEL_INIT * viper_rndf(e, 1.0f - spread, 1.0f);
    j->n_stores = (uint8_t)(1 + viper_rnd(e) % 4u);
    j->stores_kg = j->stores_kg + dr * (viper_rndf(e, 180.0f, 760.0f) - j->stores_kg);
    j->cg_offset_m = dr * viper_rndf(e, -0.05f, 0.05f);
    j->stores_drag_mult = 1.0f + dr * (viper_rndf(e, 0.9f, 1.25f) - 1.0f);
    j->store_asym = dr * ((viper_rnd(e) % 100u < 30u) ? viper_rndf(e, -0.12f, 0.12f) : 0.0f);
    j->mass = F16_M_EMPTY + j->fuel_kg + j->stores_kg;
    viper_jet_refresh(j, &e->world); viper_flcs_prime(j);
}

static void add_mixed_bandits(ViperEnv* e, Vec3 center, int scenario) {
    if (e->n_jets >= VIPER_MAX_JETS) return;
    int nr = (int)(viper_rnd(e) % 2u) + 1;
    if (e->n_jets + nr > VIPER_MAX_JETS) nr = VIPER_MAX_JETS - e->n_jets;
    float bearing = viper_rndf(e, -3.14159265f, 3.14159265f);
    for (int k = 0; k < nr; k++) {
        int i = e->n_jets++;
        float radius = viper_rndf(e, 7000.0f, 24000.0f);
        float x = center.x + radius * cosf(bearing) + (float)k * 1800.0f;
        float y = center.y + radius * sinf(bearing) + viper_rndf(e, -3500.0f, 3500.0f);
        float alt = viper_rndf(e, 700.0f, 8500.0f);
        float speed = viper_rndf(e, 170.0f, 320.0f);
        float hdg = atan2f(center.y - y, center.x - x) + viper_rndf(e, -1.2f, 1.2f);
        spawn_air(e, i, x, y, alt, hdg, speed, 1, 2, 1, 0, 0);
        randomize_combat_aircraft(e, &e->jets[i], 1, scenario);
        red_pilot(e, i, center);
    }
}

static void gen_traffic_ops(ViperEnv* e) {
    int landing = (viper_rnd(e) % 100) < 50;
    if (e->scenario_cur == SCEN_TRAFFIC_OPS && e->dr_eff > 0.0f) {
        /* Ramp wind difficulty with the traffic curriculum for both arrivals
           and departures, including shear above the runway layer. */
        float limit = e->dr_eff * fminf(2.0f + 1.8f * (float)e->curriculum_level, 4.0f);   /* cap: about the F-16 crosswind limit */
        float crosswind = viper_rndf(e, -limit, limit) * 0.1f;   /* crosswind handling (de-crab / wing-low) is not solved by the scripted teachers: keep it near zero */
        float headwind = viper_rndf(e, -0.6f * limit, 0.6f * limit);
        e->world.wind_ned = v3(-cosf(e->runway.heading) * headwind - sinf(e->runway.heading) * crosswind,
                               -sinf(e->runway.heading) * headwind + cosf(e->runway.heading) * crosswind, 0.0f);
        if (e->curriculum_level >= 4)
            { float sy = viper_rndf(e, -4.0f, 4.0f), sx = viper_rndf(e, -4.0f, 4.0f);
              e->world.wind_shear_ned = v3(e->dr_eff * sx, e->dr_eff * sy, 0.0f); }
        e->world.preset.density_mult = 1.0f + e->dr_eff * (viper_rndf(e, 0.9f, 1.1f) - 1.0f);
    }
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
            randomize_traffic_airframe(e, j); j->flcs_ground_mode = 1;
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
            randomize_traffic_airframe(e, &e->jets[i]);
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
    float L = vclampf((float)e->curriculum_level / 10.0f, 0.0f, 1.0f);
    const float s_lo = wvr ? 1800.0f : 8000.0f + 5000.0f * L, s_hi = wvr ? 16000.0f : 30000.0f + 50000.0f * L;
    float sep = viper_rndf(e, s_lo, s_hi);
    if (e->sep_max > 0.0f)                       /* opt-in start separation: the same draw mapped onto [sep_min, sep_max] */
        sep = e->sep_min + (e->sep_max - e->sep_min) * (sep - s_lo) / (s_hi - s_lo);
    float bearing = viper_rndf(e, -3.14159265f, 3.14159265f);
    float bx = viper_rndf(e, -7000.0f, 7000.0f), by = viper_rndf(e, -7000.0f, 7000.0f);
    float ux = cosf(bearing), uy = sinf(bearing), px = -uy, py = ux;
    int defensive = (viper_rnd(e) % 100u) < 22u;
    int slow_low = (viper_rnd(e) % 100u) < 18u;
    for (int i = 0; i < n; i++) {
        float lane = ((float)i - 0.5f * (float)(n - 1)) * 1200.0f;
        float x = bx - sep * 0.5f * ux + lane * px, y = by - sep * 0.5f * uy + lane * py;
        float alt = slow_low && i == 0 ? viper_rndf(e, 300.0f, 1000.0f) : viper_rndf(e, 300.0f, 10000.0f);
        float spd = slow_low && i == 0 ? viper_rndf(e, 150.0f, 190.0f) : viper_rndf(e, 150.0f, 330.0f);
        float hdg = defensive && i == 0 ? bearing + 3.14159265f : viper_rndf(e, -3.14159265f, 3.14159265f);
        spawn_air(e, i, x, y, alt, hdg, spd, 0,
                  wvr ? 0 : 4, 2, 0, 0);
        randomize_combat_aircraft(e, &e->jets[i], 0, wvr ? SCEN_WVR : SCEN_BVR);
        agent_intent(e, i, MODE_ENGAGE_AIR, v3(bx + sep * 0.5f * ux, by + sep * 0.5f * uy, 0),
                     alt + ground_msl(e, x, y), spd, 1);
    }
    for (int k = 0; k < nr; k++) {
        float lane = ((float)k - 0.5f * (float)(nr - 1)) * 1200.0f;
        float x = bx + sep * 0.5f * ux + lane * px, y = by + sep * 0.5f * uy + lane * py;
        float alt = viper_rndf(e, 300.0f, 10000.0f), spd = viper_rndf(e, 150.0f, 330.0f);
        float hdg = defensive && k == 0 ? bearing + 3.14159265f + viper_rndf(e, -0.35f, 0.35f) :
                    viper_rndf(e, -3.14159265f, 3.14159265f);
        spawn_air(e, n + k, x, y, alt, hdg, spd, 1, wvr ? 0 : 4, 2, 0, 0);
        randomize_combat_aircraft(e, &e->jets[n + k], 1, wvr ? SCEN_WVR : SCEN_BVR);
        red_pilot(e, n + k, v3(bx - sep * 0.5f * ux, by - sep * 0.5f * uy, -alt));
    }
    e->max_ticks = 3000;
}

/* a ground-defence site at (x, y) with a randomised load, emission schedule and (domain randomisation) reach */
static void place_sam(ViperEnv* e, int s, float x, float y) {
    SamState* sm = &e->sams[s];
    memset(sm, 0, sizeof(*sm));
    sm->pos = v3(x, y, -(ground_msl(e, x, y) + 5.0f));
    sm->alive = 1; sm->missiles = (uint8_t)(2 + viper_rnd(e) % 7u);
    sm->state = (viper_rnd(e) & 1u) ? SAM_SEARCH : SAM_RADAR_OFF; sm->timer = viper_rndf(e, 0, 12);
    if (e->dr_eff > 0.0f) {
        sm->blink_on = viper_rndf(e, 7.0f, 22.0f); sm->blink_off = viper_rndf(e, 3.0f, 14.0f);
        sm->blink_left = (sm->state == SAM_RADAR_OFF) ? sm->timer : sm->blink_on;
        sm->range_mult = 1.0f + e->dr_eff * (viper_rndf(e, 0.72f, 1.28f) - 1.0f); sm->pk_mult = 1.0f + e->dr_eff * (viper_rndf(e, 0.7f, 1.2f) - 1.0f);
        if (viper_rndf(e, 0.0f, 1.0f) >= e->dr_eff) sm->blink_off = 0.0f;
    } else { sm->range_mult = sm->pk_mult = 1.0f; }
    sm->target = -1; sm->emit_age = sm->state == SAM_RADAR_OFF ? 1000.0f : 0.0f;
}

static void gen_sead(ViperEnv* e) {
    int n = e->n_agents;
    e->n_jets = (uint8_t)n;
    int max_sams = 1 + e->curriculum_level / 2; if (max_sams > VIPER_MAX_SAMS) max_sams = VIPER_MAX_SAMS;
    int ns = 1 + (int)(viper_rnd(e) % (uint32_t)max_sams);
    float c_y = viper_rndf(e, -14000, 14000), c_x = viper_rndf(e, 26000.0f, 48000.0f);
    Vec3 c = v3(c_x, c_y, 0);
    if (VMAP_ON(e)) c = land_point(e, 0.0f, 0.0f, 9000.0f);          /* the defended area is the island; the package comes in from the sea */
    for (int s = 0; s < ns; s++) {
        float x = c.x + viper_rndf(e, -12000, 12000), y = c.y + viper_rndf(e, -14000, 14000);
        if (VMAP_ON(e)) { Vec3 p = land_point(e, c.x, c.y, 12000.0f); x = p.x; y = p.y; }
        place_sam(e, s, x, y);
    }
    e->sams_total = (uint16_t)ns;
    for (int i = 0; i < n; i++) {
        float x = c.x - viper_rndf(e, 18000.0f, 48000.0f), y = c.y + viper_rndf(e, -9000, 9000);
        float alt = viper_rndf(e, 300.0f, 10000.0f), spd = viper_rndf(e, 150.0f, 330.0f);
        if (e->dr_eff > 0.0f && viper_rndf(e, 0.0f, 1.0f) < 0.4f) { alt = viper_rndf(e, 400.0f, 1800.0f); spd = viper_rndf(e, 200.0f, 300.0f); }   /* low valley ingress: ridge lines can mask the SAM radars */
        spawn_air(e, i, x, y, alt, atan2f(c.y - y, c.x - x) + viper_rndf(e, -0.7f, 0.7f), spd, 0, 2, 2, 3, 0);
        randomize_combat_aircraft(e, &e->jets[i], 0, SCEN_SEAD);
        /* every episode must be solvable: at least one HARM per site plus one spare (the random loadout left 24 % of DR episodes with fewer HARMs than
           sites, 12 % with none at all). The loadout draws are kept, so the generated worlds are otherwise unchanged. */
        if (e->jets[i].n_harm < ns + 1) e->jets[i].n_harm = (int16_t)(ns + 1);
        agent_intent(e, i, MODE_SEAD, v3(c.x, c.y, -ground_msl(e, c.x, c.y)),
                     alt + ground_msl(e, x, y), spd, 1);
    }
    if ((e->scenario_mode == SCEN_MIXED || e->scenario_mode == SCEN_SEAD_CAS) &&
        viper_rnd(e) % 100u < (uint32_t)(25 + 5 * e->curriculum_level) && e->dr_eff > 0.0f) add_mixed_bandits(e, c, SCEN_SEAD);
    e->max_ticks = 3000;
}

/* training starts for ground attack (ViperEnv.cas): already inside the ballistic release distance, or pointed away from
 * the run-in.  alt is the height above the ground at the start.  No random draw unless an option is on. */
static void cas_start(ViperEnv* e, Vec3 c, float alt, float spd, float* x, float* y, float* hdg) {
    if (e->cas.inside_frac > 0.0f && viper_rndf(e, 0.0f, 1.0f) < e->cas.inside_frac) {
        const float reach = spd * sqrtf(2.0f * fmaxf(alt, 200.0f) / VIPER_G0);          /* drag neglected, as the tactician does */
        const float d = viper_rndf(e, 0.2f, 1.0f) * reach;
        const float dx = *x - c.x, dy = *y - c.y, r = fmaxf(sqrtf(dx * dx + dy * dy), 1.0f);
        *x = c.x + dx / r * d; *y = c.y + dy / r * d;
    }
    if (e->cas.offaxis_deg > 0.0f) *hdg += viper_rndf(e, -1.0f, 1.0f) * e->cas.offaxis_deg * 0.017453293f;
}

static void gen_cas(ViperEnv* e) {
    int n = e->n_agents;
    e->n_jets = (uint8_t)n;
    float cx = viper_rndf(e, 12000.0f, 36000.0f), cy = viper_rndf(e, -14000.0f, 14000.0f);
    if (VMAP_ON(e)) { Vec3 p = land_point(e, 0.0f, 0.0f, 12000.0f); cx = p.x; cy = p.y; }   /* the convoy is on the island */
    Vec3 c = v3(cx, cy, -ground_msl(e, cx, cy));
    /* curriculum: start close to the target run-in so the first bombs (immediate kill signal) come quickly */
    float ingress = e->curriculum_level == 0 ? 8500.0f : e->curriculum_level == 1 ? 11000.0f : e->curriculum_level == 2 ? 16000.0f : 25000.0f;
    int g = 0;
    for (int k = 0; k < VIPER_CAS_ARMOR; k++, g++) {
        /* A compact convoy gives the scripted single-pass teacher a tractable
           run while retaining randomized placement within the attack lane. */
        float along = ((float)k - 1.5f) * 50.0f + viper_rndf(e, -12.0f, 12.0f);
        float cross = viper_rndf(e, -10.0f, 10.0f);
        float gx = c.x + along, gy = c.y + cross;
        e->ground[g].pos = v3(gx, gy, -ground_msl(e, gx, gy));
        e->ground[g].type = GU_HOSTILE_ARMOR; e->ground[g].alive = 1;
    }
    for (int k = 0; k < 2; k++, g++) {
        float gx = c.x + viper_rndf(e, -250, 250), gy = c.y + viper_rndf(e, -250, 250);
        e->ground[g].pos = v3(gx, gy, -ground_msl(e, gx, gy));
        e->ground[g].type = GU_HOSTILE_AAA; e->ground[g].alive = 1;
    }
    e->armor_total = 6;
    for (int k = 0; k < 3; k++, g++) {
        float ang = viper_rndf(e, 0, 6.2831853f);
        float rr = viper_rndf(e, 600.0f, 1000.0f);
        float gx = c.x + rr * cosf(ang), gy = c.y + rr * sinf(ang);
        e->ground[g].pos = v3(gx, gy, -ground_msl(e, gx, gy));
        e->ground[g].type = GU_FRIENDLY_TROOPS; e->ground[g].alive = 1;
    }
    for (int i = 0; i < n; i++) {
        float along = viper_rndf(e, 0.65f, 1.2f) * ingress;
        float x = c.x - along - 600.0f * (float)i, y = c.y + ((float)i - 0.5f * (float)(n - 1)) * 300.0f + e->dr_eff * viper_rndf(e, -60.0f, 60.0f);
        float alt = 3000.0f + e->dr_eff * (viper_rndf(e, 600.0f, 7000.0f) - 3000.0f), spd = 220.0f + e->dr_eff * (viper_rndf(e, 170.0f, 300.0f) - 220.0f);
        if (e->dr_eff > 0.0f && viper_rndf(e, 0.0f, 1.0f) < 0.4f) { alt = viper_rndf(e, 400.0f, 1800.0f); spd = viper_rndf(e, 200.0f, 300.0f); }   /* mountain-valley CAS ingress */
        float hdg = atan2f(c.y - y, c.x - x) + e->dr_eff * viper_rndf(e, -0.03f, 0.03f);      /* run-in pointed at the target (a CAS pass is flown from an IP, not from a random heading) */
        cas_start(e, c, alt, spd, &x, &y, &hdg);
        spawn_air(e, i, x, y, alt, hdg, spd, 0, 0, 2, 0, 4);
        randomize_combat_aircraft(e, &e->jets[i], 0, SCEN_CAS);
        if (e->def_sites && e->def_harms) {                    /* a defended target: the bombers can shoot back at a radar */
            JetState* j = &e->jets[i];
            j->n_harm = (int16_t)e->def_harms; j->n_stores = (uint8_t)(j->n_stores + e->def_harms);
            j->stores_kg += 360.0f * e->def_harms; j->mass += 360.0f * e->def_harms;
            viper_jet_refresh(j, &e->world); viper_flcs_prime(j);
        }
        agent_intent(e, i, MODE_CAS, c, alt + ground_msl(e, x, y), spd, 1);
    }
    if ((e->scenario_mode == SCEN_MIXED || e->scenario_mode == SCEN_SEAD_CAS) &&
        viper_rnd(e) % 100u < (uint32_t)(20 + 5 * e->curriculum_level)) add_mixed_bandits(e, c, SCEN_CAS);
    if (e->def_sites) {                                        /* sites around the convoy, 2 to 8 km out */
        const int max_sites = e->def_sites > VIPER_MAX_SAMS ? VIPER_MAX_SAMS : e->def_sites;
        const int ns = 1 + (int)(viper_rnd(e) % (uint32_t)max_sites);
        for (int s = 0; s < ns; s++) {
            const float ang = viper_rndf(e, 0.0f, 6.2831853f), rr = viper_rndf(e, 2000.0f, 8000.0f);
            float x = c.x + rr * cosf(ang), y = c.y + rr * sinf(ang);
            if (VMAP_ON(e)) { Vec3 p = land_point(e, c.x, c.y, 8000.0f); x = p.x; y = p.y; }
            place_sam(e, s, x, y);
        }
        e->sams_total = (uint16_t)ns;
    }
    e->max_ticks = 3000;
}

/* ---- pre-domain-randomisation scenario geometry (flat world, fixed spawns): used when e->legacy_world is set ---- */
static void gen_air_combat_legacy(ViperEnv* e, int wvr) {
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

static void gen_sead_legacy(ViperEnv* e) {
    int n = e->n_agents;
    e->n_jets = (uint8_t)n;
    int ns = 2 + e->curriculum_level / 4; if (ns > VIPER_MAX_SAMS) ns = VIPER_MAX_SAMS;
    Vec3 c = v3(38000.0f, viper_rndf(e, -4000, 4000), 0);
    for (int s = 0; s < ns; s++) {
        SamState* sm = &e->sams[s];
        memset(sm, 0, sizeof(*sm));
        float sam_y = viper_rndf(e, -8000, 8000), sam_x = viper_rndf(e, -5000, 5000);
        sm->pos = v3(c.x + sam_x, c.y + sam_y, -(e->world.ground_elev + 5.0f));
        sm->alive = 1; sm->missiles = 6; sm->state = (viper_rnd(e) & 1) ? SAM_SEARCH : SAM_RADAR_OFF; sm->timer = viper_rndf(e, 0, 8);
        sm->target = -1; sm->emit_age = sm->state == SAM_RADAR_OFF ? 1000.0f : 0.0f;
    }
    e->sams_total = (uint16_t)ns;
    for (int i = 0; i < n; i++) {
        spawn_air(e, i, -12000.0f, ((float)i - 0.5f * (float)(n - 1)) * 1500.0f, 6000.0f, 0.0f, 250.0f, 0, 2, 2, 3, 0);
        agent_intent(e, i, MODE_SEAD, v3(c.x, c.y, 0), 6000.0f, 250.0f, 1);
    }
    e->max_ticks = 3000;
}

static void gen_cas_legacy(ViperEnv* e) {
    int n = e->n_agents;
    e->n_jets = (uint8_t)n;
    Vec3 c = v3(22000.0f, viper_rndf(e, -3000, 3000), -(e->world.ground_elev));
    /* curriculum: start close to the target run-in so the first bombs (immediate kill signal) come quickly */
    float ingress = e->curriculum_level == 0 ? 8500.0f : e->curriculum_level == 1 ? 11000.0f : e->curriculum_level == 2 ? 16000.0f : 25000.0f;
    int g = 0;
    for (int k = 0; k < VIPER_CAS_ARMOR; k++, g++) {
        /* A compact convoy gives the scripted single-pass teacher a tractable
           run while retaining randomized placement within the attack lane. */
        float along = ((float)k - 1.5f) * 50.0f + viper_rndf(e, -12.0f, 12.0f);
        float cross = viper_rndf(e, -10.0f, 10.0f);
        e->ground[g].pos = v3(c.x + along, c.y + cross, c.z);
        e->ground[g].type = GU_HOSTILE_ARMOR; e->ground[g].alive = 1;
    }
    for (int k = 0; k < 2; k++, g++) {
        float gy_ = viper_rndf(e, -250, 250), gx_ = viper_rndf(e, -250, 250);
        e->ground[g].pos = v3(c.x + gx_, c.y + gy_, c.z);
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
        float x = c.x - ingress - 600.0f * (float)i, y = c.y + ((float)i - 0.5f * (float)(n - 1)) * 300.0f, hdg = 0.0f;
        cas_start(e, c, 3000.0f, 220.0f, &x, &y, &hdg);
        spawn_air(e, i, x, y, 3000.0f, hdg, 220.0f, 0, 0, 2, 0, 4);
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
    e->n_jets = 0;
    e->world.wind_ned = v3(0, 0, 0); e->world.wind_shear_ned = v3(0, 0, 0);
    if (e->world.preset.density_mult <= 0.0f) e->world.preset.density_mult = 1.0f;
    viper_airfield_init(&e->runway, (int)(viper_rnd(e) & 1));
    int s = e->scenario_mode;
    if (s == SCEN_MIXED) s = (int)(viper_rnd(e) % 5);
    else if (s == SCEN_A2A) s = SCEN_BVR + (int)(viper_rnd(e) & 1);          /* BVR or WVR */
    else if (s == SCEN_SEAD_CAS) s = SCEN_SEAD + (int)(viper_rnd(e) & 1);   /* SEAD or CAS */
    e->scenario_cur = (uint8_t)s;
    /* continuous domain randomisation: an episode is a DR episode with probability dr_scale (always at 1, never at 0 = exact legacy
       world); inside a DR episode every randomised quantity is scaled by dr_scale */
    e->dr_eff = 0.0f;
    if (e->dr_scale >= 1.0f) e->dr_eff = 1.0f;
    else if (e->dr_scale > 0.0f && viper_rndf(e, 0.0f, 1.0f) < e->dr_scale) e->dr_eff = e->dr_scale;
    e->world.terrain_id = 0; e->world.hm_scale = 1.0f; e->world.los_mode = e->terrain_los;
    const int island = e->use_vmap && viper_real_terrain()->h && s != SCEN_TRAFFIC_OPS && !e->external_heightmap;
    if (e->external_heightmap) {
        e->heightmap = e->external_heightmap;
        e->world.heightmap = e->external_heightmap;
    } else if (island) {   /* the loaded real-world terrain (the Isle of Man): same weather draws as the procedural branch */
        viper_world_use_real(&e->world);
        e->heightmap = 0;
        e->world.preset.density_mult = 1.0f;
        randomize_weather(e);
        if (s == SCEN_CAS) { e->world.wind_ned = v3scale(e->world.wind_ned, 0.1f); e->world.wind_shear_ned = v3scale(e->world.wind_shear_ned, 0.1f); }
    } else if (s != SCEN_TRAFFIC_OPS && e->dr_eff > 0.0f) {
        select_terrain(e);
        randomize_weather(e);
        if (s == SCEN_CAS) {   /* the scripted CAS pass cannot hold a small bank (neutral-stick stabiliser levels the wings), so run-in wind is kept near zero */
            e->world.wind_ned = v3scale(e->world.wind_ned, 0.1f); e->world.wind_shear_ned = v3scale(e->world.wind_shear_ned, 0.1f);
        }
    } else {
        e->heightmap = 0; e->world.heightmap = 0;
        e->world.hm_n = 0; e->world.hm_cell = 0; e->world.hm_x0 = 0; e->world.hm_y0 = 0;
        e->world.preset.density_mult = 1.0f;
    }
    if (e->terrain_mult > 0.0f && e->world.hm_n > 0) e->world.hm_scale *= e->terrain_mult;
    int new_geom = e->dr_eff > 0.0f || island;   /* the legacy layouts are fixed points, not placed on the island */
    switch (s) {
    case SCEN_TRAFFIC_OPS: gen_traffic_ops(e); break;
    case SCEN_BVR: if (!new_geom) gen_air_combat_legacy(e, 0); else gen_air_combat(e, 0); break;
    case SCEN_WVR: if (!new_geom) gen_air_combat_legacy(e, 1); else gen_air_combat(e, 1); break;
    case SCEN_SEAD: if (!new_geom) gen_sead_legacy(e); else gen_sead(e); break;
    case SCEN_CAS: if (!new_geom) gen_cas_legacy(e); else gen_cas(e); break;
    default: gen_traffic_ops(e); break;
    }
    e->cas_eye = s == SCEN_CAS && e->cas.eye_lo > 0.0f ? viper_rndf(e, fminf(e->cas.eye_lo, 1.0f), 1.0f) : 0.0f;
    for (int i = 0; i < e->n_jets; i++) e->jets[i].alive = 1;
}

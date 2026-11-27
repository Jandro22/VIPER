/* viper_campaign.h - "Pocket BMS": a 2D dynamic-campaign war engine in pure C99 (no heap, deterministic).
 *
 * The theatre is a graph of objectives (airbases, SAM sites, factories, power plants, depots, bridges, cities, radar,
 * front-line nodes) joined by road / rail links.  It runs on its own, with or without a player:
 *   * logistics (hourly): power plants feed factories, factories make supply, supply flows over intact, friendly links to
 *     depots, airbases and front-line battalions; a destroyed bridge cuts the link; cut-off units wither; damaged objectives
 *     repair slowly from supply.  Reinforcement aircraft are bought from airbase supply;
 *   * GTM (every 5 min): battalions attack the best enemy node next to their territory (weighted by the side's PAK sliders),
 *     dig in when weak or unsupplied, and fight by attrition that scales with strength and supply; empty nodes are captured;
 *   * ATM (every 10 min): scores targets and frags packages onto an air tasking order - SEAD, escort and strike / CAS flights
 *     sharing a time on target, plus CAP over threatened ground;
 *   * flights (every minute): fly to station, are shot at by SAMs (suppressed by SEAD), fight enemy fighters, deliver
 *     weapons, return to base and turn around.  Losses are permanent; every aircraft is always somewhere.
 * Attrition is purely physical: there is no score-based modifier (the Falcon 4 "mission score buff" is deliberately absent).
 * Units: km, minutes.  x east, y north; Blue holds the south, Red the north. */
#ifndef VIPER_CAMPAIGN_H
#define VIPER_CAMPAIGN_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VC_MAX_OBJ     48
#define VC_MAX_LINK    96
#define VC_MAX_BN      32
#define VC_MAX_SQN     12
#define VC_MAX_FLIGHT  64
#define VC_MAX_PKG     24
#define VC_LOG         96
#define VC_PAKS        3          /* west, centre, east */
#define VC_TURNS       16

enum { VO_AIRBASE = 0, VO_SAM, VO_FACTORY, VO_POWER, VO_DEPOT, VO_BRIDGE, VO_CITY, VO_RADAR, VO_FRONT, VO_N };
enum { VC_BLUE = 0, VC_RED = 1 };
enum { VM_CAP = 0, VM_SWEEP, VM_ESCORT, VM_SEAD, VM_STRIKE, VM_CAS, VM_MISSIONS };
enum { VF_ENROUTE = 0, VF_HOLD, VF_STATION, VF_RTB };

typedef struct {
    char name[20];
    uint8_t type, owner, pak, capital;
    float x, y;
    float status;              /* 0..100 % */
    float supply;              /* stock, points */
    float value;               /* strategic value (ATM / GTM scoring) */
    float suppressed_until;    /* SAM: minutes; HARM-suppressed until then */
    float capture;             /* minutes an unopposed enemy has held the node */
    float garrison;            /* local defence (militia, guards, AAA) the attacker must grind down before capturing */
    int16_t hops;              /* logistics: hops from the side's nearest factory (-1 = cut off), refreshed hourly */
} VcObjective;

typedef struct { uint8_t a, b, rail; float km; } VcLink;

typedef struct {
    char name[16];
    uint8_t side, alive, node, dest, next, dug_in;
    float progress;            /* km travelled toward `next` */
    float strength;            /* 0..100 */
    float supply;              /* 0..100 */
} VcBattalion;

typedef struct {
    char name[16];
    uint8_t side, base, multirole;
    int16_t aircraft;          /* owned airframes: ready + turning + airborne */
    int16_t ready;
    int16_t turn_n[VC_TURNS]; float turn_at[VC_TURNS];   /* airframes back after turnaround */
    float buy_clock;           /* minutes of supplied operation toward the next replacement airframe */
} VcSquadron;

typedef struct {
    uint8_t active, side, sqn, mission, state, pkg, player;
    int16_t aircraft, start_aircraft, target_obj, target_bn;
    float x, y, tx, ty, tot, station_until, fuel;
    int16_t aam, harm, bombs;
    int16_t kills, losses;
} VcFlight;

typedef struct { uint8_t active, side; int16_t target_obj, target_bn; float tot; int8_t flight[4]; } VcPackage;

typedef struct { float t; uint8_t side; char text[92]; } VcEvent;

typedef struct {
    uint32_t rng;
    float time;                                   /* minutes since the start */
    int n_obj, n_link, n_bn, n_sqn;
    VcObjective obj[VC_MAX_OBJ];
    VcLink link[VC_MAX_LINK];
    VcBattalion bn[VC_MAX_BN];
    VcSquadron sqn[VC_MAX_SQN];
    VcFlight flight[VC_MAX_FLIGHT];
    VcPackage pkg[VC_MAX_PKG];
    float pak_weight[2][VC_PAKS];                 /* priority sliders, 0..1 */
    float production[2];                          /* supply points last hour */
    int sorties[2], aircraft_lost[2], lost_to_sam[2], kills_air[2];
    int winner;                                   /* -1 while the war goes on */
    int n_log, log_head;
    VcEvent log[VC_LOG];
} ViperCampaign;

void  viper_campaign_init(ViperCampaign* c, uint32_t seed);
void  viper_campaign_step(ViperCampaign* c, float minutes);          /* advance; internally one-minute ticks */
void  viper_campaign_set_pak(ViperCampaign* c, int side, int pak, float weight);
/* frag a package by hand (the player's 2D map).  Returns the package index or -1 (no aircraft / bad target). */
int   viper_campaign_frag(ViperCampaign* c, int side, int target_obj, int target_bn);
int   viper_campaign_passable(const ViperCampaign* c, int side, int node);   /* may `side` move / ship supply through it */
int   viper_campaign_neighbor(const ViperCampaign* c, int a, int b);         /* link index or -1 */
int   viper_campaign_mode_of(int mission);                                   /* VM_* -> 3D intent mode (MODE_*) */
int   viper_campaign_scenario_of(int mission);                               /* VM_* -> 3D scenario (SCEN_*) */
/* flights within `radius_km` of (x, y): the 3D bubble deaggregates these.  Returns the count written to out. */
int   viper_campaign_flights_near(const ViperCampaign* c, float x, float y, float radius_km, int* out, int max_out);
/* aircraft accounting: owned = ready + turning + airborne for every squadron (returns the number of squadrons that disagree) */
int   viper_campaign_audit(const ViperCampaign* c);
const char* viper_campaign_mission_name(int mission);
const char* viper_campaign_type_name(int type);

#ifdef __cplusplus
}
#endif
#endif

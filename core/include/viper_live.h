/* viper_live.h - live-game ABI: variable-dt stepping, presets, flat getters/setters (C, usable from C++/GDScript). */
#ifndef VIPER_LIVE_H
#define VIPER_LIVE_H

#include "viper_types.h"
#include "viper_env.h"
#include "viper_nn.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VIPER_HUD_TRACKS 16
#define VIPER_HUD_RWR    12
enum { VIPER_ENT_MISSILE = 0, VIPER_ENT_SAM, VIPER_ENT_GROUND, VIPER_ENT_TRAFFIC };

typedef struct {
    float pos[3], vel[3], quat[4] /* w,x,y,z body->NED */, omega[3];
    float gear, elevator, aileron, rudder, speedbrake, afterburner, throttle;
    float mass, fuel, nz, alpha, mach, agl, health;
    uint8_t alive, wow, team, crashed, radar_on, cm_charges; int8_t target;
    int16_t gun, amraam, aim9, harm, bomb;
} ViperJetView;

typedef struct { float pos[3], vel[3]; uint8_t type, team, state; } ViperEntityView;

typedef struct { int16_t code; int8_t kind; float pos[3], vel[3], range, az, el; } ViperHudTrack;
typedef struct { int16_t code; uint8_t state, is_sam, is_missile; float bearing, range; } ViperHudRwr;
typedef struct {
    int n_tracks, n_rwr;
    ViperHudTrack tracks[VIPER_HUD_TRACKS];
    ViperHudRwr rwr[VIPER_HUD_RWR];
    float ccip[3]; uint8_t ccip_valid;        /* NED bomb impact point */
    float ils_loc, ils_gs, runway_range;      /* needles in [-1,1] */
    uint8_t atc, intent_mode, intent_roe;
} ViperHud;

void viper_preset_realistic(ViperPhysicsPreset* p);   /* REALISTIC_F16 */
void viper_preset_arcade(ViperPhysicsPreset* p);      /* ARCADE_ACE */

void viper_live_init(ViperEnv* e, uint32_t seed, int n_agents, int scenario, int curriculum, int arcade);
void viper_step_live(ViperEnv* e, float dt);          /* accumulator stepping; any frame dt */
void viper_set_ai_hook(ViperEnv* e, ViperAiHook hook, void* user);     /* e.g. ONNX pilot for blue jets */
/* showcase duel only: AIM-9X flare decoys depend on the target's afterburner, the size of the flare salvo (flares released in
 * the last ~2 s, kept by the viewer in viper_sc_flares / viper_sc_flare_age) and a hard beaming turn: about 15 % for one flare
 * in full afterburner, about 80 % for a three-flare salvo out of afterburner while pulling.  Off (0) by default. */
extern int viper_showcase_flares;
extern int viper_sc_flares[VIPER_MAX_JETS];
extern float viper_sc_flare_age[VIPER_MAX_JETS];
/* showcase duel only: one air-to-air launch envelope for both sides (AIM-9X 6.0 / 4.8 / 4.2 km rear / beam / head on, 15 %
 * further against an afterburning target, 30 deg cone; AMRAAM 26 km, 35 deg).  Off (0) by default. */
extern int viper_showcase_envelope;
float viper_showcase_cone(int weapon);                                              /* radians off the nose */
float viper_showcase_range(int weapon, Vec3 shooter, const JetState* target);      /* metres */
void viper_set_red_hook(ViperEnv* e, ViperAiHook hook, void* user);    /* pilot for the red jets (both stepping modes) */

/* The exported brain (viper_nn.h) as the opponent in a game, at the env's decision rate (default 5 Hz):
 *     ViperNN* nn = viper_nn_load("brain.bin");
 *     static ViperBrainPilot pilot; viper_brain_pilot_init(&pilot, nn);
 *     viper_set_red_hook(env, viper_brain_hook, &pilot);        // after every viper_env_init / viper_live_init
 * then step the env as before.  One pilot struct per env; it keeps each jet's memory. */
typedef struct {
    const ViperNN* nn;
    uint32_t script_modes;      /* bit per intent mode (1u << MODE_x) flown by the scripted tactician instead of the brain */
    uint32_t tick[VIPER_MAX_JETS]; uint8_t seen[VIPER_MAX_JETS]; float h[VIPER_MAX_JETS][VNN_MAX_H];
} ViperBrainPilot;
/* missions where the delivered brain measures below the scripted tactician (see viper_brain_pilot_init) */
#define VIPER_PILOT_SCRIPT_DEFAULT (1u << MODE_CAS)
void viper_brain_pilot_init(ViperBrainPilot* p, const ViperNN* nn);
void viper_brain_hook(ViperEnv* e, int jet, int32_t* act, void* user);
void viper_brain_hook_traced(ViperEnv* e, int jet, int32_t* act, ViperBrainPilot* p, ViperNetTrace* trace);
void viper_set_player(ViperEnv* e, int jet, const ViperCmd* cmd, int weapon, int cm);
void viper_set_intent(ViperEnv* e, int jet, int mode, int roe, float aggr, float wx, float wy, float wz, float alt, float speed);

int   viper_get_jet(const ViperEnv* e, int i, ViperJetView* v);
int   viper_get_entity(const ViperEnv* e, int kind, int i, ViperEntityView* v);
int   viper_get_hud(const ViperEnv* e, int jet, ViperHud* h);
float viper_heightmap_sample(const ViperEnv* e, float x, float y);

#ifdef __cplusplus
}
#endif
#endif

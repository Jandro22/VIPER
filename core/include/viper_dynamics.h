/* viper_dynamics.h - internal interfaces between aero / gear / FLCS / physics modules. */
#ifndef VIPER_DYNAMICS_H
#define VIPER_DYNAMICS_H

#include "viper_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    Vec3 F, M;                       /* body-frame aero force (N) and moment (N m) */
    float alpha, beta, V, mach, qbar, cl, rho;
} ViperAeroOut;

typedef struct {
    Vec3 F, M;                       /* body frame */
    int n_main, nose;                /* wheels in contact */
    float max_lateral;               /* N */
} ViperGearOut;

/* atmosphere (1976 US Standard, to 20 km) */
void  viper_atmosphere(float h_m, float* rho, float* T, float* a, float* p);

/* aero */
void  viper_aero_eval(const JetState* j, Vec3 vb, Vec3 omega, float h_msl, float h_wing_agl,
                      const ViperWorld* w, ViperAeroOut* out);
float viper_aero_cl_table(float alpha_rad);              /* CL at alpha (subsonic table) */
float viper_aero_cl_at(float alpha_rad, float qbar, float rho); /* CL including LEF schedule */
float viper_aero_cm0(float alpha_rad);                   /* pitching moment coeff at de = 0 */
float viper_aero_cm_at(float alpha_rad, float de_rad);    /* zero-rate pitching moment at alpha/de */
float viper_aero_cm_at_state(float alpha_rad, float de_rad, float qbar, float rho);
float viper_engine_thrust(const JetState* j, float rho, float mach, const ViperWorld* w);
float viper_engine_fuel_flow(const JetState* j, float thrust_dry, float thrust_wet);

/* gear / ground */
float viper_ground_height(const ViperWorld* w, float x, float y);
const float* viper_terrain_slot(int id);          /* shared pool slot (device array when called from device code) */
void  viper_terrain_pool_init_slot(int id);       /* host only */
void  viper_terrain_pool_init(void);              /* host only: fills slots 0..63 */
int   viper_los_clear(const ViperWorld* w, Vec3 a, Vec3 b);                /* radar / radio (4/3 Earth in los_mode 1) */
int   viper_los_clear_k(const ViperWorld* w, Vec3 a, Vec3 b, float k);     /* k = effective Earth-radius factor */
#define VIPER_K_RADAR (4.0f / 3.0f)
#define VIPER_K_OPTIC (7.0f / 6.0f)
extern ViperRealTerrain viper_real_terrain_host;
const ViperRealTerrain* viper_real_terrain(void);  /* the device copy when called from device code; h is NULL until loaded */
void  viper_world_use_real(ViperWorld* w);         /* put the real terrain into a world (no-op without one) */
int   viper_real_is_land(const ViperWorld* w, float x, float y);   /* 1 on land (> 2 m) of the real terrain */
void  viper_gear_eval(const JetState* j, const ViperRB* rb, const ViperWorld* w, ViperGearOut* out);
int   viper_hull_contact(const ViperRB* rb, const ViperWorld* w);   /* 1 if fuselage/wing/tail strike */
void  viper_gear_update(JetState* j, float dt);                      /* gear actuator + NWS angle */

/* FLCS */
void  viper_flcs_prime(JetState* j);                                 /* set integrator to trim */
void  viper_flcs_update(JetState* j, const ViperCmd* c, const ViperWorld* w, float dt);

/* 6-DOF */
void  viper_jet_spawn_air(JetState* j, float x, float y, float alt_msl, float heading, float speed);
void  viper_jet_spawn_ground(JetState* j, float x, float y, float heading, const ViperWorld* w);
void  viper_world_default(ViperWorld* w);
Vec3  viper_wind_at(const ViperWorld* w, Vec3 pos);
void  viper_jet_step(JetState* j, const ViperCmd* c, const ViperWorld* w, float dt);  /* one 100 Hz tick */
void  viper_jet_refresh(JetState* j, const ViperWorld* w);           /* recompute derived values */
void  viper_cmd_neutral(ViperCmd* c);

#ifdef __cplusplus
}
#endif
#endif

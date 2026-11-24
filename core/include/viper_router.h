/* viper_router.h - pure-C99 mixture-of-specialists pilot: five small nets (traffic, bvr, wvr, sead, cas) routed per decision by
   mission phase / commander intent / range. The hidden state of a slot is zeroed whenever its specialist changes. */
#ifndef VIPER_ROUTER_H
#define VIPER_ROUTER_H
#include "viper_env.h"
#include "viper_nn.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { VR_TRAFFIC = 0, VR_BVR, VR_WVR, VR_SEAD, VR_CAS, VR_N };
typedef struct ViperRouter ViperRouter;
/* dir contains traffic.bin bvr.bin wvr.bin sead.bin cas.bin; optional gate.vgt adds learned soft-logit mixing.
   n_slots = independent pilots (envs x agents). */
ViperRouter* viper_router_load(const char* dir, int n_slots);
void viper_router_free(ViperRouter* r);
const char* viper_router_name(int specialist);
/* which specialist should fly this jet right now (stateless part; slot hysteresis applied in viper_router_step) */
int viper_router_select(const ViperEnv* e, int agent, int prev);
void viper_router_reset(ViperRouter* r, int slot);
/* One decision for jet `agent` of env `e` using slot state `slot`; reads obs[289], writes act[7]; returns the specialist used. */
int viper_router_step(ViperRouter* r, int slot, const ViperEnv* e, int agent, const float* obs, int32_t* act);
#ifdef __cplusplus
}
#endif
#endif

/* viper_lookahead.h - test-time tactical lookahead through the real simulator. */
#ifndef VIPER_LOOKAHEAD_H
#define VIPER_LOOKAHEAD_H
#include "viper_env.h"
#include "viper_nn.h"
#ifdef __cplusplus
extern "C" {
#endif
#define VIPER_LA_N 6
/* Fly VIPER_LA_N candidate manoeuvres (index 0 = scripted-autopilot continuation) for `horizon` 10 Hz decisions on a cloned env,
   holding each manoeuvre for `hold` decisions, then score them. scores[VIPER_LA_N] optional; best_first_action[7] optional
   (first action of the winner). Returns the winning candidate index, or -1 if `agent` is not alive. The live env is not touched. */
int viper_lookahead(const ViperEnv* live, int agent, int horizon, int hold, float* scores, int32_t* best_first_action);
/* same, but candidate 0 and the post-hold flying are done by the real policy (C99 net `nn`, hidden state h_in[hidden]) instead of the autopilot */
int viper_lookahead_nn(const ViperEnv* live, int agent, int horizon, int hold, const ViperNN* nn, const float* h_in, float* scores, int32_t* best_first_action);
const char* viper_lookahead_name(int k);
/* action of candidate k at hold-step s (0-based); returns -1 when the scripted autopilot should fly (k==0 or s>=hold) */
int viper_lookahead_cand_action(int k, int s, int hold, int32_t* a);
#ifdef __cplusplus
}
#endif
#endif

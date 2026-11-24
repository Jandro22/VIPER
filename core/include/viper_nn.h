/* viper_nn.h - dependency-free C99 forward pass of the exported ViperNet actor (gated DeepSets + fuse MLP + GRUCell + heads). */
#ifndef VIPER_NN_H
#define VIPER_NN_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define VNN_OBS 289
#define VNN_ACT_BRANCHES 7
#define VNN_N_LOGITS 45
#define VNN_MAX_H 128
#ifdef _WIN32
#define VNN_API __declspec(dllexport)
#else
#define VNN_API
#endif
typedef struct ViperNN ViperNN;
/* Load weights written by train/export_c99.py. Returns NULL on failure. */
VNN_API ViperNN* viper_nn_load(const char* path);
VNN_API void viper_nn_free(ViperNN* nn);
VNN_API int viper_nn_hidden(const ViperNN* nn);
/* One decision: obs[289], h[hidden] (in/out, zero it at episode start). Optionally writes the 45 logits and the argmax of the
   7 factorised branches (act_out[7]). */
VNN_API void viper_nn_step(const ViperNN* nn, const float* obs, float* h, float* logits_out, int32_t* act_out);
#ifdef __cplusplus
}
#endif
#endif

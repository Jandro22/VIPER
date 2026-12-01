/* viper_nn.h - dependency-free C99 forward pass of the exported tactical brain (design doc section 7):
 * type-specific entity projections -> shared MLP + type embedding -> [self-attention] -> ownship cross-attention -> GRU
 * [layer-normalised] -> [mission conditioning] -> [residual pre-norm MLP blocks] -> pointer target head and autoregressive masked heads.  One policy, one .bin; the file
 * carries the interface schema hash and loading fails loudly on a mismatch.
 * Files: VNN3 (float32, no residual blocks; every brain trained before amendment 6), VNN4 (adds the number of residual
 * blocks and the stored precision, float32 or float16; half weights are widened to float32 at load) and VNN5 (VNN4 plus a
 * declaration of every input and output shape, including the observation extension the brain reads; checked at load).
 * A VNN5 file that carries the ground-defence schema hash (viper_sam.h) is an operator brain: same network, its own
 * observation, mask and action heads; no mission conditioning. */
#ifndef VIPER_NN_H
#define VIPER_NN_H
#include <stddef.h>
#include <stdint.h>
#include "viper_iface.h"
#ifdef __cplusplus
extern "C" {
#endif
#define VNN_VERSION 3
#define VNN_VERSION4 4
#define VNN_VERSION5 5
#define VNN5_WORDS (18 + VIPER_ACT_BRANCHES)   /* header words after the magic: see parse_brain / train/export_c99.py */
#define VNN_MAX_BLOCKS 4
#define VNN_TYPES 8
#define VNN_PREFIX (VIPER_N_LOGITS - VIPER_N_TGT - VIPER_N_COMMIT)      /* one-hot of earlier choices: 63 */
#define VNN_HEAD_BINS (VIPER_N_LOGITS - VIPER_N_TGT)                    /* 66 */
#define VNN_MAX_D 128
#define VNN_MAX_H 512
#define VNN_MAX_O 256
#ifdef _WIN32
#define VNN_API __declspec(dllexport)
#else
#define VNN_API
#endif
typedef struct ViperNN ViperNN;
/* blocks: residual MLP blocks after the GRU.  ext: extension inputs read with the ownship block (0 or V2_EXT_DIM).
 * film: the mission one-hot of the extension scales and shifts the GRU output (needs ext).  ln_gru: each gate
 * pre-activation of the GRU is layer-normalised.  Both are declared by flag bits that only VNN5 files may set.  sam: a
 * ground-defence operator (the sizes and heads of viper_iface.h's VIPER_SAM_*). */
typedef struct { uint32_t d_in, d, o, h, self_attn, blocks, ext, film, ln_gru, sam, helo; } ViperNNShape;
#define VNN_FLAG_FILM  8u
#define VNN_FLAG_LNGRU 16u
/* the output of each stage of one decision, for layer-by-layer comparison with the training network */
typedef struct {
    float tokens[VIPER_N_SLOTS][VNN_MAX_D];   /* entity tokens after the type embedding (and self-attention); empty slots 0 */
    float own[VNN_MAX_O];                     /* ownship encoding */
    float context[VNN_MAX_D];                 /* cross-attention result */
    float hidden[VNN_MAX_H];                  /* new GRU state */
    float block[VNN_MAX_BLOCKS][VNN_MAX_H];   /* after each residual block */
    float conditioned[VNN_MAX_H];             /* after mission conditioning (zero without it) */
} ViperNNLayers;
typedef struct {
    int encoder_count, hidden_count;
    float obs[VIPER_OBS_DIM];
    float encoder[VNN_MAX_O], hidden[VNN_MAX_H], hidden_delta[VNN_MAX_H];
    float probability[VIPER_N_LOGITS];
    int32_t action[VIPER_ACT_BRANCHES];
} ViperNetTrace;
/* Absolute path strengths for visualization. Entity attention is not a fixed
 * input projection, so these tables expose the static ownship path separately. */
typedef struct {
    int encoder_count, hidden_count;
    uint16_t own_to_encoder[VNN_MAX_O][V2_OWN_DIM];
    uint16_t encoder_to_hidden[VNN_MAX_H][VNN_MAX_O];
    uint16_t hidden_to_head[VNN_HEAD_BINS][VNN_MAX_H];
} ViperNetWeights;
#define VNN_TRACE_WEIGHT_SCALE 4096.0f
VNN_API void viper_nn_trace_weights(const ViperNN* nn, ViperNetWeights* weights);

/* Load weights written by train/export_c99.py.  Returns NULL on failure (message on stderr: bad magic / schema / size). */
VNN_API ViperNN* viper_nn_load(const char* path);
/* the same file image held in memory (a game that carries its weights inside the executable) */
VNN_API ViperNN* viper_nn_load_memory(const void* data, size_t size);
VNN_API ViperNN* viper_nn_random(ViperNNShape shape, uint32_t seed);    /* random weights (compute benchmark) */
VNN_API void viper_nn_free(ViperNN* nn);
VNN_API int viper_nn_hidden(const ViperNN* nn);
/* a ground-defence operator: obs[VIPER_SAM_OBS_DIM], mask[VIPER_SAM_MASK_DIM], VIPER_SAM_BRANCHES actions and
 * VIPER_SAM_N_LOGITS logits (viper_sam_think runs one for every site); the traced calls and trace weights are the pilot's */
VNN_API int viper_nn_is_sam(const ViperNN* nn);
/* a helicopter brain (viper_iface.h's VIPER_HELO_*): the operators' network with a two-layer convolutional encoder of the
 * egocentric patch joining the ownship inputs (viper_helo_think) */
VNN_API int viper_nn_is_helo(const ViperNN* nn);
VNN_API long viper_nn_params(const ViperNN* nn);
VNN_API long viper_nn_macs(const ViperNN* nn);
/* One decision: obs[VIPER_OBS_DIM] (a brain without the extension reads only the first V2_OBS_DIM), mask[VIPER_MASK_DIM],
 * h[hidden] (in/out, zero it at episode start).  Writes the greedy action (VIPER_ACT_BRANCHES) and optionally all
 * VIPER_N_LOGITS raw logits (target head first, then the AR heads). */
VNN_API void viper_nn_step(const ViperNN* nn, const float* obs, const unsigned char* mask, float* h, float* logits_out, int32_t* act_out);
VNN_API void viper_nn_step_traced(const ViperNN* nn, const float* obs, const unsigned char* mask,
                                  float* h, float* logits_out, int32_t* act_out, ViperNetTrace* trace);
VNN_API void viper_nn_step_layers(const ViperNN* nn, const float* obs, const unsigned char* mask,
                                  float* h, float* logits_out, int32_t* act_out, ViperNNLayers* layers);
#ifdef __cplusplus
}
#endif
#endif

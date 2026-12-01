/* viper_nn.c - C99 inference of the tactical brain.  Weight layout = train/export_c99.py (row-major [out, in]). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "viper_types.h"
#include "viper_nn.h"

uint32_t viper_schema_hash(void);

/* What a brain reads and writes.  Both interfaces share the network: a pointer target head over the entity slots (plus
 * "none") followed by autoregressive heads that see the earlier choices; they differ only in sizes and in which part of the
 * mask restricts each head. */
typedef struct {
    int own, ent, slots, base_obs, mask_dim, branches, n_logits, e_valid, e_type;
    const int* bins;
    const int* mask_at;             /* per head: offset into the mask, -1 = every choice legal */
    const int* mask_per_target;     /* per head: mask stride per chosen target, 0 = the same for every target */
    int patch;                      /* features of the patch encoder appended to the ownship inputs (0: no patch) */
} Iface;

static const int BINS[VIPER_ACT_BRANCHES] = { VIPER_N_TGT, VIPER_N_WPN, VIPER_N_REF, VIPER_N_DAZ, VIPER_N_DEL, VIPER_N_GFRAC, VIPER_N_SPEED,
                                              VIPER_N_FLOOR, VIPER_N_CM, VIPER_N_RADAR, VIPER_N_COMMIT };
static const int MASK_AT[VIPER_ACT_BRANCHES] = { VM_TGT, VM_WPN, VM_REF, -1, -1, -1, VM_SPEED, -1, VM_CM, -1, -1 };
static const int MASK_PT[VIPER_ACT_BRANCHES] = { 0, VIPER_N_WPN, VIPER_N_REF, 0, 0, 0, 0, 0, 0, 0, 0 };
static const Iface PILOT = { V2_OWN_DIM, V2_ENT_DIM, VIPER_N_SLOTS, V2_OBS_DIM, VIPER_MASK_DIM, VIPER_ACT_BRANCHES, VIPER_N_LOGITS,
                             E_VALID, E_TYPE, BINS, MASK_AT, MASK_PT, 0 };

/* the ground-defence operator (viper_sam.h): a slot's valid flag is value 0, its type one-hot starts at value 1 */
static const int SAM_BINS[VIPER_SAM_BRANCHES] = { VIPER_SAM_N_TGT, VIPER_SAM_N_RADAR, VIPER_SAM_N_LAUNCH, VIPER_SAM_N_SHUT };
static const int SAM_MASK_AT[VIPER_SAM_BRANCHES] = { VIPER_SAM_VM_TGT, VIPER_SAM_VM_RADAR, VIPER_SAM_VM_LAUNCH, VIPER_SAM_VM_SHUT };
static const int SAM_MASK_PT[VIPER_SAM_BRANCHES] = { 0, 0, VIPER_SAM_N_LAUNCH, 0 };
static const Iface SITE = { VIPER_SAM_OWN_DIM, VIPER_SAM_ENT_DIM, VIPER_SAM_SLOTS, VIPER_SAM_OBS_DIM, VIPER_SAM_MASK_DIM, VIPER_SAM_BRANCHES,
                            VIPER_SAM_N_LOGITS, 0, 1, SAM_BINS, SAM_MASK_AT, SAM_MASK_PT, 0 };

/* the helicopter (viper_helo_env.h): as the operators, plus the egocentric patch after the entity slots */
static const int HELO_BINS[VIPER_HELO_BRANCHES] = { VIPER_HELO_N_TGT, VIPER_HELO_N_FWD, VIPER_HELO_N_LAT, VIPER_HELO_N_ALT,
                                                    VIPER_HELO_N_TURN, VIPER_HELO_N_FIRE };
static const int HELO_MASK_AT[VIPER_HELO_BRANCHES] = { VIPER_HELO_VM_TGT, -1, -1, -1, -1, VIPER_HELO_VM_FIRE };
static const int HELO_MASK_PT[VIPER_HELO_BRANCHES] = { 0, 0, 0, 0, 0, VIPER_HELO_N_FIRE };
static const Iface ROTOR = { VIPER_HELO_OWN_DIM, VIPER_HELO_ENT_DIM, VIPER_HELO_SLOTS, VIPER_HELO_OBS_DIM, VIPER_HELO_MASK_DIM,
                             VIPER_HELO_BRANCHES, VIPER_HELO_N_LOGITS, 0, 1, HELO_BINS, HELO_MASK_AT, HELO_MASK_PT, VIPER_HELO_PATCH_FEAT };
/* the working arrays below are sized for the pilot's interface; the others have the same slots and fewer logits and inputs */
typedef char viper_sam_slots_match[VIPER_SAM_SLOTS == VIPER_N_SLOTS && VIPER_SAM_N_TGT == VIPER_N_TGT && VIPER_SAM_N_LOGITS <= VIPER_N_LOGITS ? 1 : -1];
typedef char viper_helo_slots_match[VIPER_HELO_SLOTS == VIPER_N_SLOTS && VIPER_HELO_N_TGT == VIPER_N_TGT && VIPER_HELO_N_LOGITS <= VIPER_N_LOGITS &&
                                    VIPER_HELO_OWN_DIM + VIPER_HELO_PATCH_FEAT <= V2_OWN_DIM ? 1 : -1];

static const Iface* iface_of(ViperNNShape s) { return s.helo ? &ROTOR : (s.sam ? &SITE : &PILOT); }
static int head_bins(const Iface* f) { return f->n_logits - f->bins[0]; }                  /* logits of the heads after the target */
static int head_prefix(const Iface* f) { return head_bins(f) - f->bins[f->branches - 1]; } /* one-hot of earlier choices */

struct ViperNN {
    ViperNNShape s;
    uint32_t flags;                 /* bit 1: radar head enabled, bit 2: commit head enabled */
    float* mem; long n;
    float *tw, *tb, *l1w, *l1b, *l2w, *l2b, *temb, *sqw, *skw, *svw, *sow, *sob, *o1w, *o1b, *o2w, *o2b, *qw, *qb, *kw, *vw, *ow, *ob,
          *gih, *ghh, *gbih, *gbhh, *pw, *nullw, *nulle, *hw, *hb;
    float *c1w, *c1b, *c2w, *c2b, *pfw, *pfb;        /* patch encoder: two convolutions and a linear layer */
    /* residual pre-norm MLP blocks on the GRU output (VNN4): z += W2 silu(W1 LayerNorm(z)), inner width 2H */
    float *lng[VNN_MAX_BLOCKS], *lnb[VNN_MAX_BLOCKS], *b1w[VNN_MAX_BLOCKS], *b1b[VNN_MAX_BLOCKS], *b2w[VNN_MAX_BLOCKS], *b2b[VNN_MAX_BLOCKS];
    float *fw, *fb, *gg, *gb;       /* mission conditioning [2H x MODE_N], [2H]; GRU normalisation gains and shifts [6H] */
};

static long layout(ViperNN* nn, float* base) {
    const Iface* F = iface_of(nn->s);
    const long di = nn->s.d_in, d = nn->s.d, o = nn->s.o, H = nn->s.h, E = F->ent, O = F->own;
    long at = 0;
#define TAKE(ptr, count) do { nn->ptr = base ? base + at : 0; at += (count); } while (0)
    TAKE(tw, VNN_TYPES * di * E); TAKE(tb, VNN_TYPES * di);
    TAKE(l1w, d * di); TAKE(l1b, d); TAKE(l2w, d * d); TAKE(l2b, d); TAKE(temb, VNN_TYPES * d);
    if (nn->s.self_attn) { TAKE(sqw, d * d); TAKE(skw, d * d); TAKE(svw, d * d); TAKE(sow, d * d); TAKE(sob, d); }
    if (F->patch) {
        TAKE(c1w, (long)VIPER_HELO_CONV1 * VIPER_HELO_CHANNELS * 9); TAKE(c1b, VIPER_HELO_CONV1);
        TAKE(c2w, (long)VIPER_HELO_CONV2 * VIPER_HELO_CONV1 * 9); TAKE(c2b, VIPER_HELO_CONV2);
        TAKE(pfw, (long)F->patch * VIPER_HELO_CONV2 * 9); TAKE(pfb, F->patch);
    }
    TAKE(o1w, o * (O + (long)nn->s.ext + F->patch)); TAKE(o1b, o); TAKE(o2w, o * o); TAKE(o2b, o);
    TAKE(qw, d * (o + H)); TAKE(qb, d); TAKE(kw, d * d); TAKE(vw, d * d); TAKE(ow, d * d); TAKE(ob, d);
    TAKE(gih, 3 * H * (o + d)); TAKE(ghh, 3 * H * H); TAKE(gbih, 3 * H); TAKE(gbhh, 3 * H);
    TAKE(pw, d * H); TAKE(nullw, H); TAKE(nulle, d);
    TAKE(hw, (long)head_bins(F) * (H + d + head_prefix(F))); TAKE(hb, head_bins(F));
    for (uint32_t k = 0; k < nn->s.blocks; k++) {             /* after the heads: a VNN3 layout is a prefix of this one */
        TAKE(lng[k], H); TAKE(lnb[k], H); TAKE(b1w[k], 2 * H * H); TAKE(b1b[k], 2 * H); TAKE(b2w[k], H * 2 * H); TAKE(b2b[k], H);
    }
    if (nn->s.film) { TAKE(fw, 2 * H * MODE_N); TAKE(fb, 2 * H); }
    if (nn->s.ln_gru) { TAKE(gg, 6 * H); TAKE(gb, 6 * H); }
#undef TAKE
    return at;
}

static int shape_ok(ViperNNShape s) {
    return s.d_in > 0 && s.d_in <= VNN_MAX_D && s.d >= 4 && s.d <= VNN_MAX_D && s.d % 4 == 0 && s.o > 0 && s.o <= VNN_MAX_O && s.h > 0 && s.h <= VNN_MAX_H
           && s.blocks <= VNN_MAX_BLOCKS && (s.ext == 0 || (s.ext == V2_EXT_DIM && !s.sam && !s.helo)) && (!s.film || s.ext)
           && !(s.sam && s.helo);
}

static ViperNN* alloc_nn(ViperNNShape s) {
    if (!shape_ok(s)) return 0;
    ViperNN* nn = (ViperNN*)calloc(1, sizeof(ViperNN));
    if (!nn) return 0;
    nn->s = s;
    nn->n = layout(nn, 0);
    nn->mem = (float*)malloc(sizeof(float) * (size_t)nn->n);
    if (!nn->mem) { free(nn); return 0; }
    layout(nn, nn->mem);
    return nn;
}

/* IEEE half -> float, exact for every half value (no F16C instructions needed) */
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 1023u, bits;
    if (exp == 0) {
        if (!man) bits = sign;
        else { exp = 113; while (!(man & 1024u)) { man <<= 1; exp--; } bits = sign | (exp << 23) | ((man & 1023u) << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp + 112u) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

/* the VNN5 declaration, words 11 onwards: extension version, extension size, observation size, entity slots, entity types,
 * mask size, action heads, bins per head.  Every one must match the library's interface of the file's schema (an extension of
 * size 0 carries version 0). */
static int shapes_ok(const uint32_t* h, const Iface* F, const char* what) {
    uint32_t ver = h[11], ext = h[12];
    int ok = (ext == 0 ? ver == 0 : (F == &PILOT && ver == VIPER_EXT_VERSION && ext == V2_EXT_DIM)) && h[13] == (uint32_t)F->base_obs + ext &&
             h[14] == (uint32_t)F->slots && h[15] == VNN_TYPES && h[16] == (uint32_t)F->mask_dim && h[17] == (uint32_t)F->branches;
    for (int b = 0; ok && b < F->branches; b++) ok = h[18 + b] == (uint32_t)F->bins[b];
    if (!ok) fprintf(stderr, "viper_nn: SHAPE MISMATCH in %s (file: extension v%u size %u, observation %u, slots %u, types %u, mask %u, heads %u; "
                     "library: extension v%d size %d, base observation %d, slots %d, types %d, mask %d, heads %d)\n", what, ver, ext, h[13], h[14], h[15],
                     h[16], h[17], F == &PILOT ? VIPER_EXT_VERSION : 0, F == &PILOT ? V2_EXT_DIM : 0, F->base_obs, F->slots, VNN_TYPES,
                     F->mask_dim, F->branches);
    return ok;
}

/* one parser for files and memory images: VNN3 = magic + 9 header words + float32 weights; VNN4 = magic + 11 header words
 * (the 9, the number of residual blocks, the stored precision: 0 float32, 1 float16) + weights; VNN5 = magic + the 11 + the
 * shape declaration (shapes_ok) + weights */
static ViperNN* parse_brain(const unsigned char* p, size_t size, const char* what) {
    uint32_t hdr[VNN5_WORDS] = { 0 };
    int version = size >= 4 && !memcmp(p, "VNN3", 4) ? VNN_VERSION : (size >= 4 && !memcmp(p, "VNN4", 4) ? VNN_VERSION4 :
                  (size >= 4 && !memcmp(p, "VNN5", 4) ? VNN_VERSION5 : 0));
    int words = version == VNN_VERSION5 ? 18 : (version == VNN_VERSION4 ? 11 : 9), v4 = version >= VNN_VERSION4;
    if (!version || size < 4 + 4u * (size_t)words) { fprintf(stderr, "viper_nn: %s is not a VNN3/VNN4/VNN5 brain\n", what); return 0; }
    memcpy(hdr, p + 4, 4u * (size_t)words);
    if (hdr[0] != (uint32_t)version) { fprintf(stderr, "viper_nn: %s has an unknown version %u\n", what, hdr[0]); return 0; }
    /* the schema hash chooses the interface; ground-defence and helicopter brains are VNN5 only */
    const Iface* F = version != VNN_VERSION5 ? &PILOT : (hdr[1] == viper_sam_schema_hash() ? &SITE :
                     (hdr[1] == viper_helo_schema_hash() ? &ROTOR : &PILOT));
    if ((F == &PILOT && hdr[1] != viper_schema_hash()) || hdr[7] != (uint32_t)F->own || hdr[8] != (uint32_t)F->ent) {
        fprintf(stderr, "viper_nn: SCHEMA MISMATCH in %s (file %08x own %u ent %u, library %08x own %d ent %d)\n", what, hdr[1], hdr[7], hdr[8], viper_schema_hash(), V2_OWN_DIM, V2_ENT_DIM);
        return 0;
    }
    if (version == VNN_VERSION5) {                       /* one word of bins per head follows */
        if (size < 4 + 4u * (size_t)(words + F->branches)) { fprintf(stderr, "viper_nn: %s is truncated\n", what); return 0; }
        memcpy(hdr + words, p + 4 + 4 * words, 4u * (size_t)F->branches);
        words += F->branches;
        if (!shapes_ok(hdr, F, what)) return 0;
    }
    ViperNNShape s; s.d_in = hdr[2]; s.d = hdr[3]; s.o = hdr[4]; s.h = hdr[5]; s.self_attn = hdr[6] & 1u; s.blocks = v4 ? hdr[9] : 0;
    s.ext = version == VNN_VERSION5 ? hdr[12] : 0;
    s.film = (hdr[6] & VNN_FLAG_FILM) != 0; s.ln_gru = (hdr[6] & VNN_FLAG_LNGRU) != 0; s.sam = F == &SITE; s.helo = F == &ROTOR;
    if ((hdr[6] & ~31u) || ((s.film || s.ln_gru) && version != VNN_VERSION5) || (F != &PILOT && (hdr[6] & 14u))) {
        fprintf(stderr, "viper_nn: %s sets flags %u this version does not define\n", what, hdr[6]); return 0;
    }
    uint32_t half = v4 ? hdr[10] : 0;
    if (half > 1) { fprintf(stderr, "viper_nn: %s has an unknown weight precision %u\n", what, half); return 0; }
    ViperNN* nn = alloc_nn(s);
    if (!nn) { fprintf(stderr, "viper_nn: %s has an unsupported shape\n", what); return 0; }
    nn->flags = hdr[6];
    size_t at = 4 + 4u * (size_t)words, need = (half ? 2u : 4u) * (size_t)nn->n;
    if (size - at != need) { fprintf(stderr, "viper_nn: %s has the wrong size\n", what); viper_nn_free(nn); return 0; }
    if (half) for (long i = 0; i < nn->n; i++) { uint16_t v; memcpy(&v, p + at + 2 * (size_t)i, 2); nn->mem[i] = half_to_float(v); }
    else memcpy(nn->mem, p + at, need);
    return nn;
}

ViperNN* viper_nn_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "viper_nn: cannot open %s\n", path); return 0; }
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char* buf = size > 0 ? (unsigned char*)malloc((size_t)size) : 0;
    if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) { fprintf(stderr, "viper_nn: cannot read %s\n", path); free(buf); fclose(f); return 0; }
    fclose(f);
    ViperNN* nn = parse_brain(buf, (size_t)size, path);
    free(buf);
    return nn;
}

ViperNN* viper_nn_load_memory(const void* data, size_t size) {
    if (!data) return 0;
    return parse_brain((const unsigned char*)data, size, "the embedded brain");
}

ViperNN* viper_nn_random(ViperNNShape s, uint32_t seed) {
    ViperNN* nn = alloc_nn(s);
    if (!nn) return 0;
    uint32_t x = seed ? seed : 1u;
    for (long i = 0; i < nn->n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; nn->mem[i] = ((float)(x >> 8) * (1.0f / 16777216.0f) - 0.5f) * 0.2f; }
    return nn;
}

void viper_nn_free(ViperNN* nn) { if (nn) { free(nn->mem); free(nn); } }
int viper_nn_hidden(const ViperNN* nn) { return (int)nn->s.h; }
int viper_nn_is_sam(const ViperNN* nn) { return nn->s.sam != 0; }
int viper_nn_is_helo(const ViperNN* nn) { return nn->s.helo != 0; }
long viper_nn_params(const ViperNN* nn) { return nn->n; }
long viper_nn_macs(const ViperNN* nn) {
    const Iface* F = iface_of(nn->s);
    const long di = nn->s.d_in, d = nn->s.d, o = nn->s.o, H = nn->s.h, N = F->slots;
    long m = N * (di * F->ent + d * di + d * d);
    if (nn->s.self_attn) m += N * 4 * d * d + 2 * N * N * d;
    m += o * (F->own + (long)nn->s.ext + F->patch) + o * o + d * (o + H) + 2 * N * d * d + d * d + N * d;
    if (F->patch)
        m += 36L * 9 * VIPER_HELO_CHANNELS * VIPER_HELO_CONV1 + 9L * 9 * VIPER_HELO_CONV1 * VIPER_HELO_CONV2 + (long)F->patch * 9 * VIPER_HELO_CONV2;
    m += 3 * H * (o + d + H) + d * H + N * d + H + head_bins(F) * (H + d) + (long)head_bins(F) * head_prefix(F) / 2;
    m += (long)nn->s.blocks * 4 * H * H;
    if (nn->s.film) m += 2 * H * MODE_N + H;
    if (nn->s.ln_gru) m += 6 * 4 * H;
    return m;
}

static inline float dotf(const float* a, const float* b, int n) {
    int i = 0; float s = 0.0f;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    s = _mm_cvtss_f32(lo);
#endif
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static void matvec(const float* W, const float* b, const float* x, float* y, int out, int in) {
    for (int r = 0; r < out; r++) y[r] = dotf(W + (size_t)r * in, x, in) + (b ? b[r] : 0.0f);
}
static void silu(float* x, int n) { for (int i = 0; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i])); }
static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
/* layer normalisation of one H-wide part with its gain and shift (eps as torch's LayerNorm) */
static void layer_norm(float* x, const float* g, const float* b, int n) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    const float inv = 1.0f / sqrtf(var / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) x[i] = (x[i] - mean) * inv * g[i] + b[i];
}
static void softmax_masked(float* s, const int* valid, int n) {
    float mx = -1e30f;
    for (int i = 0; i < n; i++) if (valid[i] && s[i] > mx) mx = s[i];
    float z = 0.0f;
    for (int i = 0; i < n; i++) { s[i] = valid[i] ? expf(s[i] - mx) : 0.0f; z += s[i]; }
    if (z > 0.0f) for (int i = 0; i < n; i++) s[i] /= z;
}

/* a 3 x 3 convolution of stride 2 and padding 1 with SiLU, channels first (as torch's Conv2d): [ci, n, n] -> [co, m, m] */
static void conv3x3s2(const float* W, const float* b, const float* x, float* y, int ci, int n, int co) {
    const int m = (n - 1) / 2 + 1;
    for (int c = 0; c < co; c++)
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) {
                float v = b[c];
                for (int k = 0; k < ci; k++) {
                    const float* w = W + (size_t)(c * ci + k) * 9;
                    for (int p = 0; p < 3; p++) {
                        const int r = 2 * i - 1 + p;
                        if (r < 0 || r >= n) continue;
                        for (int q = 0; q < 3; q++) {
                            const int s = 2 * j - 1 + q;
                            if (s >= 0 && s < n) v += w[p * 3 + q] * x[(k * n + r) * n + s];
                        }
                    }
                }
                y[(c * m + i) * m + j] = v;
            }
    silu(y, co * m * m);
}

static void step_core(const ViperNN* nn, const float* obs, const unsigned char* mask,
                      float* h, float* logits_out, int32_t* act_out, ViperNetTrace* trace, ViperNNLayers* layers) {
    const int di = (int)nn->s.d_in, d = (int)nn->s.d, o = (int)nn->s.o, H = (int)nn->s.h, ext = (int)nn->s.ext;
    const Iface* F = iface_of(nn->s);
    if (F != &PILOT) trace = NULL;                   /* the trace record is the pilot's */
    /* the ownship inputs: the ownship block, followed by the extension block when the brain reads it */
    const float* own = obs;
    float own_ext[V2_OWN_DIM + V2_EXT_DIM];
    if (ext) {
        memcpy(own_ext, obs, sizeof(float) * V2_OWN_DIM);
        memcpy(own_ext + V2_OWN_DIM, obs + V2_OBS_DIM, sizeof(float) * (size_t)ext);
        own = own_ext;
    }
    if (F->patch) {                                  /* the patch after the entity slots joins the ownship inputs */
        float c1[VIPER_HELO_CONV1 * 36], c2[VIPER_HELO_CONV2 * 9];
        conv3x3s2(nn->c1w, nn->c1b, obs + F->own + F->slots * F->ent, c1, VIPER_HELO_CHANNELS, VIPER_HELO_PATCH, VIPER_HELO_CONV1);
        conv3x3s2(nn->c2w, nn->c2b, c1, c2, VIPER_HELO_CONV1, 6, VIPER_HELO_CONV2);
        memcpy(own_ext, obs, sizeof(float) * (size_t)F->own);
        matvec(nn->pfw, nn->pfb, c2, own_ext + F->own, F->patch, VIPER_HELO_CONV2 * 9); silu(own_ext + F->own, F->patch);
        own = own_ext;
    }
    float E[VIPER_N_SLOTS][VNN_MAX_D];
    int valid[VIPER_N_SLOTS], any = 0;
    float a[VNN_MAX_D], b[VNN_MAX_D];
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const float* x = obs + F->own + s * F->ent;
        valid[s] = x[F->e_valid] > 0.5f; any |= valid[s];
        if (!valid[s]) { memset(E[s], 0, sizeof(float) * (size_t)d); continue; }
        int type = 0;
        for (int t = 1; t < VNN_TYPES; t++) if (x[F->e_type + t] > x[F->e_type + type]) type = t;
        matvec(nn->tw + (size_t)type * di * F->ent, nn->tb + type * di, x, a, di, F->ent); silu(a, di);
        matvec(nn->l1w, nn->l1b, a, b, d, di); silu(b, d);
        matvec(nn->l2w, nn->l2b, b, E[s], d, d);
        for (int k = 0; k < d; k++) E[s][k] += nn->temb[type * d + k];
    }
    if (nn->s.self_attn && any) {
        float Q[VIPER_N_SLOTS][VNN_MAX_D], K[VIPER_N_SLOTS][VNN_MAX_D], V[VIPER_N_SLOTS][VNN_MAX_D], out[VIPER_N_SLOTS][VNN_MAX_D];
        for (int s = 0; s < VIPER_N_SLOTS; s++) if (valid[s]) { matvec(nn->sqw, 0, E[s], Q[s], d, d); matvec(nn->skw, 0, E[s], K[s], d, d); matvec(nn->svw, 0, E[s], V[s], d, d); }
        const int hd = d / 2;
        for (int s = 0; s < VIPER_N_SLOTS; s++) {
            if (!valid[s]) continue;
            float cat[VNN_MAX_D];
            for (int hh = 0; hh < 2; hh++) {
                float w[VIPER_N_SLOTS];
                for (int t = 0; t < VIPER_N_SLOTS; t++) w[t] = valid[t] ? dotf(Q[s] + hh * hd, K[t] + hh * hd, hd) / sqrtf((float)hd) : 0.0f;
                softmax_masked(w, valid, VIPER_N_SLOTS);
                for (int k = 0; k < hd; k++) { float v = 0.0f; for (int t = 0; t < VIPER_N_SLOTS; t++) if (valid[t]) v += w[t] * V[t][hh * hd + k]; cat[hh * hd + k] = v; }
            }
            matvec(nn->sow, nn->sob, cat, out[s], d, d);
        }
        for (int s = 0; s < VIPER_N_SLOTS; s++) if (valid[s]) for (int k = 0; k < d; k++) E[s][k] += out[s][k];
    }
    float o1[VNN_MAX_O], ov[VNN_MAX_O + VNN_MAX_H], x[VNN_MAX_O + VNN_MAX_D];
    matvec(nn->o1w, nn->o1b, own, o1, o, F->own + ext + F->patch); silu(o1, o);
    matvec(nn->o2w, nn->o2b, o1, ov, o, o); silu(ov, o);
    memcpy(ov + o, h, sizeof(float) * (size_t)H);
    float q[VNN_MAX_D], ctx[VNN_MAX_D], c[VNN_MAX_D];
    matvec(nn->qw, nn->qb, ov, q, d, o + H);
    memset(c, 0, sizeof(float) * (size_t)d);
    if (any) {
        float K[VIPER_N_SLOTS][VNN_MAX_D], V[VIPER_N_SLOTS][VNN_MAX_D];
        for (int s = 0; s < VIPER_N_SLOTS; s++) if (valid[s]) { matvec(nn->kw, 0, E[s], K[s], d, d); matvec(nn->vw, 0, E[s], V[s], d, d); }
        const int hd = d / 4;
        for (int hh = 0; hh < 4; hh++) {
            float w[VIPER_N_SLOTS];
            for (int t = 0; t < VIPER_N_SLOTS; t++) w[t] = valid[t] ? dotf(q + hh * hd, K[t] + hh * hd, hd) / sqrtf((float)hd) : 0.0f;
            softmax_masked(w, valid, VIPER_N_SLOTS);
            for (int k = 0; k < hd; k++) { float v = 0.0f; for (int t = 0; t < VIPER_N_SLOTS; t++) if (valid[t]) v += w[t] * V[t][hh * hd + k]; ctx[hh * hd + k] = v; }
        }
        matvec(nn->ow, nn->ob, ctx, c, d, d);
    }
    /* GRU cell (torch convention: gates r, z, n) */
    memcpy(x, ov, sizeof(float) * (size_t)o); memcpy(x + o, c, sizeof(float) * (size_t)d);
    float gi[3 * VNN_MAX_H], gh[3 * VNN_MAX_H], hn[VNN_MAX_H];
    matvec(nn->gih, nn->gbih, x, gi, 3 * H, o + d);
    matvec(nn->ghh, nn->gbhh, h, gh, 3 * H, H);
    if (nn->s.ln_gru)                                /* parts in order: input r, z, n, then memory r, z, n */
        for (int p = 0; p < 3; p++) {
            layer_norm(gi + p * H, nn->gg + p * H, nn->gb + p * H, H);
            layer_norm(gh + p * H, nn->gg + (3 + p) * H, nn->gb + (3 + p) * H, H);
        }
    for (int k = 0; k < H; k++) {
        float r = sigm(gi[k] + gh[k]), z = sigm(gi[H + k] + gh[H + k]);
        float n = tanhf(gi[2 * H + k] + r * gh[2 * H + k]);
        hn[k] = (1.0f - z) * n + z * h[k];
    }
    if (layers) {
        memset(layers, 0, sizeof(*layers));
        for (int s = 0; s < VIPER_N_SLOTS; s++) memcpy(layers->tokens[s], E[s], sizeof(float) * (size_t)d);
        memcpy(layers->own, ov, sizeof(float) * (size_t)o);
        memcpy(layers->context, c, sizeof(float) * (size_t)d);
        memcpy(layers->hidden, hn, sizeof(float) * (size_t)H);
    }
    if (trace) {
        trace->encoder_count = o;
        trace->hidden_count = H;
        memcpy(trace->obs, obs, sizeof trace->obs);
        memcpy(trace->encoder, ov, (size_t)o * sizeof(float));
        memcpy(trace->hidden, hn, (size_t)H * sizeof(float));
        for (int k = 0; k < H; ++k) trace->hidden_delta[k] = fabsf(hn[k] - h[k]);
    }
    memcpy(h, hn, sizeof(float) * (size_t)H);

    /* residual blocks: the heads read z; the recurrent state stays hn */
    float zbuf[VNN_MAX_H];
    const float* zv = hn;
    if (nn->s.film) {                                /* z = h (1 + g(mission)) + b(mission) */
        float gbv[2 * VNN_MAX_H];
        matvec(nn->fw, nn->fb, obs + V2_OBS_DIM + X_MISSION, gbv, 2 * H, MODE_N);
        for (int i = 0; i < H; i++) zbuf[i] = hn[i] * (1.0f + gbv[i]) + gbv[H + i];
        if (layers) memcpy(layers->conditioned, zbuf, sizeof(float) * (size_t)H);
        zv = zbuf;
    }
    if (nn->s.blocks) {
        float y[VNN_MAX_H], t[2 * VNN_MAX_H], r[VNN_MAX_H];
        if (!nn->s.film) memcpy(zbuf, hn, sizeof(float) * (size_t)H);
        for (uint32_t k = 0; k < nn->s.blocks; k++) {
            float mean = 0.0f, var = 0.0f;
            for (int i = 0; i < H; i++) mean += zbuf[i];
            mean /= (float)H;
            for (int i = 0; i < H; i++) { float dv = zbuf[i] - mean; var += dv * dv; }
            float inv = 1.0f / sqrtf(var / (float)H + 1e-5f);
            for (int i = 0; i < H; i++) y[i] = (zbuf[i] - mean) * inv * nn->lng[k][i] + nn->lnb[k][i];
            matvec(nn->b1w[k], nn->b1b[k], y, t, 2 * H, H); silu(t, 2 * H);
            matvec(nn->b2w[k], nn->b2b[k], t, r, H, 2 * H);
            for (int i = 0; i < H; i++) zbuf[i] += r[i];
            if (layers) memcpy(layers->block[k], zbuf, sizeof(float) * (size_t)H);
        }
        zv = zbuf;
    }

    /* pointer target head, then the autoregressive heads */
    float logits[VIPER_N_LOGITS];
    float ptr[VNN_MAX_D];
    matvec(nn->pw, 0, zv, ptr, d, H);
    for (int s = 0; s < VIPER_N_SLOTS; s++) logits[s] = dotf(ptr, E[s], d) / sqrtf((float)d);
    logits[VIPER_NONE_SLOT] = dotf(nn->nullw, zv, H);
    int32_t act[VIPER_ACT_BRANCHES];
    int tgt = VIPER_NONE_SLOT; float best = -1e30f;
    for (int s = 0; s < VIPER_N_TGT; s++) if (mask[VM_TGT + s] && logits[s] > best) { best = logits[s]; tgt = s; }
    act[A_TGT] = tgt;
    if (trace) {
        int legal[VIPER_N_TGT];
        for (int k = 0; k < VIPER_N_TGT; ++k) legal[k] = mask[VM_TGT+k] != 0;
        memcpy(trace->probability, logits, VIPER_N_TGT * sizeof(float));
        softmax_masked(trace->probability, legal, VIPER_N_TGT);
    }
    const int prefix = head_prefix(F);
    float u[VNN_MAX_H + VNN_MAX_D + VNN_PREFIX];
    memcpy(u, zv, sizeof(float) * (size_t)H);
    memcpy(u + H, tgt < VIPER_N_SLOTS ? E[tgt] : nn->nulle, sizeof(float) * (size_t)d);
    float* pre = u + H + d;
    memset(pre, 0, sizeof(float) * (size_t)prefix);
    int off = 0;
    const int uw = H + d + prefix;
    for (int bch = 1; bch < F->branches; bch++) {
        int n = F->bins[bch], pick = 0; best = -1e30f;
        int traced_legal[VIPER_N_LOGITS];
        for (int k = 0; k < n; k++) {
            float v = dotf(nn->hw + (size_t)(off + k) * uw, u, uw) + nn->hb[off + k];
            logits[VIPER_N_TGT + off + k] = v;
            const int legal = F->mask_at[bch] < 0 ? 1 : mask[F->mask_at[bch] + tgt * F->mask_per_target[bch] + k];
            if (trace) traced_legal[k] = legal;
            if (legal && v > best) { best = v; pick = k; }
        }
        if (F == &PILOT && ((bch == A_RADAR && !(nn->flags & 2u)) || (bch == A_COMMIT && !(nn->flags & 4u)))) pick = 0;
        if (trace) {
            float* probability = trace->probability + VIPER_N_TGT + off;
            memcpy(probability, logits + VIPER_N_TGT + off, (size_t)n * sizeof(float));
            softmax_masked(probability, traced_legal, n);
        }
        act[bch] = pick;
        if (off + pick < prefix) pre[off + pick] = 1.0f;
        off += n;
    }
    if (logits_out) memcpy(logits_out, logits, sizeof(float) * (size_t)F->n_logits);
    if (act_out) memcpy(act_out, act, sizeof(int32_t) * (size_t)F->branches);
    if (trace) memcpy(trace->action, act, sizeof(act));
}

void viper_nn_step_traced(const ViperNN* nn, const float* obs, const unsigned char* mask,
                          float* h, float* logits_out, int32_t* act_out, ViperNetTrace* trace) {
    step_core(nn, obs, mask, h, logits_out, act_out, trace, NULL);
}

void viper_nn_step_layers(const ViperNN* nn, const float* obs, const unsigned char* mask,
                          float* h, float* logits_out, int32_t* act_out, ViperNNLayers* layers) {
    step_core(nn, obs, mask, h, logits_out, act_out, NULL, layers);
}

void viper_nn_step(const ViperNN* nn, const float* obs, const unsigned char* mask, float* h, float* logits_out, int32_t* act_out) {
    step_core(nn, obs, mask, h, logits_out, act_out, NULL, NULL);
}

static uint16_t trace_weight(float magnitude) {
    return (uint16_t)fminf(magnitude * VNN_TRACE_WEIGHT_SCALE + 0.5f, 65535.0f);
}

void viper_nn_trace_weights(const ViperNN* nn, ViperNetWeights* w) {
    if (iface_of(nn->s) != &PILOT) { memset(w, 0, sizeof(*w)); return; }
    int o = (int)nn->s.o, d = (int)nn->s.d, h = (int)nn->s.h;
    w->encoder_count = o;
    w->hidden_count = h;
    for (int v = 0; v < o; ++v)
        for (int f = 0; f < V2_OWN_DIM; ++f) {
            float strength = 0;
            for (int k = 0; k < o; ++k)
                strength += fabsf(nn->o2w[v*o+k] * nn->o1w[k*(V2_OWN_DIM+(int)nn->s.ext)+f]);
            w->own_to_encoder[v][f] = trace_weight(strength);
        }
    for (int v = 0; v < h; ++v)
        for (int k = 0; k < o; ++k)
            w->encoder_to_hidden[v][k] = trace_weight(fabsf(nn->gih[(2*h+v)*(o+d)+k]));
    for (int v = 0; v < VNN_HEAD_BINS; ++v)
        for (int k = 0; k < h; ++k)
            w->hidden_to_head[v][k] = trace_weight(fabsf(nn->hw[v*(h+d+VNN_PREFIX)+k]));
}

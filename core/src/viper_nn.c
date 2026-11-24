/* viper_nn.c - pure C99 inference for the exported ViperNet actor. See train/export_c99.py for the file layout. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "viper_nn.h"

#define HEAD 65
#define SLOTS 16
#define SLOT 14
static const int BR[7] = { 11, 11, 7, 5, 2, 5, 4 };

typedef struct { int o, i; float* w; float* b; } Lin;
struct ViperNN {
    int hidden, d, ctx, trunk;
    Lin m1, m2, gate, out, f1, f2, actor;
    float *ln1w, *ln1b, *ln2w, *ln2b;
    float *wih, *whh, *bih, *bhh;
    float* blob;
};

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static float silu(float x) { return x * sigm(x); }
static void lin(const Lin* l, const float* x, float* y) {
    for (int o = 0; o < l->o; o++) {
        const float* w = l->w + (size_t)o * l->i; float s = l->b[o];
        for (int i = 0; i < l->i; i++) s += w[i] * x[i];
        y[o] = s;
    }
}
static void layernorm_silu(float* x, int n, const float* g, const float* b) {
    float m = 0.0f, v = 0.0f;
    for (int i = 0; i < n; i++) m += x[i];
    m /= (float)n;
    for (int i = 0; i < n; i++) { float t = x[i] - m; v += t * t; }
    v = 1.0f / sqrtf(v / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) x[i] = silu((x[i] - m) * v * g[i] + b[i]);
}

ViperNN* viper_nn_load(const char* path) {
    FILE* f = fopen(path, "rb"); if (!f) return NULL;
    char magic[4]; int dims[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "VNN1", 4) || fread(dims, 4, 4, f) != 4) { fclose(f); return NULL; }
    ViperNN* n = (ViperNN*)calloc(1, sizeof(ViperNN));
    n->hidden = dims[0]; n->d = dims[1]; n->ctx = dims[2]; n->trunk = dims[3];
    if (n->hidden > VNN_MAX_H || n->d > 128 || n->ctx > 256 || n->trunk > 512) { fclose(f); free(n); return NULL; }
    long start = ftell(f); fseek(f, 0, SEEK_END); long sz = ftell(f) - start; fseek(f, start, SEEK_SET);
    n->blob = (float*)malloc((size_t)sz);
    if (!n->blob || fread(n->blob, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(n->blob); free(n); return NULL; }
    fclose(f);
    float* p = n->blob; int H = n->hidden, D = n->d, C = n->ctx, T = n->trunk;
#define TAKE(L, O, I) do { (L).o = (O); (L).i = (I); (L).w = p; p += (size_t)(O) * (I); (L).b = p; p += (O); } while (0)
    TAKE(n->m1, D, SLOT); TAKE(n->m2, D, D); TAKE(n->gate, D, HEAD); TAKE(n->out, C, 2 * D);
    TAKE(n->f1, T, HEAD + C); n->ln1w = p; p += T; n->ln1b = p; p += T;
    TAKE(n->f2, T, T); n->ln2w = p; p += T; n->ln2b = p; p += T;
    n->wih = p; p += (size_t)3 * H * T; n->whh = p; p += (size_t)3 * H * H; n->bih = p; p += 3 * H; n->bhh = p; p += 3 * H;
    TAKE(n->actor, VNN_N_LOGITS, H);
#undef TAKE
    if ((long)((char*)p - (char*)n->blob) != sz) { free(n->blob); free(n); return NULL; }
    return n;
}
void viper_nn_free(ViperNN* n) { if (n) { free(n->blob); free(n); } }
int viper_nn_hidden(const ViperNN* n) { return n->hidden; }

void viper_nn_step(const ViperNN* n, const float* obs, float* h, float* logits_out, int32_t* act_out) {
    const int H = n->hidden, D = n->d, C = n->ctx, T = n->trunk;
    float gate[128], t1[128], e[128], mean[128], mx[128], cat[256], ctx[256], x[512], x2[512];
    float gi[3 * VNN_MAX_H], gh[3 * VNN_MAX_H], h2[VNN_MAX_H], lg[VNN_N_LOGITS];
    const float* head = obs;
    lin(&n->gate, head, gate);
    for (int k = 0; k < D; k++) gate[k] = sigm(gate[k]);
    int nv = 0;
    for (int k = 0; k < D; k++) { mean[k] = 0.0f; mx[k] = -1e30f; }
    for (int s = 0; s < SLOTS; s++) {
        const float* sl = obs + HEAD + s * SLOT;
        if (!(sl[0] > 0.5f)) continue;
        lin(&n->m1, sl, t1); for (int k = 0; k < D; k++) t1[k] = silu(t1[k]);
        lin(&n->m2, t1, e);
        for (int k = 0; k < D; k++) { e[k] = silu(e[k]) * gate[k]; mean[k] += e[k]; if (e[k] > mx[k]) mx[k] = e[k]; }
        nv++;
    }
    for (int k = 0; k < D; k++) {
        if (nv) { cat[k] = mean[k] / (float)nv; cat[D + k] = mx[k]; } else { cat[k] = 0.0f; cat[D + k] = 0.0f; }
    }
    lin(&n->out, cat, ctx); for (int k = 0; k < C; k++) ctx[k] = silu(ctx[k]);
    memcpy(x, head, sizeof(float) * HEAD); memcpy(x + HEAD, ctx, sizeof(float) * C);
    lin(&n->f1, x, x2); layernorm_silu(x2, T, n->ln1w, n->ln1b);
    lin(&n->f2, x2, x); layernorm_silu(x, T, n->ln2w, n->ln2b);
    for (int o = 0; o < 3 * H; o++) {
        float si = n->bih[o], sh = n->bhh[o]; const float* wi = n->wih + (size_t)o * T; const float* wh = n->whh + (size_t)o * H;
        for (int i = 0; i < T; i++) si += wi[i] * x[i];
        for (int i = 0; i < H; i++) sh += wh[i] * h[i];
        gi[o] = si; gh[o] = sh;
    }
    for (int k = 0; k < H; k++) {
        float r = sigm(gi[k] + gh[k]), z = sigm(gi[H + k] + gh[H + k]);
        float nn = tanhf(gi[2 * H + k] + r * gh[2 * H + k]);
        h2[k] = (1.0f - z) * nn + z * h[k];
    }
    memcpy(h, h2, sizeof(float) * H);
    lin(&n->actor, h, lg);
    if (logits_out) memcpy(logits_out, lg, sizeof(lg));
    if (act_out) {
        int o = 0;
        for (int b = 0; b < 7; b++) { int best = 0; for (int k = 1; k < BR[b]; k++) if (lg[o + k] > lg[o + best]) best = k; act_out[b] = best; o += BR[b]; }
    }
}

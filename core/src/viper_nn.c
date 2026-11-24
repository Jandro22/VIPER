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
    int arch, hidden, d, ctx, trunk, token_experts, task_experts, use_gru;
    Lin m1, m2, gate, out, f1, f2, actor;
    float *ln1w, *ln1b, *ln2w, *ln2b;
    float *wih, *whh, *bih, *bhh;
    Lin token_embed, token_router, token_ex[8];
    Lin self_q, self_k, self_v, self_out, query, cross_key, cross_value;
    Lin task_router, task_l1[8], task_l2[8], head_proj;
    float *task_lnw[8], *task_lnb[8];
    float* blob;
};

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static float silu(float x) { return x * sigm(x); }
static void lin(const Lin* l, const float* x, float* y) {
    for (int o = 0; o < l->o; o++) {
        const float* w = l->w + (size_t)o * l->i; float s = l->b ? l->b[o] : 0.0f;
        for (int i = 0; i < l->i; i++) s += w[i] * x[i];
        y[o] = s;
    }
}
static void softmax(float* x, int n) {
    float m = -1e30f, z = 0.0f;
    for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); z += x[i]; }
    if (z < 1e-20f) z = 1.0f;
    for (int i = 0; i < n; i++) x[i] /= z;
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
    char magic[4]; int dims[7] = {0};
    if (fread(magic, 1, 4, f) != 4) { fclose(f); return NULL; }
    int arch = !memcmp(magic, "VNN1", 4) ? 1 : (!memcmp(magic, "VNN2", 4) ? 2 : 0);
    if (!arch || fread(dims, 4, arch == 1 ? 4 : 7, f) != (size_t)(arch == 1 ? 4 : 7)) { fclose(f); return NULL; }
    ViperNN* n = (ViperNN*)calloc(1, sizeof(ViperNN));
    n->arch = arch; n->hidden = dims[0]; n->d = dims[1]; n->ctx = dims[2]; n->trunk = dims[3];
    n->token_experts = arch == 2 ? dims[4] : 0; n->task_experts = arch == 2 ? dims[5] : 0;
    n->use_gru = arch == 1 ? 1 : dims[6];
    if (n->hidden < 1 || n->hidden > VNN_MAX_H || n->d < 1 || n->d > 128 || n->ctx < 1 || n->ctx > 256 ||
        n->trunk < 1 || n->trunk > 512 || n->token_experts < 0 || n->token_experts > 8 ||
        n->task_experts < 0 || n->task_experts > 8 || (arch == 2 && (!n->token_experts || !n->task_experts || n->use_gru < 0 || n->use_gru > 1))) {
        fclose(f); free(n); return NULL;
    }
    long start = ftell(f); fseek(f, 0, SEEK_END); long sz = ftell(f) - start; fseek(f, start, SEEK_SET);
    if (sz <= 0 || sz % (long)sizeof(float)) { fclose(f); free(n); return NULL; }
    n->blob = (float*)malloc((size_t)sz);
    if (!n->blob || fread(n->blob, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(n->blob); free(n); return NULL; }
    fclose(f);
    float* p = n->blob; int H = n->hidden, D = n->d, C = n->ctx, T = n->trunk;
#define TAKE(L, O, I) do { (L).o = (O); (L).i = (I); (L).w = p; p += (size_t)(O) * (I); (L).b = p; p += (O); } while (0)
#define TAKENB(L, O, I) do { (L).o = (O); (L).i = (I); (L).w = p; p += (size_t)(O) * (I); (L).b = NULL; } while (0)
    if (arch == 1) {
        TAKE(n->m1, D, SLOT); TAKE(n->m2, D, D); TAKE(n->gate, D, HEAD); TAKE(n->out, C, 2 * D);
        TAKE(n->f1, T, HEAD + C); n->ln1w = p; p += T; n->ln1b = p; p += T;
        TAKE(n->f2, T, T); n->ln2w = p; p += T; n->ln2b = p; p += T;
        n->wih = p; p += (size_t)3 * H * T; n->whh = p; p += (size_t)3 * H * H; n->bih = p; p += 3 * H; n->bhh = p; p += 3 * H;
        TAKE(n->actor, VNN_N_LOGITS, H);
    } else {
        TAKE(n->token_embed, D, SLOT); TAKE(n->token_router, n->token_experts, D);
        for (int i = 0; i < n->token_experts; i++) TAKE(n->token_ex[i], D, D);
        TAKE(n->gate, D, HEAD); TAKENB(n->self_q, D, D); TAKENB(n->self_k, D, D); TAKENB(n->self_v, D, D);
        TAKE(n->self_out, D, D); TAKE(n->query, D, HEAD); TAKENB(n->cross_key, D, D); TAKENB(n->cross_value, D, D);
        TAKE(n->out, C, D);
        TAKE(n->f1, T, HEAD + C); n->ln1w = p; p += T; n->ln1b = p; p += T;
        TAKE(n->f2, T, T); n->ln2w = p; p += T; n->ln2b = p; p += T;
        TAKE(n->task_router, n->task_experts, T);
        for (int i = 0; i < n->task_experts; i++) {
            TAKE(n->task_l1[i], T, T); n->task_lnw[i] = p; p += T; n->task_lnb[i] = p; p += T;
            TAKE(n->task_l2[i], T, T);
        }
        if (n->use_gru) {
            n->wih = p; p += (size_t)3 * H * T; n->whh = p; p += (size_t)3 * H * H;
            n->bih = p; p += 3 * H; n->bhh = p; p += 3 * H;
        } else TAKE(n->head_proj, H, T);
        TAKE(n->actor, VNN_N_LOGITS, H);
    }
#undef TAKE
#undef TAKENB
    if ((long)((char*)p - (char*)n->blob) != sz) { free(n->blob); free(n); return NULL; }
    return n;
}
void viper_nn_free(ViperNN* n) { if (n) { free(n->blob); free(n); } }
int viper_nn_hidden(const ViperNN* n) { return n->hidden; }

static void nn_features_v2(const ViperNN* n, const float* obs, float* x) {
    const int D = n->d, C = n->ctx, T = n->trunk;
    const float* head = obs;
    float tokens[SLOTS * 128] = {0}, qtok[SLOTS * 128] = {0}, ktok[SLOTS * 128] = {0}, vtok[SLOTS * 128] = {0};
    float gate[128], t1[128], tmp[128], ex[128], ew[8], tw[8], scores[SLOTS], agg[128], query[128], pooled[128];
    float ctx[256], cat[321], x2[512], mix[512] = {0}, expert[512];
    int valid[SLOTS], nv = 0;
    lin(&n->gate, head, gate); for (int k = 0; k < D; k++) gate[k] = sigm(gate[k]);
    for (int s = 0; s < SLOTS; s++) {
        const float* sl = obs + HEAD + s * SLOT;
        valid[s] = sl[0] > 0.5f;
        if (!valid[s]) continue;
        nv++;
        lin(&n->token_embed, sl, t1); for (int k = 0; k < D; k++) t1[k] = silu(t1[k]);
        lin(&n->token_router, t1, ew); softmax(ew, n->token_experts);
        for (int k = 0; k < D; k++) tokens[s * D + k] = 0.0f;
        for (int e = 0; e < n->token_experts; e++) {
            lin(&n->token_ex[e], t1, ex); for (int k = 0; k < D; k++) tokens[s * D + k] += ew[e] * silu(ex[k]);
        }
        for (int k = 0; k < D; k++) tokens[s * D + k] *= gate[k];
    }
    if (nv) {
        for (int s = 0; s < SLOTS; s++) if (valid[s]) {
            lin(&n->self_q, tokens + s * D, qtok + s * D);
            lin(&n->self_k, tokens + s * D, ktok + s * D);
            lin(&n->self_v, tokens + s * D, vtok + s * D);
        }
        for (int s = 0; s < SLOTS; s++) if (valid[s]) {
            for (int j = 0; j < SLOTS; j++) {
                float dot = 0.0f;
                if (valid[j]) for (int k = 0; k < D; k++) dot += qtok[s * D + k] * ktok[j * D + k];
                scores[j] = valid[j] ? dot / sqrtf((float)D) : -1e30f;
            }
            softmax(scores, SLOTS); for (int k = 0; k < D; k++) agg[k] = 0.0f;
            for (int j = 0; j < SLOTS; j++) if (valid[j])
                for (int k = 0; k < D; k++) agg[k] += scores[j] * vtok[j * D + k];
            lin(&n->self_out, agg, tmp);
            for (int k = 0; k < D; k++) tokens[s * D + k] += tmp[k];
        }
    }
    lin(&n->query, head, query);
    if (nv) {
        for (int s = 0; s < SLOTS; s++) {
            if (!valid[s]) { scores[s] = -1e30f; continue; }
            lin(&n->cross_key, tokens + s * D, ktok + s * D);
            lin(&n->cross_value, tokens + s * D, vtok + s * D);
            float dot = 0.0f; for (int k = 0; k < D; k++) dot += query[k] * ktok[s * D + k];
            scores[s] = dot / sqrtf((float)D);
        }
        softmax(scores, SLOTS); for (int k = 0; k < D; k++) pooled[k] = 0.0f;
        for (int s = 0; s < SLOTS; s++) if (valid[s])
            for (int k = 0; k < D; k++) pooled[k] += scores[s] * vtok[s * D + k];
    } else for (int k = 0; k < D; k++) pooled[k] = 0.0f;
    lin(&n->out, pooled, ctx); for (int k = 0; k < C; k++) ctx[k] = silu(ctx[k]);
    memcpy(cat, head, sizeof(float) * HEAD); memcpy(cat + HEAD, ctx, sizeof(float) * C);
    lin(&n->f1, cat, x2); layernorm_silu(x2, T, n->ln1w, n->ln1b);
    lin(&n->f2, x2, x); layernorm_silu(x, T, n->ln2w, n->ln2b);
    lin(&n->task_router, x, tw); softmax(tw, n->task_experts);
    for (int e = 0; e < n->task_experts; e++) {
        lin(&n->task_l1[e], x, expert); layernorm_silu(expert, T, n->task_lnw[e], n->task_lnb[e]);
        lin(&n->task_l2[e], expert, x2);
        for (int k = 0; k < T; k++) mix[k] += tw[e] * x2[k];
    }
    for (int k = 0; k < T; k++) x[k] += mix[k];
}

void viper_nn_step(const ViperNN* n, const float* obs, float* h, float* logits_out, int32_t* act_out) {
    const int H = n->hidden, D = n->d, C = n->ctx, T = n->trunk;
    float gate[128], t1[128], e[128], mean[128], mx[128], cat[256], ctx[256], x[512], x2[512];
    float gi[3 * VNN_MAX_H], gh[3 * VNN_MAX_H], h2[VNN_MAX_H], lg[VNN_N_LOGITS];
    const float* head = obs;
    if (n->arch == 2) nn_features_v2(n, obs, x);
    else {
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
    }
    if (n->use_gru) {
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
    } else {
        lin(&n->head_proj, x, h2); for (int k = 0; k < H; k++) h2[k] = silu(h2[k]);
    }
    memcpy(h, h2, sizeof(float) * H);
    lin(&n->actor, h, lg);
    if (logits_out) memcpy(logits_out, lg, sizeof(lg));
    if (act_out) {
        int o = 0;
        for (int b = 0; b < 7; b++) { int best = 0; for (int k = 1; k < BR[b]; k++) if (lg[o + k] > lg[o + best]) best = k; act_out[b] = best; o += BR[b]; }
    }
}

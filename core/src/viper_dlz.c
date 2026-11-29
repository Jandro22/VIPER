/* viper_dlz.c - DLZ lookup (host and device) and the flyout used to build and to audit the table. */
#include <math.h>
#include <string.h>
#ifndef __CUDA_ARCH__
#include <stdio.h>
#endif
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_dlz_lut.h"

float viper_dlz_table[DLZ_SIZE];
static ViperDlzHeader g_dlz_header;
static int g_dlz_loaded;

static const float DLZ_AX_M[DLZ_NM]     = { 0.4f, 0.6f, 0.8f, 0.9f, 1.0f, 1.2f, 1.4f, 1.6f };
static const float DLZ_AX_A[DLZ_NA]     = { 500.0f, 2000.0f, 3500.0f, 5000.0f, 6500.0f, 8000.0f, 10000.0f, 12000.0f };
static const float DLZ_AX_S[DLZ_NASP]   = { 0.0f, 25.0f, 50.0f, 75.0f, 100.0f, 125.0f, 150.0f, 180.0f };
static const float DLZ_AX_H[DLZ_NDH]    = { -4000.0f, -2000.0f, 0.0f, 2000.0f, 4000.0f };
static const float DLZ_AX_R0[DLZ_NR]    = { 1000.0f, 3000.0f, 6000.0f, 10000.0f, 15000.0f, 20000.0f, 25000.0f, 30000.0f, 37000.0f, 45000.0f, 57000.0f, 75000.0f };
static const float DLZ_AX_R1[DLZ_NR]    = { 300.0f, 800.0f, 1500.0f, 2500.0f, 3500.0f, 4500.0f, 5500.0f, 7000.0f, 8500.0f, 10000.0f, 12000.0f, 15000.0f };

float viper_dlz_axis(int axis, int i) {
    return axis == 0 ? DLZ_AX_M[i] : (axis == 1 ? DLZ_AX_A[i] : (axis == 2 ? DLZ_AX_S[i] : DLZ_AX_H[i]));
}
float viper_dlz_range(int wpn, int i) { return wpn == 0 ? DLZ_AX_R0[i] : DLZ_AX_R1[i]; }
float viper_dlz_missile_pk(int wpn) { return wpn == 0 ? 0.85f : 0.80f; }

int viper_dlz_index(int wpn, int im, int ia, int ias, int idh, int cls, int ir) {
    return ((((((wpn * DLZ_NM + im) * DLZ_NA + ia) * DLZ_NASP + ias) * DLZ_NDH + idh) * DLZ_NCLS + cls) * DLZ_NR) + ir;
}

static const float* dlz_data(void) {
#ifdef __CUDA_ARCH__
    return viper_dlz_table_dev;
#else
    return viper_dlz_table;
#endif
}

static void bracket(const float* ax, int n, float v, int* i0, float* t) {
    int i = 0;
    while (i < n - 2 && v > ax[i + 1]) i++;
    *i0 = i;
    *t = vclampf((v - ax[i]) / (ax[i + 1] - ax[i]), 0.0f, 1.0f);
}

/* Pk at the 12 range knots of one interpolated cell (4-D multilinear over the 16 surrounding cells) */
static void dlz_curve(int wpn, float mach, float alt, float asp, float dalt, int cls, float* out) {
    int im, ia, is, ih; float tm, ta, ts, th;
    bracket(DLZ_AX_M, DLZ_NM, mach, &im, &tm);
    bracket(DLZ_AX_A, DLZ_NA, alt, &ia, &ta);
    bracket(DLZ_AX_S, DLZ_NASP, asp, &is, &ts);
    bracket(DLZ_AX_H, DLZ_NDH, dalt, &ih, &th);
    const float* d = dlz_data();
    for (int r = 0; r < DLZ_NR; r++) out[r] = 0.0f;
    for (int c = 0; c < 16; c++) {
        float w = ((c & 1) ? tm : 1.0f - tm) * ((c & 2) ? ta : 1.0f - ta) * ((c & 4) ? ts : 1.0f - ts) * ((c & 8) ? th : 1.0f - th);
        if (w <= 0.0f) continue;
        int base = viper_dlz_index(wpn, im + (c & 1), ia + ((c >> 1) & 1), is + ((c >> 2) & 1), ih + ((c >> 3) & 1), cls, 0);
        for (int r = 0; r < DLZ_NR; r++) out[r] += w * d[base + r];
    }
}

float viper_dlz_pk(int wpn, float mach, float alt, float asp, float dalt, int cls, float range) {
    float cur[DLZ_NR];
    dlz_curve(wpn, mach, alt, asp, dalt, cls, cur);
    const float* rr = wpn == 0 ? DLZ_AX_R0 : DLZ_AX_R1;
    if (range >= rr[DLZ_NR - 1]) return range > 1.15f * rr[DLZ_NR - 1] ? 0.0f : cur[DLZ_NR - 1];
    if (range <= rr[0]) return cur[0] * vclampf(range / rr[0], 0.0f, 1.0f);
    int i; float t; bracket(rr, DLZ_NR, range, &i, &t);
    return cur[i] + t * (cur[i + 1] - cur[i]);
}

float viper_dlz_r50(int wpn, float mach, float alt, float asp, float dalt, int cls) {
    float cur[DLZ_NR];
    dlz_curve(wpn, mach, alt, asp, dalt, cls, cur);
    const float* rr = wpn == 0 ? DLZ_AX_R0 : DLZ_AX_R1;
    for (int i = DLZ_NR - 1; i >= 0; i--) {
        if (cur[i] >= 0.5f) {
            if (i == DLZ_NR - 1) return rr[i];
            float t = (cur[i] - 0.5f) / fmaxf(cur[i] - cur[i + 1], 1e-4f);
            return rr[i] + t * (rr[i + 1] - rr[i]);
        }
    }
    return 0.0f;
}

int viper_dlz_loaded(void) {
#ifdef __CUDA_ARCH__
    return 1;
#else
    return g_dlz_loaded;
#endif
}
const ViperDlzHeader* viper_dlz_header(void) {
#ifndef __CUDA_ARCH__
    return &g_dlz_header;
#else
    return 0;
#endif
}

int viper_dlz_load(const char* path) {
#ifndef __CUDA_ARCH__
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    ViperDlzHeader h;
    int ok = fread(&h, sizeof(h), 1, f) == 1 && !memcmp(h.magic, "VDLZ", 4) && h.version == DLZ_VERSION &&
             h.dims[0] == DLZ_NWPN && h.dims[1] == DLZ_NM && h.dims[2] == DLZ_NA && h.dims[3] == DLZ_NASP && h.dims[4] == DLZ_NDH &&
             h.dims[5] == DLZ_NCLS && h.dims[6] == DLZ_NR;
    if (ok) ok = fread(viper_dlz_table, sizeof(float), DLZ_SIZE, f) == DLZ_SIZE;
    fclose(f);
    if (ok) { g_dlz_header = h; g_dlz_loaded = 1; }
    return ok;
#else
    (void)path; return 0;
#endif
}

int viper_dlz_load_memory(const void* data, unsigned long long size) {
#ifndef __CUDA_ARCH__
    ViperDlzHeader h;
    if (!data || size < sizeof(h) + sizeof(float) * (unsigned long long)DLZ_SIZE) return 0;
    memcpy(&h, data, sizeof(h));
    if (memcmp(h.magic, "VDLZ", 4) || h.version != DLZ_VERSION || h.dims[0] != DLZ_NWPN || h.dims[1] != DLZ_NM || h.dims[2] != DLZ_NA ||
        h.dims[3] != DLZ_NASP || h.dims[4] != DLZ_NDH || h.dims[5] != DLZ_NCLS || h.dims[6] != DLZ_NR) return 0;
    memcpy(viper_dlz_table, (const unsigned char*)data + sizeof(h), sizeof(float) * DLZ_SIZE);
    g_dlz_header = h; g_dlz_loaded = 1;
    return 1;
#else
    (void)data; (void)size; return 0;
#endif
}

/* ---------------------------------------------------------------- flyout
 * Shooter at the origin heading north, target `range` metres north at `dalt`, with the given aspect (0 = flying straight at
 * the shooter).  The target is a turn-rate-limited point mass flying its defender-class tactic; the missile is the real one:
 * viper_weapon_fire + viper_weapons_step.  Small per-sample jitter spreads the geometry inside the cell. */
static float dlz_rand(uint32_t* s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x ? x : 1u; return (float)(x >> 8) * (1.0f / 16777216.0f); }

int viper_dlz_flyout(ViperEnv* e, int wpn, float mach, float alt, float asp, float dalt, int cls, float range, uint32_t seed) {
    uint32_t rs = seed * 2654435761u + 12345u;
    for (int k = 0; k < 4; k++) dlz_rand(&rs);
    memset(&e->jets[0], 0, sizeof(JetState) * 2);
    memset(e->missiles, 0, sizeof(e->missiles));
    for (int s = 0; s < VIPER_MAX_SAMS; s++) e->sams[s].alive = 0;
    for (int g = 0; g < VIPER_MAX_GROUND; g++) e->ground[g].alive = 0;
    memset(&e->world, 0, sizeof(e->world));
    e->world.preset.max_g = 9.0f; e->world.preset.thrust_mult = 1.0f; e->world.preset.drag_mult = 1.0f; e->world.preset.ammo_mult = 1.0f;
    e->world.preset.density_mult = 1.0f; e->world.hm_scale = 1.0f; e->world.ground_elev = -20000.0f;     /* no terrain in the table */
    e->n_jets = 2; e->rng_state = seed ? seed : 1u;

    float a_snd, rho; viper_atmosphere(alt, &rho, 0, &a_snd, 0);
    float Vs = mach * a_snd;
    float talt = fmaxf(alt + dalt, 300.0f);
    float at_snd; viper_atmosphere(talt, &rho, 0, &at_snd, 0);
    float Vt = 0.85f * at_snd;
    float rj = range * (1.0f + 0.03f * (dlz_rand(&rs) - 0.5f));
    float aj = (asp + 8.0f * (dlz_rand(&rs) - 0.5f)) * 0.017453293f;
    float side = dlz_rand(&rs) < 0.5f ? -1.0f : 1.0f;
    float delay = 0.5f + 3.0f * dlz_rand(&rs);
    float aggr = cls == DLZ_DEF_EVASIVE && dlz_rand(&rs) < 0.5f ? 7.0f : 4.0f;

    JetState* s = &e->jets[0]; JetState* t = &e->jets[1];
    float dz = alt - talt;                                 /* NED z difference */
    float slant = sqrtf(rj * rj + dz * dz);
    float pitch = atan2f(talt - alt, rj);
    s->alive = 1; s->team = 0; s->health = 1.0f; s->target = 1; s->n_amraam = 1; s->n_aim9 = 1;
    s->weapon_range_mult = 1.0f; s->weapon_pk_mult = 1.0f;
    s->rb.pos = v3(0.0f, 0.0f, -alt);
    s->rb.q = qfrom_euler(0.0f, pitch, 0.0f);
    s->rb.vel = v3(Vs * cosf(pitch), 0.0f, -Vs * sinf(pitch));
    (void)slant;
    float hdg = 3.14159265f + side * aj;                    /* 180 deg = straight back at the shooter */
    t->alive = 1; t->team = 1; t->health = 1.0f; t->radar_on = 0;
    t->rb.pos = v3(rj, 0.0f, -talt);
    t->rb.q = qfrom_euler(0.0f, 0.0f, hdg);
    t->rb.vel = v3(Vt * cosf(hdg), Vt * sinf(hdg), 0.0f);
    t->cm_charges = 30;
    e->trk_team[0] = 1ull << 1; e->trk_own[0] = 1ull << 1; e->trk_team[1] = 0;

    if (!viper_weapon_fire(e, 0, wpn == 0 ? VWPN_AAM : VWPN_IR)) return 0;
    const float dt = 0.05f;
    float h_t = talt;
    for (int k = 0; k < 1600; k++) {
        float time = k * dt;
        /* defender tactic */
        const MissileState* m = &e->missiles[0];
        if (!m->active) break;
        Vec3 rel = v3sub(m->pos, t->rb.pos);
        float r = v3len(rel);
        float want = hdg, g = 1.0f, climb = 0.0f;
        if (cls != DLZ_DEF_NONE && time >= delay) {
            float brg = atan2f(rel.y, rel.x);
            want = brg + side * 1.5707963f;                   /* beam the missile */
            g = cls == DLZ_DEF_EVASIVE ? aggr : 4.5f;
            if (cls == DLZ_DEF_EVASIVE) {
                if (r > 12000.0f) want = brg + 3.14159265f;   /* run it out of energy while far, notch when close */
                climb = h_t > 1500.0f ? -80.0f : 0.0f;        /* drag into thick air */
            }
            if (cls >= DLZ_DEF_NOTCH_CM && r < 4500.0f && t->cm_timer <= 0.0f && t->cm_charges > 0) { t->cm_charges--; t->cm_timer = 4.0f; }
        }
        float d = want - hdg;
        while (d > 3.14159265f) d -= 6.2831853f;
        while (d < -3.14159265f) d += 6.2831853f;
        float rate = g > 1.0f ? 9.80665f * sqrtf(g * g - 1.0f) / Vt : 0.0f;
        hdg += vclampf(d, -rate * dt, rate * dt);
        h_t = fmaxf(h_t + climb * dt, 300.0f);
        t->rb.vel = v3(Vt * cosf(hdg), Vt * sinf(hdg), -(climb != 0.0f && h_t > 300.0f ? climb : 0.0f));
        t->rb.pos = v3add(t->rb.pos, v3scale(t->rb.vel, dt));
        t->rb.pos.z = -h_t;
        viper_weapons_step(e, dt);
        if (t->health < 1.0f || !t->alive) return 1;
        if (t->cm_timer > 0.0f) t->cm_timer -= dt;
    }
    return (t->health < 1.0f || !t->alive) ? 1 : 0;
}

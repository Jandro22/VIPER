/* viper_campaign.c - "Pocket BMS" dynamic campaign (see viper_campaign.h).  Pure C99, no heap, deterministic per seed. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include "viper_campaign.h"
#include "viper_types.h"

#define FLIGHT_KM_PER_MIN 13.0f     /* ~220 m/s cruise */
#define SAM_RANGE_KM      35.0f
#define AIR_ENGAGE_KM     25.0f
#define TURNAROUND_MIN    90.0f
#define STATION_MIN       25.0f
#define SUPPLY_PER_FACTORY 40.0f    /* points per hour at 100 % with full power */

/* ------------------------------------------------------------------ helpers */
static uint32_t rnd(ViperCampaign* c) { uint32_t x = c->rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; c->rng = x ? x : 0x9E3779B9u; return c->rng; }
static float rndf(ViperCampaign* c, float a, float b) { return a + (b - a) * (float)(rnd(c) >> 8) * (1.0f / 16777216.0f); }
static float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static float dist(float ax, float ay, float bx, float by) { return sqrtf((ax - bx) * (ax - bx) + (ay - by) * (ay - by)); }
static const char* SIDE[2] = { "Blue", "Red" };

static void logf_(ViperCampaign* c, int side, const char* fmt, ...) {
    VcEvent* e = &c->log[c->log_head];
    e->t = c->time; e->side = (uint8_t)side;
    va_list ap; va_start(ap, fmt); vsnprintf(e->text, sizeof e->text, fmt, ap); va_end(ap);
    c->log_head = (c->log_head + 1) % VC_LOG; if (c->n_log < VC_LOG) c->n_log++;
}

const char* viper_campaign_mission_name(int m) {
    static const char* N[VM_MISSIONS] = { "CAP", "SWEEP", "ESCORT", "SEAD", "STRIKE", "CAS" };
    return m >= 0 && m < VM_MISSIONS ? N[m] : "?";
}
const char* viper_campaign_type_name(int t) {
    static const char* N[VO_N] = { "airbase", "SAM", "factory", "power", "depot", "bridge", "city", "radar", "front" };
    return t >= 0 && t < VO_N ? N[t] : "?";
}
int viper_campaign_mode_of(int m) {
    switch (m) { case VM_SEAD: return MODE_SEAD; case VM_STRIKE: case VM_CAS: return MODE_CAS; case VM_ESCORT: return MODE_ESCORT; default: return MODE_ENGAGE_AIR; }
}
int viper_campaign_scenario_of(int m) {
    switch (m) { case VM_SEAD: return SCEN_SEAD; case VM_STRIKE: case VM_CAS: return SCEN_CAS; case VM_SWEEP: return SCEN_BVR; default: return SCEN_BVR; }
}

int viper_campaign_neighbor(const ViperCampaign* c, int a, int b) {
    for (int l = 0; l < c->n_link; l++) if ((c->link[l].a == a && c->link[l].b == b) || (c->link[l].a == b && c->link[l].b == a)) return l;
    return -1;
}

static int enemy_bn_at(const ViperCampaign* c, int side, int node) {
    for (int i = 0; i < c->n_bn; i++) if (c->bn[i].alive && c->bn[i].side != side && c->bn[i].node == node && c->bn[i].progress <= 0.0f) return 1;
    return 0;
}

/* a node `side` can move / ship supply through: its own, not a destroyed bridge, not held by enemy battalions */
int viper_campaign_passable(const ViperCampaign* c, int side, int node) {
    const VcObjective* o = &c->obj[node];
    if (o->type == VO_BRIDGE && o->status < 40.0f) return 0;
    return o->owner == side && !enemy_bn_at(c, side, node);
}

/* ------------------------------------------------------------------ theatre */
static int add_obj(ViperCampaign* c, const char* name, int type, int owner, float x, float y, float value) {
    VcObjective* o = &c->obj[c->n_obj];
    memset(o, 0, sizeof(*o));
    snprintf(o->name, sizeof o->name, "%s", name);
    o->type = (uint8_t)type; o->owner = (uint8_t)owner; o->x = x + rndf(c, -2, 2); o->y = y + rndf(c, -2, 2);
    o->pak = (uint8_t)(x < 55.0f ? 0 : (x < 95.0f ? 1 : 2));
    o->status = 100.0f; o->supply = 30.0f; o->value = value; o->hops = -1; o->garrison = 15.0f + 6.0f * value;
    return c->n_obj++;
}
static void add_link(ViperCampaign* c, int a, int b, int rail) {
    VcLink* l = &c->link[c->n_link++];
    l->a = (uint8_t)a; l->b = (uint8_t)b; l->rail = (uint8_t)rail;
    l->km = dist(c->obj[a].x, c->obj[a].y, c->obj[b].x, c->obj[b].y);
}
static void add_bn(ViperCampaign* c, const char* name, int side, int node) {
    VcBattalion* b = &c->bn[c->n_bn++];
    memset(b, 0, sizeof(*b));
    snprintf(b->name, sizeof b->name, "%s", name);
    b->side = (uint8_t)side; b->alive = 1; b->node = b->dest = b->next = (uint8_t)node; b->strength = 100.0f; b->supply = 80.0f;
}
static void add_sqn(ViperCampaign* c, const char* name, int side, int base, int multirole, int n) {
    VcSquadron* s = &c->sqn[c->n_sqn++];
    memset(s, 0, sizeof(*s));
    snprintf(s->name, sizeof s->name, "%s", name);
    s->side = (uint8_t)side; s->base = (uint8_t)base; s->multirole = (uint8_t)multirole; s->aircraft = s->ready = (int16_t)n;
}

/* one side's half of the map; Red is Blue mirrored north of the river (y -> 150 - y) */
typedef struct { int capital, city, ab1, ab2, power, fac1, fac2, depot, sam1, sam2, radar, xw, xe, fw, fc, fe; } Half;
static Half build_half(ViperCampaign* c, int side) {
    const char* P = side == VC_BLUE ? "B" : "R";
    char n[20];
#define Y(y) (side == VC_BLUE ? (y) : 150.0f - (y))
#define NM(s) (snprintf(n, sizeof n, "%s-%s", P, s), n)
    Half h;
    h.capital = add_obj(c, NM("Capital"), VO_CITY, side, 75, Y(8), 10); c->obj[h.capital].capital = 1;
    h.city  = add_obj(c, NM("Rivertown"), VO_CITY, side, 28, Y(34), 5);
    h.ab1   = add_obj(c, NM("North AB"), VO_AIRBASE, side, 42, Y(20), 7);
    h.ab2   = add_obj(c, NM("East AB"), VO_AIRBASE, side, 112, Y(24), 7);
    h.power = add_obj(c, NM("Power"), VO_POWER, side, 75, Y(24), 8);
    h.fac1  = add_obj(c, NM("Works W"), VO_FACTORY, side, 55, Y(31), 7);
    h.fac2  = add_obj(c, NM("Works E"), VO_FACTORY, side, 95, Y(31), 7);
    h.depot = add_obj(c, NM("Depot"), VO_DEPOT, side, 75, Y(48), 6);
    h.sam1  = add_obj(c, NM("SAM W"), VO_SAM, side, 48, Y(56), 6);
    h.sam2  = add_obj(c, NM("SAM E"), VO_SAM, side, 102, Y(56), 6);
    h.radar = add_obj(c, NM("Radar"), VO_RADAR, side, 75, Y(60), 4);
    h.xw    = add_obj(c, NM("Xroads W"), VO_DEPOT, side, 30, Y(52), 4);
    h.xe    = add_obj(c, NM("Xroads E"), VO_DEPOT, side, 120, Y(52), 4);
    h.fw    = add_obj(c, NM("Front W"), VO_FRONT, side, 30, Y(68), 3);
    h.fc    = add_obj(c, NM("Front C"), VO_FRONT, side, 75, Y(68), 3);
    h.fe    = add_obj(c, NM("Front E"), VO_FRONT, side, 120, Y(68), 3);
#undef Y
#undef NM
    int L[][3] = { { h.capital, h.power, 1 }, { h.capital, h.fac1, 1 }, { h.capital, h.fac2, 1 }, { h.power, h.fac1, 0 }, { h.power, h.fac2, 0 },
                   { h.fac1, h.ab1, 0 }, { h.fac2, h.ab2, 0 }, { h.fac1, h.depot, 1 }, { h.fac2, h.depot, 1 }, { h.city, h.ab1, 0 },
                   { h.city, h.xw, 0 }, { h.fac1, h.xw, 0 }, { h.fac2, h.xe, 0 }, { h.ab2, h.xe, 0 }, { h.depot, h.radar, 0 },
                   { h.depot, h.sam1, 0 }, { h.depot, h.sam2, 0 }, { h.xw, h.fw, 0 }, { h.depot, h.fc, 1 }, { h.xe, h.fe, 0 },
                   { h.xw, h.sam1, 0 }, { h.xe, h.sam2, 0 }, { h.radar, h.fc, 0 } };
    for (int k = 0; k < (int)(sizeof(L) / sizeof(L[0])); k++) add_link(c, L[k][0], L[k][1], L[k][2]);
    return h;
}

void viper_campaign_init(ViperCampaign* c, uint32_t seed) {
    memset(c, 0, sizeof(*c));
    c->rng = seed * 2654435761u + 0x1234567u; if (!c->rng) c->rng = 1;
    c->winner = -1;
    for (int s = 0; s < 2; s++) for (int p = 0; p < VC_PAKS; p++) c->pak_weight[s][p] = 0.6f;
    Half b = build_half(c, VC_BLUE), r = build_half(c, VC_RED);
    /* the river at y = 75: three bridges; West and Centre start Blue, East starts Red */
    int bw = add_obj(c, "Bridge W", VO_BRIDGE, VC_BLUE, 30, 75, 6), bc = add_obj(c, "Bridge C", VO_BRIDGE, VC_BLUE, 75, 75, 7),
        be = add_obj(c, "Bridge E", VO_BRIDGE, VC_RED, 120, 75, 6);
    add_link(c, b.fw, bw, 0); add_link(c, bw, r.fw, 0); add_link(c, b.fc, bc, 1); add_link(c, bc, r.fc, 1); add_link(c, b.fe, be, 0); add_link(c, be, r.fe, 0);
    const Half* H[2] = { &b, &r };
    for (int s = 0; s < 2; s++) {
        const Half* h = H[s];
        char n[16];
        const int fronts[3] = { h->fw, h->fc, h->fe };
        for (int k = 0; k < 6; k++) { snprintf(n, sizeof n, "%s %d Armd", s ? "R" : "B", k + 1); add_bn(c, n, s, fronts[k % 3]); }
        snprintf(n, sizeof n, "%s Res 1", s ? "R" : "B"); add_bn(c, n, s, h->depot);
        snprintf(n, sizeof n, "%s Res 2", s ? "R" : "B"); add_bn(c, n, s, h->xe);
        add_sqn(c, s ? "R 1 FS" : "B 1 FS", s, h->ab1, 0, 12);
        add_sqn(c, s ? "R 2 FS" : "B 2 FS", s, h->ab1, 0, 10);
        add_sqn(c, s ? "R 3 MR" : "B 3 MR", s, h->ab2, 1, 14);
    }
    logf_(c, VC_BLUE, "War begins: %d objectives, %d links, %d battalions, %d squadrons", c->n_obj, c->n_link, c->n_bn, c->n_sqn);
}

void viper_campaign_set_pak(ViperCampaign* c, int side, int pak, float w) {
    if (side >= 0 && side < 2 && pak >= 0 && pak < VC_PAKS) c->pak_weight[side][pak] = clampf(w, 0.0f, 1.0f);
}

/* ------------------------------------------------------------------ logistics (hourly) */
static void bfs_hops(ViperCampaign* c, int side) {
    int q[VC_MAX_OBJ], qh = 0, qt = 0;
    for (int i = 0; i < c->n_obj; i++) if (c->obj[i].owner == side) c->obj[i].hops = -1;
    for (int i = 0; i < c->n_obj; i++)
        if (c->obj[i].owner == side && c->obj[i].type == VO_FACTORY && c->obj[i].status > 10.0f && viper_campaign_passable(c, side, i)) { c->obj[i].hops = 0; q[qt++] = i; }
    while (qh < qt) {
        int a = q[qh++];
        for (int l = 0; l < c->n_link; l++) {
            int b = c->link[l].a == a ? c->link[l].b : (c->link[l].b == a ? c->link[l].a : -1);
            if (b < 0 || c->obj[b].owner != side || c->obj[b].hops >= 0 || !viper_campaign_passable(c, side, b)) continue;
            c->obj[b].hops = (int16_t)(c->obj[a].hops + 1); q[qt++] = b;
        }
    }
}

static void logistics_hour(ViperCampaign* c) {
    for (int s = 0; s < 2; s++) {
        bfs_hops(c, s);
        float power = 0.0f, need = 0.0f;
        for (int i = 0; i < c->n_obj; i++) if (c->obj[i].owner == s) {
            if (c->obj[i].type == VO_POWER) power += c->obj[i].status / 100.0f * 2.0f;          /* one plant runs two factories */
            if (c->obj[i].type == VO_FACTORY) need += 1.0f;
        }
        float pf = need > 0 ? clampf(power / need, 0.0f, 1.0f) : 0.0f, made = 0.0f;
        for (int i = 0; i < c->n_obj; i++) if (c->obj[i].owner == s && c->obj[i].type == VO_FACTORY && c->obj[i].hops == 0)
            made += SUPPLY_PER_FACTORY * c->obj[i].status / 100.0f * (0.25f + 0.75f * pf);
        c->production[s] = made;
        /* deliver: consumers that can be reached share the output, less 6 % per hop of road */
        float wsum = 0.0f;
        for (int i = 0; i < c->n_obj; i++) { const VcObjective* o = &c->obj[i]; if (o->owner == s && o->hops >= 0 && o->type != VO_FACTORY && o->type != VO_POWER) wsum += 1.0f; }
        for (int i = 0; i < c->n_obj; i++) {
            VcObjective* o = &c->obj[i];
            if (o->owner != s) continue;
            if (o->hops >= 0 && o->type != VO_FACTORY && o->type != VO_POWER && wsum > 0) o->supply += made / wsum * powf(0.94f, (float)o->hops);
            o->supply = clampf(o->supply * 0.98f, 0.0f, 200.0f);                                  /* spoilage / upkeep */
            if (o->status < 100.0f && o->supply > 4.0f) { o->status = fminf(100.0f, o->status + 3.0f); o->supply -= 2.0f; }   /* repair */
            float gmax = 15.0f + 6.0f * o->value;
            if (o->garrison < gmax && o->supply > 3.0f && o->hops >= 0) { o->garrison = fminf(gmax, o->garrison + 4.0f); o->supply -= 1.0f; }
        }
        /* battalions draw from the node they stand on; cut off -> they wither */
        for (int k = 0; k < c->n_bn; k++) {
            VcBattalion* b = &c->bn[k];
            if (!b->alive || b->side != s) continue;
            VcObjective* o = &c->obj[b->node];
            int fed = o->owner == s && o->hops >= 0;
            float want = 100.0f - b->supply, take = fed ? fminf(want, o->supply * 0.6f) : 0.0f;
            o->supply -= take; b->supply = clampf(b->supply + take - 4.0f, 0.0f, 100.0f);
            if (b->supply > 50.0f && b->strength < 100.0f && fed) { b->strength = fminf(100.0f, b->strength + 1.5f); o->supply = fmaxf(0.0f, o->supply - 3.0f); }
        }
    }
}

/* ------------------------------------------------------------------ ground war (GTM) */
static int next_hop(const ViperCampaign* c, int side, int from, int to) {
    /* BFS over nodes the side may enter: its own passable nodes plus the destination */
    int prev[VC_MAX_OBJ], q[VC_MAX_OBJ], qh = 0, qt = 0;
    for (int i = 0; i < c->n_obj; i++) prev[i] = -2;
    prev[from] = -1; q[qt++] = from;
    while (qh < qt) {
        int a = q[qh++];
        if (a == to) break;
        for (int l = 0; l < c->n_link; l++) {
            int b = c->link[l].a == a ? c->link[l].b : (c->link[l].b == a ? c->link[l].a : -1);
            if (b < 0 || prev[b] != -2) continue;
            if (b != to && !viper_campaign_passable(c, side, b)) continue;
            if (c->obj[b].type == VO_BRIDGE && c->obj[b].status < 40.0f) continue;
            prev[b] = a; q[qt++] = b;
        }
    }
    if (prev[to] == -2) return -1;
    int n = to;
    while (prev[n] != from && prev[n] >= 0) n = prev[n];
    return n;
}

static void gtm(ViperCampaign* c) {
    for (int k = 0; k < c->n_bn; k++) {
        VcBattalion* b = &c->bn[k];
        if (!b->alive || b->progress > 0.0f) continue;
        int s = b->side;
        b->dug_in = 0;
        if (b->strength < 35.0f || b->supply < 20.0f) {                       /* too weak: fall back to a supplied node */
            if (c->obj[b->node].owner == s && c->obj[b->node].hops >= 0) { b->dug_in = 1; b->dest = b->node; continue; }
            int best = -1; float bd = 1e9f;
            for (int i = 0; i < c->n_obj; i++) if (c->obj[i].owner == s && c->obj[i].hops >= 0) {
                float d = dist(c->obj[i].x, c->obj[i].y, c->obj[b->node].x, c->obj[b->node].y);
                if (d < bd && next_hop(c, s, b->node, i) >= 0) { bd = d; best = i; }
            }
            b->dest = (uint8_t)(best >= 0 ? best : b->node);
            continue;
        }
        /* attack: the best enemy node adjacent to friendly territory */
        int best = -1; float bs = 0.0f;
        for (int l = 0; l < c->n_link; l++) {
            for (int e = 0; e < 2; e++) {
                int own = e ? c->link[l].b : c->link[l].a, tgt = e ? c->link[l].a : c->link[l].b;
                if (c->obj[own].owner != s || c->obj[tgt].owner == s) continue;
                if (c->obj[tgt].type == VO_BRIDGE && c->obj[tgt].status < 40.0f) continue;
                if (c->obj[own].type == VO_BRIDGE && c->obj[own].status < 40.0f) continue;
                float d = dist(c->obj[tgt].x, c->obj[tgt].y, c->obj[b->node].x, c->obj[b->node].y);
                int def = 0;
                for (int j = 0; j < c->n_bn; j++) if (c->bn[j].alive && c->bn[j].side != s && c->bn[j].node == tgt) def++;
                float sc = (c->obj[tgt].value + 2.0f) * (0.2f + c->pak_weight[s][c->obj[tgt].pak]) / (1.0f + d / 25.0f) / (1.0f + 0.6f * def);
                if (sc > bs) { bs = sc; best = tgt; }
            }
        }
        /* hold the line if the own front node would be left empty */
        int mates = 0;
        for (int j = 0; j < c->n_bn; j++) if (j != k && c->bn[j].alive && c->bn[j].side == s && c->bn[j].node == b->node) mates++;
        if (c->obj[b->node].type == VO_FRONT && mates == 0 && enemy_bn_at(c, s, b->node) == 0 && rndf(c, 0, 1) < 0.5f) { b->dest = b->node; continue; }
        if (best >= 0) b->dest = (uint8_t)best;
    }
}

static void ground_minute(ViperCampaign* c) {
    /* movement */
    for (int k = 0; k < c->n_bn; k++) {
        VcBattalion* b = &c->bn[k];
        if (!b->alive || b->dest == b->node) continue;
        if (b->progress <= 0.0f) {
            int n = next_hop(c, b->side, b->node, b->dest);
            if (n < 0) { b->dest = b->node; continue; }
            if (enemy_bn_at(c, b->side, b->node)) continue;                     /* engaged: no moving off */
            b->next = (uint8_t)n; b->progress = 0.001f;
        }
        int l = viper_campaign_neighbor(c, b->node, b->next);
        float km = l >= 0 ? c->link[l].km : 1.0f;
        float speed = 0.25f * (0.4f + 0.6f * b->supply / 100.0f) * (l >= 0 && c->link[l].rail ? 1.3f : 1.0f);
        b->progress += speed;
        if (b->progress >= km) { b->node = b->next; b->progress = 0.0f; }
    }
    /* combat at every contested node */
    for (int i = 0; i < c->n_obj; i++) {
        float force[2] = { 0, 0 };
        for (int k = 0; k < c->n_bn; k++) { const VcBattalion* b = &c->bn[k]; if (b->alive && b->node == i && b->progress <= 0.0f) force[b->side] += b->strength * (0.3f + 0.7f * b->supply / 100.0f) * (b->dug_in ? 1.25f : 1.0f); }
        VcObjective* o = &c->obj[i];
        int occupier = force[0] > 0 && force[1] <= 0 ? 0 : (force[1] > 0 && force[0] <= 0 ? 1 : -1);
        if (occupier >= 0 && occupier != o->owner && o->garrison > 0.0f) {      /* the garrison fights the occupier */
            float g = o->garrison * (0.4f + 0.6f * fminf(o->supply, 30.0f) / 30.0f);
            o->garrison = fmaxf(0.0f, o->garrison - 0.004f * force[occupier] * rndf(c, 0.7f, 1.3f));
            for (int k = 0; k < c->n_bn; k++) {
                VcBattalion* b = &c->bn[k];
                if (!b->alive || b->node != i || b->progress > 0.0f) continue;
                b->strength -= 0.004f * g * rndf(c, 0.7f, 1.3f);
                if (b->strength <= 5.0f) { b->alive = 0; logf_(c, b->side, "%s destroyed attacking %s", b->name, o->name); }
            }
            o->capture = 0.0f;
            continue;
        }
        if (force[0] > 0 && force[1] > 0) {
            force[o->owner] *= 1.5f;                                             /* defender's advantage */
            for (int k = 0; k < c->n_bn; k++) {
                VcBattalion* b = &c->bn[k];
                if (!b->alive || b->node != i || b->progress > 0.0f) continue;
                float share = 0.0f;
                for (int j = 0; j < c->n_bn; j++) if (c->bn[j].alive && c->bn[j].node == i && c->bn[j].side == b->side && c->bn[j].progress <= 0.0f) share += 1.0f;
                b->strength -= 0.0025f * force[1 - b->side] / fmaxf(share, 1.0f) * rndf(c, 0.7f, 1.3f);
                b->supply = fmaxf(0.0f, b->supply - 0.15f);
                if (b->strength <= 5.0f) { b->alive = 0; logf_(c, b->side, "%s destroyed at %s", b->name, o->name); }
            }
            o->status = fmaxf(0.0f, o->status - 0.05f);
            o->capture = 0.0f;
        } else {
            int occ = force[0] > 0 ? 0 : (force[1] > 0 ? 1 : -1);
            if (occ >= 0 && occ != o->owner) {
                o->capture += 1.0f;
                if (o->capture >= 60.0f) {
                    o->owner = (uint8_t)occ; o->capture = 0.0f; o->status *= 0.7f; o->supply *= 0.3f; o->garrison = 5.0f;
                    if (o->type == VO_SAM) o->status = 0.0f;                     /* the battery is lost with the site */
                    logf_(c, occ, "%s captured %s", SIDE[occ], o->name);
                }
            } else o->capture = 0.0f;
        }
    }
}

/* ------------------------------------------------------------------ air war (ATM + flights) */
static void sqn_return(ViperCampaign* c, VcSquadron* s, int n) {
    for (int k = 0; k < VC_TURNS; k++) if (s->turn_n[k] == 0) { s->turn_n[k] = (int16_t)n; s->turn_at[k] = c->time + TURNAROUND_MIN; return; }
    s->ready = (int16_t)(s->ready + n);                                          /* table full: back at once */
}

static int new_flight(ViperCampaign* c, int side, int mission, int want, float tx, float ty, float tot, int tobj, int tbn) {
    /* fighters for CAP / sweep / escort, multirole for SEAD / strike / CAS; base must be operational */
    int pick = -1, best = 0;
    for (int k = 0; k < c->n_sqn; k++) {
        VcSquadron* s = &c->sqn[k];
        if (s->side != side || c->obj[s->base].owner != side || c->obj[s->base].status < 40.0f) continue;
        int fits = (mission >= VM_SEAD) == (s->multirole != 0) || (mission <= VM_ESCORT && s->multirole && s->ready > 6);
        if (fits && s->ready >= 2 && s->ready > best) { best = s->ready; pick = k; }
    }
    if (pick < 0) return -1;
    for (int f = 0; f < VC_MAX_FLIGHT; f++) {
        VcFlight* fl = &c->flight[f];
        if (fl->active) continue;
        VcSquadron* s = &c->sqn[pick];
        int n = want < s->ready ? want : s->ready;
        memset(fl, 0, sizeof(*fl));
        fl->active = 1; fl->side = (uint8_t)side; fl->sqn = (uint8_t)pick; fl->mission = (uint8_t)mission; fl->state = VF_ENROUTE;
        fl->aircraft = fl->start_aircraft = (int16_t)n; s->ready = (int16_t)(s->ready - n);
        fl->x = c->obj[s->base].x; fl->y = c->obj[s->base].y; fl->tx = tx; fl->ty = ty; fl->tot = tot; fl->fuel = 150.0f;
        fl->target_obj = (int16_t)tobj; fl->target_bn = (int16_t)tbn;
        fl->aam = (int16_t)(n * (mission <= VM_ESCORT ? 6 : 2));
        fl->harm = (int16_t)(mission == VM_SEAD ? n * 2 : 0);
        fl->bombs = (int16_t)(mission == VM_STRIKE || mission == VM_CAS ? n * 4 : 0);
        c->sorties[side] += n;
        return f;
    }
    return -1;
}

static float transit_min(const ViperCampaign* c, int side, int multirole, float tx, float ty) {
    float best = 1e9f;
    for (int k = 0; k < c->n_sqn; k++) {
        const VcSquadron* s = &c->sqn[k];
        if (s->side != side || (s->multirole != 0) != (multirole != 0)) continue;
        float d = dist(c->obj[s->base].x, c->obj[s->base].y, tx, ty) / FLIGHT_KM_PER_MIN;
        if (d < best) best = d;
    }
    return best < 1e8f ? best : 15.0f;
}

static int sam_threat(const ViperCampaign* c, int side, float x, float y, int exclude) {
    for (int i = 0; i < c->n_obj; i++) {
        const VcObjective* o = &c->obj[i];
        if (i != exclude && o->type == VO_SAM && o->owner != side && o->status > 30.0f && dist(o->x, o->y, x, y) < SAM_RANGE_KM + 5.0f) return 1;
    }
    return 0;
}

static int target_busy(const ViperCampaign* c, int side, int tobj, int tbn) {
    for (int p = 0; p < VC_MAX_PKG; p++) if (c->pkg[p].active && c->pkg[p].side == side && ((tobj >= 0 && c->pkg[p].target_obj == tobj) || (tbn >= 0 && c->pkg[p].target_bn == tbn))) return 1;
    return 0;
}

static int frag(ViperCampaign* c, int side, int tobj, int tbn) {
    if (target_busy(c, side, tobj, tbn)) return -1;
    int p = -1;
    for (int k = 0; k < VC_MAX_PKG; k++) if (!c->pkg[k].active) { p = k; break; }
    if (p < 0) return -1;
    float tx, ty; int primary;
    if (tbn >= 0) { const VcBattalion* b = &c->bn[tbn]; tx = c->obj[b->node].x; ty = c->obj[b->node].y; primary = VM_CAS; }
    else { tx = c->obj[tobj].x; ty = c->obj[tobj].y; primary = c->obj[tobj].type == VO_SAM ? VM_SEAD : VM_STRIKE; }
    float tot = c->time + transit_min(c, side, 1, tx, ty) + 5.0f;
    VcPackage* k = &c->pkg[p];
    memset(k, 0, sizeof(*k)); k->side = (uint8_t)side; k->target_obj = (int16_t)tobj; k->target_bn = (int16_t)tbn; k->tot = tot;
    for (int i = 0; i < 4; i++) k->flight[i] = -1;
    int n = 0;
    int f = new_flight(c, side, primary, primary == VM_CAS ? 2 : (primary == VM_SEAD ? 2 : 4), tx, ty, tot, tobj, tbn);
    if (f < 0) return -1;
    k->flight[n++] = (int8_t)f;
    if (primary != VM_SEAD && sam_threat(c, side, tx, ty, -1)) {                 /* SEAD escort, on station a minute early */
        int g = new_flight(c, side, VM_SEAD, 2, tx, ty, tot - 1.0f, tobj, -1);
        if (g >= 0) k->flight[n++] = (int8_t)g;
    }
    int bandits = 0;
    for (int i = 0; i < VC_MAX_FLIGHT; i++) bandits += c->flight[i].active && c->flight[i].side != side && c->flight[i].mission <= VM_ESCORT;
    if (bandits) { int g = new_flight(c, side, VM_ESCORT, 2, tx, ty, tot, tobj, tbn); if (g >= 0) k->flight[n++] = (int8_t)g; }
    for (int i = 0; i < n; i++) c->flight[(int)k->flight[i]].pkg = (uint8_t)p;
    k->active = 1;
    logf_(c, side, "%s package %d: %s on %s, %d flight%s, TOT %.0f", SIDE[side], p, viper_campaign_mission_name(primary),
          tbn >= 0 ? c->bn[tbn].name : c->obj[tobj].name, n, n > 1 ? "s" : "", tot);
    return p;
}

int viper_campaign_frag(ViperCampaign* c, int side, int tobj, int tbn) {
    if (side < 0 || side > 1) return -1;
    if (tobj >= 0 && (tobj >= c->n_obj || c->obj[tobj].owner == side)) return -1;
    if (tbn >= 0 && (tbn >= c->n_bn || !c->bn[tbn].alive || c->bn[tbn].side == side)) return -1;
    if ((tobj < 0) == (tbn < 0)) return -1;
    return frag(c, side, tobj, tbn);
}

static void atm(ViperCampaign* c, int side) {
    /* defensive counter-air: keep one CAP up over the most valuable threatened own area */
    int caps = 0;
    for (int i = 0; i < VC_MAX_FLIGHT; i++) caps += c->flight[i].active && c->flight[i].side == side && c->flight[i].mission == VM_CAP && c->flight[i].state != VF_RTB;
    if (caps < 2) {
        int best = -1; float bs = -1.0f;
        for (int i = 0; i < c->n_obj; i++) {
            const VcObjective* o = &c->obj[i];
            if (o->owner != side) continue;
            float threat = 0.0f;
            for (int f = 0; f < VC_MAX_FLIGHT; f++) if (c->flight[f].active && c->flight[f].side != side && c->flight[f].state != VF_RTB && dist(c->flight[f].tx, c->flight[f].ty, o->x, o->y) < 30.0f) threat += 1.0f;
            float sc = o->value * (1.0f + 2.0f * threat) * (o->type == VO_FRONT ? 0.5f : 1.0f) + rndf(c, 0, 1);
            if (sc > bs) { bs = sc; best = i; }
        }
        if (best >= 0) {
            int f = new_flight(c, side, VM_CAP, 2, c->obj[best].x, c->obj[best].y + (side == VC_BLUE ? 8.0f : -8.0f), c->time, best, -1);
            if (f >= 0) logf_(c, side, "%s CAP up over %s", SIDE[side], c->obj[best].name);
        }
    }
    /* offensive: score every enemy objective and battalion, frag the best one this cycle */
    int bo = -1, bb = -1; float bs = 0.0f;
    float fx = 75.0f, fy = side == VC_BLUE ? 68.0f : 82.0f;                       /* own front line */
    for (int i = 0; i < c->n_obj; i++) {
        const VcObjective* o = &c->obj[i];
        if (o->owner == side || o->status < 25.0f || target_busy(c, side, i, -1)) continue;
        float base;
        switch (o->type) {
        case VO_SAM: base = 6.0f; break;
        case VO_BRIDGE: {                                                          /* worth it when it feeds enemy units forward */
            int feeds = 0;
            for (int k = 0; k < c->n_bn; k++) if (c->bn[k].alive && c->bn[k].side != side && viper_campaign_neighbor(c, c->bn[k].node, i) >= 0) feeds++;
            base = 3.0f + 2.0f * feeds; break; }
        case VO_FACTORY: case VO_POWER: base = 4.5f; break;
        case VO_DEPOT: base = 3.5f; break;
        case VO_AIRBASE: base = 3.0f; break;
        case VO_RADAR: base = 2.5f; break;
        default: base = 0.0f;
        }
        if (base <= 0.0f) continue;
        float sc = base * (0.2f + c->pak_weight[side][o->pak]) * o->status / 100.0f / (1.0f + dist(o->x, o->y, fx, fy) / 90.0f) * rndf(c, 0.8f, 1.2f);
        if (o->type != VO_SAM && sam_threat(c, side, o->x, o->y, -1)) sc *= 0.7f;
        if (sc > bs) { bs = sc; bo = i; bb = -1; }
    }
    for (int k = 0; k < c->n_bn; k++) {
        const VcBattalion* b = &c->bn[k];
        if (!b->alive || b->side == side || target_busy(c, side, -1, k)) continue;
        int near = 0;
        for (int j = 0; j < c->n_bn; j++) if (c->bn[j].alive && c->bn[j].side == side && (c->bn[j].node == b->node || viper_campaign_neighbor(c, c->bn[j].node, b->node) >= 0)) near = 1;
        if (!near) continue;
        const VcObjective* o = &c->obj[b->node];
        float sc = 5.5f * b->strength / 100.0f * (0.2f + c->pak_weight[side][o->pak]) * rndf(c, 0.8f, 1.2f);
        if (sc > bs) { bs = sc; bb = k; bo = -1; }
    }
    if (bo >= 0 || bb >= 0) frag(c, side, bo, bb);
}

static void lose(ViperCampaign* c, VcFlight* f, int n, const char* why) {
    if (n > f->aircraft) n = f->aircraft;
    if (n <= 0) return;
    if (strcmp(why, "air combat")) c->lost_to_sam[f->side] += n;
    f->aircraft = (int16_t)(f->aircraft - n); f->losses = (int16_t)(f->losses + n);
    c->sqn[f->sqn].aircraft = (int16_t)(c->sqn[f->sqn].aircraft - n);
    c->aircraft_lost[f->side] += n;
    logf_(c, f->side, "%s %s %s lost %d aircraft (%s)", SIDE[f->side], c->sqn[f->sqn].name, viper_campaign_mission_name(f->mission), n, why);
}

static int fighter_rating_x100(int mission) { return mission <= VM_ESCORT ? 100 : (mission == VM_SEAD ? 60 : 35); }

static void air_minute(ViperCampaign* c) {
    /* 1. movement and fuel */
    for (int i = 0; i < VC_MAX_FLIGHT; i++) {
        VcFlight* f = &c->flight[i];
        if (!f->active) continue;
        f->fuel -= 1.0f;
        float gx = f->tx, gy = f->ty;
        if (f->state == VF_RTB) { const VcObjective* b = &c->obj[c->sqn[f->sqn].base]; gx = b->x; gy = b->y; }
        float d = dist(f->x, f->y, gx, gy);
        if (f->state == VF_ENROUTE) {
            float eta = d / FLIGHT_KM_PER_MIN;
            if (c->time + eta < f->tot - 1.0f && f->mission != VM_CAP) { f->state = VF_HOLD; }
        }
        if (f->state == VF_HOLD && c->time + d / FLIGHT_KM_PER_MIN >= f->tot - 1.0f) f->state = VF_ENROUTE;
        if (f->state == VF_ENROUTE || f->state == VF_RTB) {
            float step = fminf(FLIGHT_KM_PER_MIN, d);
            if (d > 1e-3f) { f->x += (gx - f->x) / d * step; f->y += (gy - f->y) / d * step; }
            if (d <= FLIGHT_KM_PER_MIN) {
                if (f->state == VF_RTB) {                                        /* landed: the airframes turn around */
                    VcSquadron* s = &c->sqn[f->sqn];
                    if (f->aircraft > 0) sqn_return(c, s, f->aircraft);
                    f->active = 0; continue;
                }
                f->state = VF_STATION; f->station_until = c->time + (f->mission <= VM_ESCORT ? (f->mission == VM_CAP ? 45.0f : STATION_MIN) : 6.0f);
            }
        }
        if (f->state != VF_RTB && (f->fuel < 35.0f || f->aircraft <= 0 || (f->state == VF_STATION && c->time >= f->station_until))) f->state = VF_RTB;
        if (f->aircraft <= 0) { f->active = 0; continue; }
    }
    /* 2. SAMs fire at enemy flights inside their envelope (much less when suppressed) */
    for (int s = 0; s < c->n_obj; s++) {
        VcObjective* o = &c->obj[s];
        if (o->type != VO_SAM || o->status < 30.0f) continue;
        float pk = 0.006f * o->status / 100.0f * (c->time < o->suppressed_until ? 0.15f : 1.0f);
        for (int i = 0; i < VC_MAX_FLIGHT; i++) {
            VcFlight* f = &c->flight[i];
            if (!f->active || f->side == o->owner || dist(f->x, f->y, o->x, o->y) > SAM_RANGE_KM) continue;
            int n = 0;
            for (int a = 0; a < f->aircraft; a++) n += rndf(c, 0, 1) < pk;
            if (n) lose(c, f, n, o->name);
        }
    }
    /* 3. air combat: each pair of opposing flights within range trades shots; escorts and CAP engage first */
    for (int i = 0; i < VC_MAX_FLIGHT; i++) {
        VcFlight* a = &c->flight[i];
        if (!a->active || a->aircraft <= 0 || a->mission > VM_ESCORT || a->aam <= 0) continue;   /* fighters hunt */
        int victim = -1; float vd = AIR_ENGAGE_KM;
        for (int j = 0; j < VC_MAX_FLIGHT; j++) {
            VcFlight* b = &c->flight[j];
            if (!b->active || b->aircraft <= 0 || b->side == a->side) continue;
            float d = dist(a->x, a->y, b->x, b->y) - (b->mission <= VM_ESCORT ? 5.0f : 0.0f);       /* fighters first */
            if (d < vd) { vd = d; victim = j; }
        }
        if (victim < 0 || ((int)c->time + i) % 3) continue;                     /* a volley every 3 minutes */
        VcFlight* b = &c->flight[victim];
        int ka = 0, kb = 0;
        for (int k = 0; k < a->aircraft && a->aam > 0; k++) { a->aam--; ka += rndf(c, 0, 1) < 0.10f * fighter_rating_x100(a->mission) / 100.0f; }
        if (b->aam > 0) for (int k = 0; k < b->aircraft && b->aam > 0; k++) { b->aam--; kb += rndf(c, 0, 1) < 0.10f * fighter_rating_x100(b->mission) / 100.0f; }
        if (ka) { a->kills = (int16_t)(a->kills + ka); c->kills_air[a->side] += ka < b->aircraft ? ka : b->aircraft; lose(c, b, ka, "air combat"); }
        if (kb) { b->kills = (int16_t)(b->kills + kb); c->kills_air[b->side] += kb < a->aircraft ? kb : a->aircraft; lose(c, a, kb, "air combat"); }
        if (b->mission > VM_ESCORT && b->state != VF_RTB && b->aircraft > 0 && rndf(c, 0, 1) < 0.3f) b->state = VF_RTB;   /* jettison and run */
    }
    /* 4. weapons on target */
    for (int i = 0; i < VC_MAX_FLIGHT; i++) {
        VcFlight* f = &c->flight[i];
        if (!f->active || f->state != VF_STATION || f->aircraft <= 0) continue;
        if (f->mission == VM_SEAD && f->harm > 0) {
            for (int s = 0; s < c->n_obj; s++) {
                VcObjective* o = &c->obj[s];
                if (o->type != VO_SAM || o->owner == f->side || o->status < 30.0f || dist(o->x, o->y, f->x, f->y) > 45.0f) continue;
                o->suppressed_until = c->time + 8.0f;
                int shots = f->harm < 2 ? f->harm : 2; f->harm = (int16_t)(f->harm - shots);
                for (int k = 0; k < shots; k++) if (rndf(c, 0, 1) < 0.55f) o->status = fmaxf(0.0f, o->status - 35.0f);
                logf_(c, f->side, "%s SEAD: %d HARM at %s (%.0f%%)", SIDE[f->side], shots, o->name, o->status);
                break;
            }
            if (f->harm <= 0 && c->time > f->tot + 3.0f) f->state = VF_RTB;
        }
        if ((f->mission == VM_STRIKE || f->mission == VM_CAS) && f->bombs > 0 && c->time >= f->tot - 0.5f) {
            float dmg = 0.0f;
            for (int a = 0; a < f->aircraft; a++) dmg += 12.0f * rndf(c, 0.5f, 1.3f);
            f->bombs = 0; f->state = VF_RTB;
            if (f->mission == VM_CAS && f->target_bn >= 0) {
                VcBattalion* b = &c->bn[f->target_bn];
                if (b->alive && dist(c->obj[b->node].x, c->obj[b->node].y, f->x, f->y) < 15.0f) {
                    b->strength -= dmg * 0.7f;
                    logf_(c, f->side, "%s CAS hit %s (%.0f%%)", SIDE[f->side], b->name, fmaxf(b->strength, 0.0f));
                    if (b->strength <= 5.0f) { b->alive = 0; logf_(c, b->side, "%s destroyed from the air", b->name); }
                }
            } else if (f->target_obj >= 0) {
                VcObjective* o = &c->obj[f->target_obj];
                if (o->owner != f->side) {
                    o->status = fmaxf(0.0f, o->status - dmg);
                    o->supply *= 0.6f;
                    logf_(c, f->side, "%s strike on %s: %.0f%% left", SIDE[f->side], o->name, o->status);
                    if (o->type == VO_BRIDGE && o->status < 40.0f) logf_(c, f->side, "%s is down: the river crossing is cut", o->name);
                }
            }
        }
    }
    /* 5. packages end when none of their flights is outbound any more */
    for (int p = 0; p < VC_MAX_PKG; p++) {
        VcPackage* k = &c->pkg[p];
        if (!k->active) continue;
        int live = 0;
        for (int i = 0; i < 4; i++) if (k->flight[i] >= 0 && c->flight[(int)k->flight[i]].active && c->flight[(int)k->flight[i]].state != VF_RTB) live = 1;
        if (!live) k->active = 0;
    }
}

static void squadrons_minute(ViperCampaign* c) {
    for (int k = 0; k < c->n_sqn; k++) {
        VcSquadron* s = &c->sqn[k];
        for (int t = 0; t < VC_TURNS; t++) if (s->turn_n[t] && c->time >= s->turn_at[t]) { s->ready = (int16_t)(s->ready + s->turn_n[t]); s->turn_n[t] = 0; }
        VcObjective* base = &c->obj[s->base];
        if (base->owner != s->side) {                                                 /* base overrun: aircraft on the ground are lost */
            if (s->ready > 0) { c->aircraft_lost[s->side] += s->ready; s->aircraft = (int16_t)(s->aircraft - s->ready); s->ready = 0; }
            for (int t = 0; t < VC_TURNS; t++) if (s->turn_n[t]) { c->aircraft_lost[s->side] += s->turn_n[t]; s->aircraft = (int16_t)(s->aircraft - s->turn_n[t]); s->turn_n[t] = 0; }
            continue;
        }
        /* replacements: one airframe per 6 supplied hours, paid from the airbase's stock */
        if (base->supply > 40.0f && base->status > 50.0f && s->aircraft < 16) {
            s->buy_clock += 1.0f;
            if (s->buy_clock >= 360.0f) { s->buy_clock = 0.0f; s->aircraft++; s->ready++; base->supply -= 25.0f; }
        }
    }
}

static void check_victory(ViperCampaign* c) {
    if (c->winner >= 0) return;
    for (int s = 0; s < 2; s++) {
        int capital_lost = 0, army = 0, industry = 0;
        for (int i = 0; i < c->n_obj; i++) {
            const VcObjective* o = &c->obj[i];
            if (o->capital && o->type == VO_CITY && o->name[0] == (s ? 'R' : 'B') && o->owner != s) capital_lost = 1;
            if (o->owner == s && o->type == VO_FACTORY && o->status > 20.0f) industry = 1;
        }
        for (int k = 0; k < c->n_bn; k++) army += c->bn[k].alive && c->bn[k].side == s && c->bn[k].strength > 15.0f;
        if (capital_lost || (!army && !industry)) {
            c->winner = 1 - s;
            logf_(c, 1 - s, "%s WINS the war on day %.1f (%s)", SIDE[1 - s], c->time / 1440.0f, capital_lost ? "capital taken" : "army and industry destroyed");
        }
    }
}

void viper_campaign_step(ViperCampaign* c, float minutes) {
    int ticks = (int)(minutes + 0.5f);
    for (int t = 0; t < ticks; t++) {
        int m = (int)c->time;
        if (m % 60 == 0) logistics_hour(c);
        if (m % 5 == 0) gtm(c);
        if (m % 10 == 0) { atm(c, VC_BLUE); atm(c, VC_RED); }
        ground_minute(c);
        air_minute(c);
        squadrons_minute(c);
        check_victory(c);
        c->time += 1.0f;
    }
}

int viper_campaign_flights_near(const ViperCampaign* c, float x, float y, float r, int* out, int max_out) {
    int n = 0;
    for (int i = 0; i < VC_MAX_FLIGHT && n < max_out; i++) if (c->flight[i].active && dist(c->flight[i].x, c->flight[i].y, x, y) <= r) out[n++] = i;
    return n;
}

int viper_campaign_audit(const ViperCampaign* c) {
    int bad = 0;
    for (int k = 0; k < c->n_sqn; k++) {
        const VcSquadron* s = &c->sqn[k];
        int n = s->ready;
        for (int t = 0; t < VC_TURNS; t++) n += s->turn_n[t];
        for (int i = 0; i < VC_MAX_FLIGHT; i++) if (c->flight[i].active && c->flight[i].sqn == k) n += c->flight[i].aircraft;
        if (n != s->aircraft || s->ready < 0 || s->aircraft < 0) bad++;
    }
    return bad;
}

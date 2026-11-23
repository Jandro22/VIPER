/* viper_traffic.c - runway geometry, traffic pattern, scripted traffic aircraft, ATC state machine. */
#include <math.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"

#define PATTERN_ALT 450.0f

void viper_airfield_init(Airfield* a, int left) {
    a->threshold = v3(0, 0, 0);
    a->heading = 0.0f; a->length = 2700.0f; a->width = 45.0f; a->left_pattern = (uint8_t)left;
    float s = left ? -1.0f : 1.0f;                       /* pattern side (west of a north runway when left) */
    /* upwind, crosswind, downwind, base, final-start (NED, z = -alt) */
    a->pattern[0] = v3(3500, 0, -PATTERN_ALT);
    a->pattern[1] = v3(3500, 2200 * s, -PATTERN_ALT);
    a->pattern[2] = v3(-4500, 2200 * s, -PATTERN_ALT);
    a->pattern[3] = v3(-4500, 0, -PATTERN_ALT);
    a->pattern[4] = v3(-4500, 0, -PATTERN_ALT);
}

void viper_runway_frame(const Airfield* a, Vec3 p, float* along, float* cross, float* h) {
    float c = cosf(a->heading), s = sinf(a->heading);
    float dx = p.x - a->threshold.x, dy = p.y - a->threshold.y;
    *along = dx * c + dy * s; *cross = -dx * s + dy * c; *h = -(p.z - a->threshold.z);
}

void viper_traffic_spawn(ViperEnv* e, int n) {
    if (n > VIPER_MAX_TRAFFIC) n = VIPER_MAX_TRAFFIC;
    e->n_traffic = (uint8_t)n;
    for (int i = 0; i < VIPER_MAX_TRAFFIC; i++) e->traffic[i].active = 0;
    int dir_ccw = e->runway.left_pattern ? 1 : 0; (void)dir_ccw;
    for (int i = 0; i < n; i++) {
        TrafficPlane* t = &e->traffic[i];
        int wp = (int)(viper_rnd(e) % 4);
        Vec3 a = e->runway.pattern[wp], b = e->runway.pattern[(wp + 1) & 3];
        float u = viper_rndf(e, 0.1f, 0.9f);
        t->rb.pos = v3(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, -(PATTERN_ALT + viper_rndf(e, -40.0f, 40.0f)));
        float sp = viper_rndf(e, 85.0f, 115.0f);
        Vec3 d = v3sub(b, a); float L = sqrtf(d.x * d.x + d.y * d.y) + 1e-3f;
        t->rb.vel = v3(d.x / L * sp, d.y / L * sp, 0);
        t->wp = (int8_t)((wp + 1) & 3);
        t->active = 1;
    }
}

/* kinematic traffic: fly toward next pattern waypoint with a 3 deg/s turn limit */
void viper_traffic_step(ViperEnv* e, float dt) {
    for (int i = 0; i < e->n_traffic; i++) {
        TrafficPlane* t = &e->traffic[i];
        if (!t->active) continue;
        Vec3 w = e->runway.pattern[t->wp & 3];
        float dx = w.x - t->rb.pos.x, dy = w.y - t->rb.pos.y;
        if (dx * dx + dy * dy < 400.0f * 400.0f) t->wp = (int8_t)((t->wp + 1) & 3);
        float sp = sqrtf(t->rb.vel.x * t->rb.vel.x + t->rb.vel.y * t->rb.vel.y);
        float hdg = atan2f(t->rb.vel.y, t->rb.vel.x);
        float want = atan2f(dy, dx), d = want - hdg;
        while (d > 3.14159f) d -= 6.28318f; while (d < -3.14159f) d += 6.28318f;
        hdg += vclampf(d, -0.0524f * dt, 0.0524f * dt);
        t->rb.vel = v3(sp * cosf(hdg), sp * sinf(hdg), 0);
        t->rb.pos = v3add(t->rb.pos, v3scale(t->rb.vel, dt));
    }
}

/* ATC clearance state machine for agent jets in traffic operations */
void viper_atc_update(ViperEnv* e, int i) {
    AgentState* a = &e->agent[i];
    const JetState* j = &e->jets[i];
    float al, cr, h; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &h);
    switch (a->atc) {
    case ATC_HOLD_SHORT:
        a->hold_timer -= VIPER_AI_DT;
        if (a->hold_timer <= 0.0f) a->atc = ATC_CLEARED_TAKEOFF;
        break;
    case ATC_CLEARED_TAKEOFF:
        if (!j->wow && j->agl > 30.0f) a->atc = ATC_CLIMB_DEPARTURE;
        break;
    case ATC_CLIMB_DEPARTURE:
        if (j->agl > 400.0f && fabsf(al) > 3000.0f) a->atc = ATC_FREE_AIRSPACE;
        break;
    case ATC_CLEARED_LAND:
        /* go-around if traffic sits on short final close to the threshold or on the runway */
        for (int k = 0; k < e->n_traffic; k++) {
            float ta, tc, th; viper_runway_frame(&e->runway, e->traffic[k].rb.pos, &ta, &tc, &th);
            if (e->traffic[k].active && th < 120.0f && fabsf(tc) < 200.0f && ta > -1500.0f && ta < 2700.0f &&
                al < ta && h < 150.0f && !j->wow) { a->atc = ATC_GO_AROUND; break; }
        }
        break;
    case ATC_GO_AROUND:
        if (h > 300.0f) a->atc = ATC_PATTERN_ENTRY;
        break;
    case ATC_PATTERN_ENTRY:
        if (al < -3500.0f && h < 700.0f) a->atc = ATC_CLEARED_LAND;
        break;
    default: break;
    }
}

int viper_separation_check(const ViperEnv* e, int jet) {
    const JetState* j = &e->jets[jet];
    int worst = 0;
    for (int k = 0; k < e->n_traffic; k++) {
        const TrafficPlane* t = &e->traffic[k];
        if (!t->active) continue;
        float dx = t->rb.pos.x - j->rb.pos.x, dy = t->rb.pos.y - j->rb.pos.y, dz = fabsf(t->rb.pos.z - j->rb.pos.z);
        float dh = sqrtf(dx * dx + dy * dy);
        if (dh < 60.0f && dz < 30.0f) return 2;
        if (dh < 300.0f && dz < 100.0f) worst = 1;
    }
    return worst;
}

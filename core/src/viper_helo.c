/* viper_helo.c - see viper_helo.h and docs/PHYSICS_SOURCES.md. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_rf.h"
#include "viper_vmap.h"
#include "viper_helo.h"

#define HELO_PI        3.14159265f
#define HELO_RHO0      1.225f
#define HELO_CT_MAX    0.15f          /* blade stall: largest thrust coefficient over solidity */
#define HELO_INDUCED_K 1.15f          /* induced power over ideal momentum power */
#define HELO_FOREST_M  15.0f
#define HELO_TOWN_M    8.0f

void viper_helo_params_default(ViperHeloParams* p) {
    memset(p, 0, sizeof(*p));
    p->mass = 5000.0f; p->ixx = 6000.0f; p->iyy = 24000.0f; p->izz = 22000.0f;
    p->radius = 6.6f; p->tip_speed = 220.0f; p->solidity = 0.09f; p->lift_slope = 5.7f; p->cd0 = 0.010f; p->blades = 4;
    p->hub_height = 1.9f; p->hub_stiffness = 80000.0f;
    p->flap_max = 0.20f; p->flap_tau = 0.08f; p->flap_damp = 0.06f;
    p->tail_arm = 8.0f; p->tail_height = 0.4f; p->tail_max = 8000.0f; p->tail_damp = 350.0f;
    p->drag_x = 2.0f; p->drag_y = 9.0f; p->drag_z = 7.0f; p->stabilizer = 1.5f;
    p->damp_p = 3000.0f; p->damp_q = 9000.0f; p->damp_r = 6000.0f;
    p->power_max = 2.0e6f; p->collective_max = 0.35f; p->gear_height = 1.8f; p->ring_loss = 0.3f;
    p->rcs_nose = 3.0f; p->rcs_beam = 8.0f; p->rcs_tail = 3.0f; p->rcs_flash = 0.8f;
}

static float wrap_pi(float a) {
    while (a > HELO_PI) a -= 2.0f * HELO_PI;
    while (a < -HELO_PI) a += 2.0f * HELO_PI;
    return a;
}

static float air_density(const ViperWorld* w, float alt) {
    float rho; viper_atmosphere(alt, &rho, 0, 0, 0);
    return rho * (w->preset.density_mult > 0.0f ? w->preset.density_mult : 1.0f);
}

float viper_helo_canopy(const ViperWorld* w, float x, float y) {
    if (w->terrain_id != VIPER_TERRAIN_REAL) return 0.0f;
    const ViperRealTerrain* m = viper_real_terrain();
    if (!m || !m->surface) return 0.0f;
    const int i = (int)floorf((x - m->x0) / m->cell + 0.5f), j = (int)floorf((y - m->y0) / m->cell + 0.5f);
    if (i < 0 || j < 0 || i >= m->n || j >= m->n) return 0.0f;
    const int cls = m->surface[(size_t)i * m->n + j] & 15;
    return cls == VMAP_FOREST ? HELO_FOREST_M : (cls == VMAP_URBAN ? HELO_TOWN_M : 0.0f);
}

float viper_helo_agl(const ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w) {
    return -h->rb.pos.z - p->gear_height - viper_ground_height(w, h->rb.pos.x, h->rb.pos.y);
}

void viper_helo_reset(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, Vec3 pos, float heading, float speed) {
    memset(h, 0, sizeof(*h));
    h->rb.pos = pos; h->rb.q = qfrom_euler(0.0f, 0.0f, heading);
    h->rb.vel = v3(speed * cosf(heading), speed * sinf(heading), 0.0f);
    const float rho = air_density(w, -pos.z), A = HELO_PI * p->radius * p->radius, T = p->mass * VIPER_G0;
    const float vh = sqrtf(T / (2.0f * rho * A));
    h->inflow = vh * vh / sqrtf(speed * speed + vh * vh);
    h->thrust = T;
    const float mu = speed / p->tip_speed, ct = T / (rho * A * p->tip_speed * p->tip_speed);
    h->collective = vclampf(3.0f / (1.0f + 1.5f * mu * mu) * (2.0f * ct / (p->solidity * p->lift_slope) + 0.5f * h->inflow / p->tip_speed),
                            0.0f, p->collective_max);
    h->power = HELO_INDUCED_K * T * h->inflow + p->solidity * p->cd0 / 8.0f * rho * A * powf(p->tip_speed, 3.0f);
    h->pedal = vclampf(h->power / (p->tip_speed / p->radius) / (p->tail_arm * p->tail_max), -1.0f, 1.0f);
}

/* the inner loop: velocity -> attitude -> body rate -> controls */
static void helo_sas(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, const ViperHeloCmd* c, float dt) {
    float roll, pitch, yaw; qto_euler(h->rb.q, &roll, &pitch, &yaw);
    const Vec3 v = h->rb.vel;
    const float u = v.x * cosf(yaw) + v.y * sinf(yaw), s = -v.x * sinf(yaw) + v.y * cosf(yaw), climb = -v.z;
    const float eu = vclampf(c->forward, -15.0f, 75.0f) - u, es = vclampf(c->right, -15.0f, 15.0f) - s;
    const float ec = vclampf(c->climb, -8.0f, 12.0f) - climb;
    if (fabsf(eu) < 3.0f) h->i_fwd = vclampf(h->i_fwd + 0.12f * eu * dt, -4.0f, 4.0f);   /* trim only near the speed: no wind-up */
    if (fabsf(es) < 3.0f) h->i_right = vclampf(h->i_right + 0.12f * es * dt, -3.0f, 3.0f);
    h->i_climb = vclampf(h->i_climb + 0.8f * vclampf(ec, -4.0f, 4.0f) * dt, -4.0f, 4.0f);
    const float ax = vclampf(0.55f * eu, -3.5f, 3.5f) + h->i_fwd, ay = vclampf(0.55f * es, -3.0f, 3.0f) + h->i_right;
    const float pitch_des = vclampf(-atan2f(ax, VIPER_G0), -0.42f, 0.42f);           /* nose down to speed up */
    const float roll_des = vclampf(atan2f(ay * cosf(pitch), VIPER_G0), -0.50f, 0.50f);
    const float rolld = 2.5f * (roll_des - roll), pitchd = 2.0f * (pitch_des - pitch);
    const float yawd = vclampf(1.2f * wrap_pi(c->heading - yaw), -0.6f, 0.6f);
    const float p_des = rolld - yawd * sinf(pitch);
    const float q_des = pitchd * cosf(roll) + yawd * cosf(pitch) * sinf(roll);
    const float r_des = -pitchd * sinf(roll) + yawd * cosf(pitch) * cosf(roll);
    const Vec3 om = h->rb.omega;
    h->i_p = vclampf(h->i_p + 1.0f * (p_des - om.x) * dt, -0.5f, 0.5f);
    h->i_q = vclampf(h->i_q + 2.0f * (q_des - om.y) * dt, -0.7f, 0.7f);
    h->i_r = vclampf(h->i_r + 1.0f * (r_des - om.z) * dt, -0.4f, 0.4f);
    h->lat = vclampf(1.0f * (p_des - om.x) + h->i_p, -1.0f, 1.0f);
    h->lon = vclampf(-(2.5f * (q_des - om.y) + h->i_q), -1.0f, 1.0f);                  /* forward stick pitches the nose down */
    const float torque = h->power / (p->tip_speed / p->radius);
    h->pedal = vclampf(torque / (p->tail_arm * p->tail_max) - (1.2f * (r_des - om.z) + h->i_r), -1.0f, 1.0f);
    /* collective: the blade-element thrust formula turned round for the thrust the climb error asks for */
    const float rho = air_density(w, -h->rb.pos.z), A = HELO_PI * p->radius * p->radius;
    const float want = p->mass * (VIPER_G0 + vclampf(1.4f * ec, -5.0f, 6.0f) + h->i_climb) / fmaxf(cosf(roll) * cosf(pitch), 0.6f);
    const Vec3 up = qrot(h->rb.q, v3(0.0f, 0.0f, -1.0f)), va = v3sub(v, w->wind_ned);
    const float vc = v3dot(va, up), vp2 = fmaxf(v3dot(va, va) - vc * vc, 0.0f), mu2 = vp2 / (p->tip_speed * p->tip_speed);
    const float ct = want / (rho * A * p->tip_speed * p->tip_speed), lambda = (vc + h->inflow) / p->tip_speed;
    h->collective = vclampf(3.0f / (1.0f + 1.5f * mu2) * (2.0f * ct / (p->solidity * p->lift_slope) + 0.5f * lambda), 0.0f,
                            p->collective_max);
}

static void helo_substep(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, float dt) {
    ViperRB* b = &h->rb;
    const float rho = air_density(w, -b->pos.z), A = HELO_PI * p->radius * p->radius, Om = p->tip_speed / p->radius;
    const Vec3 va = v3sub(b->vel, w->wind_ned), ub = qrot_inv(b->q, va);
    /* disc normal, body axes: up, tilted forward by a1 and right by b1 */
    Vec3 n = v3(sinf(h->a1), sinf(h->b1) * cosf(h->a1), -cosf(h->a1) * cosf(h->b1));
    n = v3scale(n, 1.0f / v3len(n));
    const float vc = v3dot(ub, n), vp = sqrtf(fmaxf(v3dot(ub, ub) - vc * vc, 0.0f));
    const float vh = sqrtf(fmaxf(h->thrust, 0.05f * p->mass * VIPER_G0) / (2.0f * rho * A));
    /* momentum theory for the induced velocity, lagged; its descent branch is held at half the hover value */
    const float through = fmaxf(vc, -0.5f * vh) + h->inflow;
    float target = fmaxf(h->thrust, 0.0f) / (2.0f * rho * A * fmaxf(sqrtf(vp * vp + through * through), 1.0f));
    /* ground effect (Cheeseman and Bennett): near the ground the same thrust needs less induced velocity, so less power;
     * it fades with forward speed */
    const float zhub = -b->pos.z + p->hub_height - viper_ground_height(w, b->pos.x, b->pos.y);
    if (zhub < 2.0f * p->radius) {
        const float k = p->radius / (4.0f * fmaxf(zhub, 0.5f * p->radius)), f = vp / fmaxf(h->inflow, 1.0f);
        const float gain = vclampf(1.0f / (1.0f - k * k / (1.0f + f * f)), 1.0f, 1.3f);
        target /= gain * gain;            /* the momentum balance above then settles at the free-air value divided by the gain */
    }
    h->inflow += (target - h->inflow) * fminf(dt / 0.12f, 1.0f);
    const float mu = vp / p->tip_speed, lambda = (vc + h->inflow) / p->tip_speed, tipq = rho * A * p->tip_speed * p->tip_speed;
    float T = 0.5f * p->solidity * p->lift_slope * (h->collective / 3.0f * (1.0f + 1.5f * mu * mu) - 0.5f * lambda) * tipq;
    T = vclampf(T, 0.0f, HELO_CT_MAX * p->solidity * tipq);
    /* vortex ring: sinking at about the induced velocity with little forward speed, the rotor loses thrust */
    const float sink = -vc / vh, ring = fmaxf(0.0f, 1.0f - fabsf(sink - 1.0f) / 0.7f) * fmaxf(0.0f, 1.0f - vp / vh);
    T *= 1.0f - p->ring_loss * ring;
    const Vec3 drag = v3(-0.5f * rho * p->drag_x * ub.x * fabsf(ub.x), -0.5f * rho * p->drag_y * ub.y * fabsf(ub.y),
                         -0.5f * rho * p->drag_z * ub.z * fabsf(ub.z));
    /* power: induced and climb, blade profile, and what dragging the airframe takes; capped by the engines */
    const float profile = p->solidity * p->cd0 / 8.0f * tipq * p->tip_speed * (1.0f + 4.65f * mu * mu);
    const float parasite = fmaxf(-v3dot(drag, ub), 0.0f), lift_power = T * (fmaxf(vc, 0.0f) + HELO_INDUCED_K * h->inflow);
    const float avail = p->power_max * rho / HELO_RHO0;
    float power = lift_power + profile + parasite;
    h->power_limited = power > avail;
    if (h->power_limited && lift_power > 1.0f) { T *= vclampf((avail - profile - parasite) / lift_power, 0.0f, 1.0f); power = avail; }
    h->thrust = T; h->power = power;

    const float tail = p->tail_max * h->pedal - p->tail_damp * (ub.y - p->tail_arm * b->omega.z);
    const Vec3 rotor = v3scale(n, T);
    const Vec3 force = v3add(v3add(rotor, drag), v3(0.0f, tail, 0.0f));
    const Vec3 om = b->omega;
    const Vec3 moment = v3(p->hub_height * rotor.y + p->hub_stiffness * h->b1 + p->tail_height * tail - p->damp_p * om.x,
                           -p->hub_height * rotor.x - p->hub_stiffness * h->a1 - p->stabilizer * ub.x * ub.z - p->damp_q * om.y,
                           power / Om - p->tail_arm * tail - p->damp_r * om.z);
    const Vec3 Iw = v3(p->ixx * om.x, p->iyy * om.y, p->izz * om.z), gyro = v3cross(om, Iw);
    b->omega = v3add(om, v3scale(v3((moment.x - gyro.x) / p->ixx, (moment.y - gyro.y) / p->iyy, (moment.z - gyro.z) / p->izz), dt));
    const Quat q = b->q; const Vec3 o = b->omega;
    b->q = qnormalize(qmake(q.w + 0.5f * dt * (-q.x * o.x - q.y * o.y - q.z * o.z), q.x + 0.5f * dt * (q.w * o.x + q.y * o.z - q.z * o.y),
                            q.y + 0.5f * dt * (q.w * o.y - q.x * o.z + q.z * o.x), q.z + 0.5f * dt * (q.w * o.z + q.x * o.y - q.y * o.x)));
    const Vec3 acc = v3add(v3scale(qrot(q, force), 1.0f / p->mass), v3(0.0f, 0.0f, VIPER_G0));
    b->vel = v3add(b->vel, v3scale(acc, dt));
    b->pos = v3add(b->pos, v3scale(b->vel, dt));
    /* the rotor disc follows the cyclic, lagging the airframe's rates */
    const float lag = fminf(dt / p->flap_tau, 1.0f);
    h->a1 += (h->lon * p->flap_max + p->flap_damp * b->omega.y - h->a1) * lag;
    h->b1 += (h->lat * p->flap_max - p->flap_damp * b->omega.x - h->b1) * lag;
    h->azimuth = fmodf(h->azimuth + Om * dt, 2.0f * HELO_PI);
}

/* skids on the ground (a gentle, level, slow touchdown rests there; anything else is a crash), rotor in the trees */
static void helo_ground(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w) {
    ViperRB* b = &h->rb;
    const float ground = viper_ground_height(w, b->pos.x, b->pos.y), canopy = viper_helo_canopy(w, b->pos.x, b->pos.y);
    if (canopy > 0.0f && -b->pos.z < ground + canopy) { h->crashed = 1; return; }
    if (-b->pos.z - p->gear_height > ground) { h->on_ground = 0; return; }
    float roll, pitch, yaw; qto_euler(b->q, &roll, &pitch, &yaw);
    const float along = sqrtf(b->vel.x * b->vel.x + b->vel.y * b->vel.y);
    if (!h->on_ground && (b->vel.z > 3.0f || along > 8.0f || fabsf(roll) > 0.26f || fabsf(pitch) > 0.26f)) { h->crashed = 1; return; }
    h->on_ground = 1;
    b->pos.z = -(ground + p->gear_height);
    if (b->vel.z > 0.0f) b->vel.z = 0.0f;
    if (b->vel.z >= 0.0f) {                                          /* resting: the skids hold it level and still */
        b->vel.x = 0.0f; b->vel.y = 0.0f; b->omega = v3(0, 0, 0); b->q = qfrom_euler(0.0f, 0.0f, yaw);
        h->i_fwd = h->i_right = h->i_p = h->i_q = h->i_r = 0.0f;
    }
}

void viper_helo_step(ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, const ViperHeloCmd* cmd, float seconds) {
    const int n = (int)(seconds / VIPER_HELO_DT + 0.5f);
    for (int k = 0; k < n && !h->crashed; k++) {
        helo_sas(h, p, w, cmd, VIPER_HELO_DT);
        helo_substep(h, p, w, VIPER_HELO_DT);
        helo_ground(h, p, w);
    }
}

static int canopy_march(const ViperWorld* w, Vec3 a, Vec3 b, float step) {
    if (w->terrain_id != VIPER_TERRAIN_REAL) return 1;
    const ViperRealTerrain* m = viper_real_terrain();
    if (!m || !m->surface) return 1;
    const float dx = b.x - a.x, dy = b.y - a.y, D = sqrtf(dx * dx + dy * dy);
    if (D < 1.0f) return 1;
    const float curv = D * D / (2.0f * VIPER_K_RADAR * 6371000.0f);
    const int n = (int)(D / step) + 1;
    for (int i = 1; i < n; i++) {
        const float t = (float)i / (float)n;
        if (t * D < 15.0f || (1.0f - t) * D < 15.0f) continue;           /* the clearing either end stands in */
        const float x = a.x + dx * t, y = a.y + dy * t, c = viper_helo_canopy(w, x, y);
        if (c > 0.0f && viper_ground_height(w, x, y) + c > -(a.z + (b.z - a.z) * t) - curv * t * (1.0f - t)) return 0;
    }
    return 1;
}

int viper_helo_canopy_clear(const ViperWorld* w, Vec3 a, Vec3 b) { return canopy_march(w, a, b, 40.0f); }

int viper_helo_sight(const ViperWorld* w, Vec3 a, Vec3 b) { return viper_los_clear(w, a, b) && viper_helo_canopy_clear(w, a, b); }

float viper_helo_noe_climb(const ViperHelo* h, const ViperHeloParams* p, const ViperWorld* w, float clearance, float lookahead_s) {
    const Vec3 pos = h->rb.pos, v = h->rb.vel;
    float speed = sqrtf(v.x * v.x + v.y * v.y), dirx, diry;
    if (speed > 3.0f) { dirx = v.x / speed; diry = v.y / speed; }
    else { float r, q, yaw; qto_euler(h->rb.q, &r, &q, &yaw); dirx = cosf(yaw); diry = sinf(yaw); speed = 3.0f; }
    const float skids = -pos.z - p->gear_height, reach = speed * lookahead_s + 30.0f;
    float climb = -3.0f;
    for (float d = 0.0f; d <= reach; d += 15.0f) {
        const float x = pos.x + dirx * d, y = pos.y + diry * d;
        const float need = viper_ground_height(w, x, y) + viper_helo_canopy(w, x, y) + clearance - skids;
        climb = fmaxf(climb, need / fmaxf((d - 20.0f) / speed, 1.5f));
    }
    return vclampf(climb, -3.0f, 12.0f);
}

void viper_helo_radar_look(const ViperWorld* w, const ViperRF* rf, Vec3 radar, float range_1m2, float lambda, const ViperHelo* h,
                           const ViperHeloParams* p, float dwell_s, ViperHeloLook* out) {
    memset(out, 0, sizeof(*out));
    const Vec3 up = qrot(h->rb.q, v3(0.0f, 0.0f, -1.0f)), hub = v3add(h->rb.pos, v3scale(up, p->hub_height));
    const Vec3 d = v3sub(radar, h->rb.pos);
    const float r = fmaxf(v3len(d), 1.0f);
    const Vec3 u = qrot_inv(h->rb.q, v3scale(d, 1.0f / r));
    const float fore = fmaxf(u.x, 0.0f), aft = fminf(u.x, 0.0f);
    const float rcs = p->rcs_nose * fore * fore + p->rcs_tail * aft * aft + p->rcs_beam * (u.y * u.y + u.z * u.z);
    out->body_db = viper_rf_world_margin_db(w, rf, radar, range_1m2, lambda, h->rb.pos, h->rb.vel, rcs);
    out->rotor_db = viper_rf_rotor_margin_db(w, rf, radar, range_1m2, lambda, hub, up, p->tip_speed, p->rcs_flash);
    out->flash_share = viper_rf_rotor_flash_share(dwell_s, p->blades, p->tip_speed, p->radius);
    out->body = out->body_db >= 0.0f && viper_helo_canopy_clear(w, radar, h->rb.pos);
    out->rotor = !h->on_ground && out->rotor_db >= 0.0f && out->flash_share >= 1.0f && viper_helo_canopy_clear(w, radar, hub);
}

void viper_helo_patch(const ViperWorld* w, const ViperHelo* h, const ViperHeloParams* p, const Vec3* emitters, int n_emitters,
                      float spacing, float* out) {
    float roll, pitch, yaw; qto_euler(h->rb.q, &roll, &pitch, &yaw);
    const Vec3 pos = h->rb.pos;
    const float below = viper_ground_height(w, pos.x, pos.y), hub = fmaxf(-pos.z + p->hub_height - below, p->hub_height);
    const int N = VIPER_HELO_PATCH, mid = N / 2;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            const float fwd = (float)(i - mid) * spacing, rgt = (float)(j - mid) * spacing;
            const float x = pos.x + fwd * cosf(yaw) - rgt * sinf(yaw), y = pos.y + fwd * sinf(yaw) + rgt * cosf(yaw);
            const float g = viper_ground_height(w, x, y), c = viper_helo_canopy(w, x, y);
            out[(0 * N + i) * N + j] = vclampf((g - below) / 200.0f, -1.0f, 1.0f);
            out[(1 * N + i) * N + j] = vclampf(c / 30.0f, 0.0f, 1.0f);
            const Vec3 probe = v3(x, y, -(g + fmaxf(hub, c + 3.0f)));      /* there, at the same height (over any trees) */
            int seen = 0;
            for (int k = 0; k < n_emitters; k++) {
                const float ex = emitters[k].x - x, ey = emitters[k].y - y;
                if (ex * ex + ey * ey > VIPER_HELO_PATCH_REACH * VIPER_HELO_PATCH_REACH) continue;
                seen += viper_los_clear(w, emitters[k], probe) && canopy_march(w, emitters[k], probe, 80.0f);
            }
            out[(2 * N + i) * N + j] = n_emitters > 0 ? (float)seen / (float)n_emitters : 0.0f;
        }
}

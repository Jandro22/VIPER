/* viper_autopilot.c - scripted flight director / pilot. Used (a) for behavioural-cloning warm start,
 * (b) to fly the scripted red force, traffic-capable wingmen and commanded intents in tests.
 * Also hosts the MultiDiscrete action <-> physical command mapping. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"

#define DEG2RAD 0.017453293f

const int VIPER_BRANCH_BINS[VIPER_ACT_BRANCHES] = { 11, 11, 7, 5, 2, 5, 4 };

/* nonuniform Nz bins covering -3..+9 G with 1 G (level flight) present */
static const float NZ_BINS[11] = { -3.0f, -1.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.5f, 4.0f, 6.0f, 7.5f, 9.0f };
/* Takeoff pitch-rate bins while weight-on-wheels, deg/s. */
static const float QR_BINS[11] = { -10.0f, -6.0f, -4.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f, 6.0f, 10.0f };
/* Gear-down airborne actions are self-centering attitude targets. */
static const float PITCH_ATT_BINS[11] = { -4.0f, -2.0f, 0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f, 14.0f, 16.0f };
static const float BANK_ATT_BINS[11] = { -30.0f, -20.0f, -12.0f, -6.0f, -2.0f, 0.0f, 2.0f, 6.0f, 12.0f, 20.0f, 30.0f };
/* More authority near centerline corrections; retain broad combat-rate endpoints. */
static const float ROLL_RATE_BINS[11] = { -220.0f, -120.0f, -45.0f, -15.0f, -5.0f, 0.0f, 5.0f, 15.0f, 45.0f, 120.0f, 220.0f };
static const float THR_BINS[5] = { 0.0f, 0.40f, 0.65f, 0.85f, 1.0f };

static int ground_mode(const JetState* j) { return j->wow || j->gear_pos > 0.5f; }

void viper_action_to_cmd(const JetState* j, const int32_t* a, ViperCmd* c, int* weapon, int* cm) {
    memset(c, 0, sizeof(*c));
    int g = ground_mode(j);
    int gear_air = !j->wow && j->gear_pos > 0.5f;
    int b0 = (int)vclampf((float)a[0], 0, 10), b1 = (int)vclampf((float)a[1], 0, 10);
    c->pitch = gear_air ? PITCH_ATT_BINS[b0] * DEG2RAD :
               (g ? QR_BINS[b0] * DEG2RAD : NZ_BINS[b0]);
    float u = ((float)b1 - 5.0f) / 5.0f;                       /* -1..1 */
    if (j->wow) { c->nws = u; c->roll = 0.0f; }
    else if (gear_air) c->roll = BANK_ATT_BINS[b1] * DEG2RAD;
    else c->roll = ROLL_RATE_BINS[b1] * DEG2RAD;
    int t = (int)vclampf((float)a[2], 0, 6);
    if (t <= 4) { c->throttle = THR_BINS[t]; c->ab = 0.0f; }
    else { c->throttle = 1.0f; c->ab = (t == 5) ? 0.5f : 1.0f; }
    switch ((int)vclampf((float)a[3], 0, 4)) {
    case 1: c->brake_l = 1.0f; break;
    case 2: c->brake_r = 1.0f; break;
    case 3: if (j->wow) c->brake_l = c->brake_r = 1.0f; else c->speedbrake = 1.0f; break;
    default: break;
    }
    c->gear = (uint8_t)(a[4] ? 1 : 0);
    *weapon = (int)vclampf((float)a[5], 0, 4);
    *cm = (int)vclampf((float)a[6], 0, 3);
}

static int nearest_bin(const float* t, int n, float v) {
    int best = 0; float bd = 1e30f;
    for (int i = 0; i < n; i++) { float d = fabsf(t[i] - v); if (d < bd) { bd = d; best = i; } }
    return best;
}

void viper_cmd_to_action(const JetState* j, const ViperCmd* c, int weapon, int cm, int32_t* a) {
    int g = ground_mode(j);
    int gear_air = !j->wow && j->gear_pos > 0.5f;
    if (gear_air) a[0] = nearest_bin(PITCH_ATT_BINS, 11, c->pitch / DEG2RAD);
    else a[0] = g ? nearest_bin(QR_BINS, 11, c->pitch / DEG2RAD) : nearest_bin(NZ_BINS, 11, c->pitch);
    if (j->wow) {
        int b1 = (int)floorf(c->nws * 5.0f + 5.5f);
        a[1] = (int)vclampf((float)b1, 0, 10);
    } else if (gear_air) {
        a[1] = nearest_bin(BANK_ATT_BINS, 11, c->roll / DEG2RAD);
    } else {
        a[1] = nearest_bin(ROLL_RATE_BINS, 11, c->roll / DEG2RAD);
    }
    if (c->ab > 0.75f) a[2] = 6; else if (c->ab > 0.25f) a[2] = 5;
    else a[2] = nearest_bin(THR_BINS, 5, c->throttle);
    if (c->brake_l > 0.5f && c->brake_r > 0.5f) a[3] = 3;
    else if (c->brake_l > 0.5f) a[3] = 1;
    else if (c->brake_r > 0.5f) a[3] = 2;
    else if (c->speedbrake > 0.5f) a[3] = 3;
    else a[3] = 4;
    a[4] = c->gear ? 1 : 0;
    a[5] = weapon; a[6] = cm;
}

/* ---------------- flight-director building blocks ---------------- */
static float wrap_pi(float a) { while (a > 3.14159265f) a -= 6.2831853f; while (a < -3.14159265f) a += 6.2831853f; return a; }

static void speed_throttle(AgentState* a, const JetState* j, float vcmd, ViperCmd* c) {
    float ev = vcmd - j->V;
    /* Memoryless (feed-forward + proportional) so the teacher is a pure function of what the student observes:
       a hidden integrator makes BC labels ambiguous on long approaches. */
    (void)a;
    /* combat cruise sits at 240 m/s where trim thrust lies inside the 0.40/0.65 bins (no idle/0.4 dead zone) */
    float ff = (a->intent.mode == MODE_TAKEOFF_TRANSIT || a->intent.mode == MODE_LAND) ? 0.35f : 0.45f;
    c->throttle = vclampf(ff + 0.06f * ev, 0.0f, 1.0f);
    c->ab = (ev > 40.0f) ? 1.0f : 0.0f;
    if (c->ab > 0.0f) c->throttle = 1.0f;
}

/* heading+altitude+speed cruise (gear up, Nz mode) */
static void cruise(AgentState* a, const JetState* j, Vec3 wp, float alt, float spd, ViperCmd* c) {
    float h = -j->rb.pos.z, vh = -j->rb.vel.z;
    float want = atan2f(wp.y - j->rb.pos.y, wp.x - j->rb.pos.x);
    float ref_hdg = (a->dr_steer && a->intent.mode == MODE_CAS) ? atan2f(j->rb.vel.y, j->rb.vel.x) : j->yaw;   /* randomised world: steer the GROUND TRACK (wind makes heading != track) */
    float he = wrap_pi(want - ref_hdg);
    float bmax = (a->intent.mode == MODE_CAS || a->intent.mode == MODE_SEAD) ? 20.0f : 30.0f;   /* shallow turns: a 1-bin roll/G error cannot spiral */
    float kh = 0.9f;
    if (a->dr_steer && a->intent.mode == MODE_CAS) { bmax = 32.0f; kh = fmaxf(0.9f, 6.0f * j->V / 240.0f); }   /* randomised spawns: capture the run-in heading before the release point at any speed */
    float bank = vclampf(kh * he, -bmax * DEG2RAD, bmax * DEG2RAD);
    c->roll = vclampf(2.0f * (bank - j->roll) - 0.7f * j->rb.omega.x, -1.0f, 1.0f);
    float base = 1.0f + 0.003f * (alt - h) - 0.15f * vh;
    /* Keep at least near-1G support while changing altitude. A 0.3G command
       produces a steep ballistic descent before the vertical-rate feedback can recover. */
    c->pitch = vclampf(base / fmaxf(cosf(j->roll), 0.4f), 0.8f, 3.5f);
    if (j->agl < 200.0f && vh < 0) c->pitch = fmaxf(c->pitch, 3.0f);
    speed_throttle(a, j, spd, c);
    c->gear = 0;
}

/* flight-path-angle hold: unlike cruise() it can push over, so a missile break does not turn into a zoom to 15-20 km */
static void sead_cruise(AgentState* a, const JetState* j, Vec3 wp, float alt, float spd, ViperCmd* c) {
    float h = -j->rb.pos.z, vh = -j->rb.vel.z;
    float he = wrap_pi(atan2f(wp.y - j->rb.pos.y, wp.x - j->rb.pos.x) - j->yaw);
    float bank = vclampf(1.4f * he, -55.0f * DEG2RAD, 55.0f * DEG2RAD);
    c->roll = vclampf(2.0f * (bank - j->roll) - 0.7f * j->rb.omega.x, -1.0f, 1.0f);
    float gam = atan2f(vh, fmaxf(j->gs, 50.0f)), want = vclampf((alt - h) * 0.00012f, -0.25f, 0.22f);
    float cr = fmaxf(cosf(j->roll), 0.4f);
    c->pitch = vclampf(cosf(gam) / cr + 7.0f * (want - gam), 0.1f, 4.0f);
    if (j->agl < 250.0f && vh < 0.0f) c->pitch = fmaxf(c->pitch, 3.5f);
    speed_throttle(a, j, spd, c);
    c->gear = 0;
}

/* the site the SEAD attack works on: the nearest live one without a HARM of ours on the way (else the nearest) */
static int sead_site(const ViperEnv* e, int i, int* uncovered) {
    const JetState* j = &e->jets[i];
    int best = -1, best_free = 0; float bd = 1e12f;
    for (int s = 0; s < VIPER_MAX_SAMS; s++) {
        if (!e->sams[s].alive) continue;
        int busy = 0;
        for (int m = 0; m < VIPER_MAX_MISSILES; m++)
            if (e->missiles[m].active && e->missiles[m].type == MSL_HARM && e->missiles[m].owner == i && e->missiles[m].target == ENT_SAM0 + s) busy = 1;
        float d = v3len(v3sub(e->sams[s].pos, j->rb.pos));
        if (best < 0 || (!busy && !best_free) || (!busy == best_free && d < bd)) { best = s; best_free = !busy; bd = d; }
    }
    if (uncovered) *uncovered = best_free;
    return best;
}

/* attack / egress latch (turn away inside 14 km, re-attack from 30 km). It is ENVIRONMENT state, updated every decision step for every SEAD agent and shown in the
   observation (p[34]): while it lived inside the pilot a learner could neither see it nor reconstruct it. */
void viper_sead_phase_update(ViperEnv* e, int i) {
    AgentState* a = &e->agent[i]; const JetState* j = &e->jets[i];
    int s = sead_site(e, i, 0);
    if (s < 0) { a->cycle = 0; return; }
    float dx = e->sams[s].pos.x - j->rb.pos.x, dy = e->sams[s].pos.y - j->rb.pos.y, d = sqrtf(dx * dx + dy * dy);
    if (!a->cycle && d < 14000.0f) a->cycle = 1;
    else if (a->cycle && d > 30000.0f) a->cycle = 0;
}

/* missile-break direction latch, same rule as the evasion block below. For SEAD in terrain worlds it is ENVIRONMENT state (updated every step, shown in p[35]):
   it is chosen once from where the threat first appeared, so a learner that cannot see it averages left and right breaks into wings-level flight and is shot. */
void viper_sead_evade_update(ViperEnv* e, int i) {
    AgentState* a = &e->agent[i]; const JetState* j = &e->jets[i];
    int launch_m = -1, lock_jet = -1;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (e->rwr[i][ENT_MISSILE0 + m] == 3 && ms->active && ms->team != j->team && ms->target == i) { launch_m = m; break; }
    }
    if (launch_m < 0)
        for (int k = 0; k < e->n_jets; k++)
            if (k != i && e->jets[k].alive && e->jets[k].team != j->team && e->rwr[i][k] == 2) { lock_jet = k; break; }
    if ((launch_m >= 0 || lock_jet >= 0) && !j->wow && j->gear_pos < 0.5f) {
        if (a->evade_dir == 0) {
            Vec3 threat = launch_m >= 0 ? e->missiles[launch_m].pos : e->jets[lock_jet].rb.pos;
            Vec3 rel = qrot_inv(j->rb.q, v3sub(threat, j->rb.pos));
            if (fabsf(rel.y) > 25.0f) a->evade_dir = (rel.y > 0.0f) ? -1 : 1;
            else a->evade_dir = ((i + (launch_m >= 0 ? launch_m : lock_jet)) & 1) ? 1 : -1;
        }
    } else a->evade_dir = 0;
}

/* terrain worlds: ingress at medium altitude nose-on, shoot when the site radiates (or just did) inside the cone, egress while the phase latch is set */
static void sead_attack(ViperEnv* e, int i, ViperCmd* c, int* weapon) {
    JetState* j = &e->jets[i]; AgentState* a = &e->agent[i];
    const CommanderIntent* in = &a->intent;
    int best_free = 0, best = sead_site(e, i, &best_free);
    if (best < 0) { sead_cruise(a, j, in->wp, in->des_alt, in->des_speed, c); return; }
    const SamState* sm = &e->sams[best];
    float dx = sm->pos.x - j->rb.pos.x, dy = sm->pos.y - j->rb.pos.y, d = sqrtf(dx * dx + dy * dy);
    Vec3 aim = a->cycle ? v3(j->rb.pos.x - dx / (d + 1.0f) * 30000.0f, j->rb.pos.y - dy / (d + 1.0f) * 30000.0f, 0.0f) : sm->pos;
    float alt = vclampf(-sm->pos.z + 4500.0f, 4000.0f, 9000.0f);
    sead_cruise(a, j, aim, alt, 260.0f, c);
    j->target = (int8_t)(ENT_SAM0 + best);
    /* trigger: held whenever ANY radiating site is in the cone and in range; the fire control refuses sites already covered by a HARM. A trigger that was squeezed
       only for the half second before each launch made the fire label too rare to imitate (a cloned pilot fired 5 HARMs in 200 episodes). */
    if (j->n_harm > 0)
        for (int s = 0; s < VIPER_MAX_SAMS; s++) {
            if (!e->sams[s].alive || !viper_harm_eligible(e, i, s)) continue;
            float sx = e->sams[s].pos.x - j->rb.pos.x, sy = e->sams[s].pos.y - j->rb.pos.y;
            if (sx * sx + sy * sy < 45000.0f * 45000.0f) *weapon = WPN_HARM_BOMB;
        }
    (void)best_free;
}

static void takeoff_roll(ViperEnv* e, AgentState* a, const JetState* j, ViperCmd* c) {
    float al, cr, hh; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &hh);
    float psi = wrap_pi(j->yaw - e->runway.heading);
    c->throttle = 1.0f; c->ab = 1.0f; c->gear = 1;
    c->nws = vsatf(-0.03f * cr - 2.0f * psi);
    c->roll = 2.0f * (0.0f - j->roll);
    float thetat = (j->V > 72.0f) ? 12.0f * DEG2RAD : 0.0f;
    c->pitch = vclampf(1.2f * (thetat - j->pitch), -0.1f, 0.2f);
    if (!j->wow && j->agl > 15.0f) { c->gear = 0; a->takeoff_done = 1; }
}

#ifndef DECRAB_K
#define DECRAB_K 0.0f
#endif
static void land_ctrl(ViperEnv* e, AgentState* a, const JetState* j, ViperCmd* c) {
    float al, cr, h; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &h);
    float psi = wrap_pi(j->yaw - e->runway.heading);
    const float gs_tan = tanf(3.0f * DEG2RAD), x_aim = 300.0f;
    float vh = -j->rb.vel.z;
    if (!j->wow) {
        int gear_down = j->gear_pos > 0.5f;
        c->gear = (al > -9000.0f && h < 1500.0f && j->V < 150.0f) ? 1 : 0;
        float mfac = 1.0f;
        if (e->dr_eff > 0.0f)       /* heavier / thinner-air arrivals fly a proportionally faster approach (Vref ~ sqrt(W / (rho S CLref))) */
            mfac = sqrtf(j->mass / 8500.0f / fmaxf(e->world.preset.density_mult, 0.5f));
        float vref = (gear_down ? 78.0f : 110.0f) * mfac;
        speed_throttle(a, j, vref, c);
        if (j->V > vref + 15.0f) { c->speedbrake = 1.0f; c->throttle = 0.0f; }
        if (h < 6.0f) c->throttle = 0.0f;
        float h_ref = (x_aim - al) * gs_tan;
        float vh_cmd = -gs_tan * j->gs + 0.08f * (h_ref - h);
        if (h < 18.0f) {
            float sink_min = 0.35f;
            if (e->dr_eff > 0.0f) sink_min += 0.005f * fmaxf(al - 350.0f, 0.0f);   /* floating down the runway (light / fast arrival): allow a firmer touchdown */
            vh_cmd = fmaxf(vh_cmd, -fmaxf(sink_min, 0.17f * h));
        }
        if (e->dr_eff > 0.0f && h < 45.0f && j->V > vref + 3.0f) c->speedbrake = 1.0f;   /* bleed the excess energy of a light arrival (idle thrust alone cannot) */
        vh_cmd = vclampf(vh_cmd, -8.0f, 6.0f);
        float vlat = -sinf(e->runway.heading) * j->rb.vel.x + cosf(e->runway.heading) * j->rb.vel.y;
        float drift = atan2f(vlat, fmaxf(j->gs, 1.0f));
        float des_hdg = vclampf(-0.002f * cr - 0.8f * drift, -0.15f, 0.15f);
        float hdg_err = wrap_pi(des_hdg - psi);
        float bank = vclampf(2.5f * hdg_err, -0.30f, 0.30f);
        float roll_rate_cmd = vclampf(2.0f * (bank - j->roll) - 0.7f * j->rb.omega.x, -0.8f, 0.8f);
        c->roll = gear_down ? bank : roll_rate_cmd;
        if (e->dr_eff > 0.0f && gear_down && h < 9.0f)       /* de-crab in the flare: kick the nose onto the runway heading (+pedal = nose left) */
            c->rudder = vsatf(DECRAB_K * psi);
        if (gear_down) {
            float gamma_cmd = atan2f(vh_cmd, fmaxf(j->gs, 1.0f));
            float alpha_ref = vclampf(11.5f * DEG2RAD * (vref / fmaxf(j->V, 1.0f)) *
                                      (vref / fmaxf(j->V, 1.0f)), 4.0f * DEG2RAD, 13.0f * DEG2RAD);
            c->pitch = vclampf(gamma_cmd + alpha_ref, -2.0f * DEG2RAD, 14.0f * DEG2RAD);
        }
        else c->pitch = vclampf(1.0f + 0.15f * (vh_cmd - vh), 0.3f, 2.0f);
    } else {
        c->gear = 1; c->throttle = 0.0f;
        c->pitch = (j->pitch > 1.0f * DEG2RAD) ? -0.08f : 0.0f;
        c->nws = vsatf(-0.03f * cr - 2.0f * psi);
        float b = (j->pitch < 3.0f * DEG2RAD) ? 1.0f : 0.0f;
        c->brake_l = c->brake_r = b;
        c->roll = 0.0f;
        a->landed = (j->gs < 3.0f);
    }
}

static int nearest_tracked_enemy(const ViperEnv* e, int i, float* range) {
    const JetState* j = &e->jets[i];
    uint64_t m = e->trk_own[i] | e->trk_team[j->team & 1];
    int best = -1; float br = 1e9f;
    for (int k = 0; k < e->n_jets; k++) {
        const JetState* o = &e->jets[k];
        if (!o->alive || o->team == j->team || !((m >> k) & 1)) continue;
        float r = v3len(v3sub(o->rb.pos, j->rb.pos));
        if (r < br) { br = r; best = k; }
    }
    *range = br;
    return best;
}

/* Weapon decisions are pure functions of state (never of the tick counter) so a BC student can learn them:
   fire whenever the envelope is satisfied and no own round is already in flight. */
static int amraam_in_flight(const ViperEnv* e, int jet) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (e->missiles[m].active && e->missiles[m].type == MSL_AMRAAM && e->missiles[m].owner == jet && e->missiles[m].age < 12.0f) return 1;
    return 0;
}
static int harm_in_flight(const ViperEnv* e, int jet) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (e->missiles[m].active && e->missiles[m].type == MSL_HARM && e->missiles[m].owner == jet && e->missiles[m].age < 4.0f) return 1;
    return 0;
}

/* True kinematic CCIP: integrate a released bomb with the weapon model's drag and gravity until ground impact and
   return the horizontal distance it travels (valid at any speed / altitude / climb angle). */
#ifndef CAS_REL_SP
#define CAS_REL_SP 72.0f
#define CAS_REL_OFF 50.0f
#endif
static float ccip_range(const ViperEnv* e, const JetState* j, float drop_m) {
    float x = 0.0f, z = 0.0f;                              /* z: height below release point (down +) */
    float vx = j->gs, vz = j->rb.vel.z;
    float drop = fmaxf(drop_m, 1.0f);                      /* height of the release point above the TARGET's ground, not above the terrain under the jet */
    for (int k = 0; k < 800 && z < drop; k++) {
        float rho; viper_atmosphere(-j->rb.pos.z + e->world.ground_elev - z, &rho, 0, 0, 0);
        float sp = sqrtf(vx * vx + vz * vz);
        float dec = 0.00002f * sp * (rho / 1.225f);
        vx += (-vx * dec) * 0.05f;
        vz += (VIPER_G0 - vz * dec) * 0.05f;
        x += vx * 0.05f; z += vz * 0.05f;
    }
    return x;
}

static int bomb_just_released(const ViperEnv* e, int jet) {
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (e->missiles[m].active && e->missiles[m].type == MSL_BOMB && e->missiles[m].owner == jet && e->missiles[m].age < 0.25f) return 1;
    return 0;
}

static void pursue(ViperEnv* e, int i, const JetState* t, ViperCmd* c, int* weapon) {
    JetState* j = &e->jets[i];
    AgentState* a = &e->agent[i];
    Vec3 rel = v3sub(t->rb.pos, j->rb.pos);
    float r = v3len(rel);
    float tgo = r / (j->V + 250.0f);
    Vec3 lead = v3add(rel, v3scale(t->rb.vel, tgo * 0.8f));
    Vec3 d = qrot_inv(j->rb.q, lead);
    float dn = v3len(d) + 1e-3f;
    d = v3scale(d, 1.0f / dn);
    float phi_err = atan2f(d.y, -d.z);
    float ang = acosf(vclampf(d.x, -1.0f, 1.0f));
    float maxg = 3.0f + 6.0f * a->intent.aggr;
    c->roll = vclampf(3.0f * phi_err, -3.84f, 3.84f);
    if (fabsf(phi_err) < 1.0f || ang < 0.1f) c->pitch = vclampf(1.0f + 6.0f * ang, 1.0f, maxg);
    else c->pitch = 1.0f;
    if (r < 3000.0f && ang > 0.5f) c->pitch = maxg;
    float h = -j->rb.pos.z - e->world.ground_elev;
    if (j->agl < 600.0f && (j->pitch < -0.1f || j->agl < 300.0f)) { c->pitch = fmaxf(c->pitch, 4.0f); c->roll = 2.0f * (0 - j->roll); }
    (void)h;
    c->throttle = 1.0f; c->ab = (j->V < 260.0f) ? 1.0f : 0.0f;
    c->gear = 0;
    /* weapon employment */
    int fire = WPN_NONE;
    if (r < 900.0f && ang < 0.04f && j->gun_rounds >= 10) fire = WPN_GUN;
    else if (r < 8000.0f && ang < 0.5f && j->n_aim9 > 0) fire = WPN_AIM9X;
    else if (r > 12000.0f && r < 40000.0f && ang < 0.5f && j->n_amraam > 0 && !amraam_in_flight(e, i)) fire = WPN_AMRAAM;
    if (a->intent.roe == 0 && !(e->trk_team[j->team & 1] >> (int)(t - e->jets) & 1)) fire = WPN_NONE;
    *weapon = fire;
}

void viper_autopilot_cmd(ViperEnv* e, int i, ViperCmd* c, int* weapon, int* cm) {
    e->agent[i].dr_steer = (uint8_t)(e->dr_eff > 0.0f);
    JetState* j = &e->jets[i];
    AgentState* a = &e->agent[i];
    viper_cmd_neutral(c);
    *weapon = WPN_NONE; *cm = 0;
    if (!j->alive) return;
    const CommanderIntent* in = &a->intent;
    j->target = ENT_NONE;
    int on_ground_phase = (j->wow || (j->gear_pos > 0.5f && !a->takeoff_done && j->agl < 30.0f));

    switch (in->mode) {
    case MODE_TAKEOFF_TRANSIT:
        if (!a->takeoff_done && on_ground_phase) {
            if (a->atc == ATC_HOLD_SHORT) { c->brake_l = c->brake_r = 1.0f; c->gear = 1; c->pitch = 0.0f; c->throttle = 0.0f; }
            else takeoff_roll(e, a, j, c);
        } else if (j->gear_pos > 0.05f && j->agl < 1000.0f) {
            /* gear-up transition: climb at 14 deg until clean */
            c->gear = 0;
            if (j->gear_pos > 0.5f) { c->pitch = 14.0f * DEG2RAD; c->roll = 0.0f; }
            else c->pitch = vclampf(cosf(j->pitch) + 4.0f * (14.0f * DEG2RAD - j->pitch), 0.5f, 3.0f);
            c->throttle = 1.0f; c->ab = 1.0f;
            if (j->gear_pos <= 0.5f) c->roll = 2.0f * (0 - j->roll);
        } else {
            cruise(a, j, in->wp, in->des_alt, in->des_speed, c);
        }
        break;
    case MODE_LAND:
        land_ctrl(e, a, j, c);
        break;
    case MODE_RTB: {
        float al, cr, h; viper_runway_frame(&e->runway, j->rb.pos, &al, &cr, &h);
        if (al > -9000.0f && al < 3000.0f && fabsf(cr) < 3000.0f) land_ctrl(e, a, j, c);
        else cruise(a, j, v3(-8000.0f, 0, 0), 600.0f, 140.0f, c);
    } break;
    case MODE_ENGAGE_AIR: case MODE_ESCORT: {
        float r; int t = nearest_tracked_enemy(e, i, &r);
        if (t >= 0) {
            j->target = (int8_t)t;
            /* Keep the last observed contact position for radar reacquisition.
               These agent scratch fields are unused in airborne combat. */
            if (e->scenario_cur == SCEN_BVR) { a->ap_i = e->jets[t].rb.pos.x; a->hold_timer = e->jets[t].rb.pos.y; a->cycle = 1; }
            pursue(e, i, &e->jets[t], c, weapon);
        } else {
            Vec3 search = (e->scenario_cur == SCEN_BVR && a->cycle) ? v3(a->ap_i, a->hold_timer, in->wp.z) : in->wp;
            cruise(a, j, search, in->des_alt, in->des_speed, c);
        }
        if (j->radar_on == 0) j->radar_on = 1;
    } break;
    case MODE_SEAD: {
        if (e->dr_eff > 0.0f) { sead_attack(e, i, c, weapon); break; }
        cruise(a, j, in->wp, in->des_alt, in->des_speed, c);
        float d = sqrtf((in->wp.x - j->rb.pos.x) * (in->wp.x - j->rb.pos.x) + (in->wp.y - j->rb.pos.y) * (in->wp.y - j->rb.pos.y));
        if (d < 50000.0f && j->n_harm > 0 && !harm_in_flight(e, i)) *weapon = WPN_HARM_BOMB;
        if (j->n_harm == 0) { float s = (in->wp.x > j->rb.pos.x) ? -1.0f : 1.0f; (void)s; }
    } break;
    case MODE_CAS: {
        int egress = (j->n_bomb == 0);
        if (egress) cruise(a, j, v3(in->wp.x + 100000.0f, in->wp.y, in->wp.z), 3500.0f, 250.0f, c);
        else cruise(a, j, in->wp, in->des_alt, in->des_speed, c);
        float dx = in->wp.x - j->rb.pos.x, dy = in->wp.y - j->rb.pos.y;
        float d = sqrtf(dx * dx + dy * dy);
        float hgt = j->agl;
        float tgt_ground = viper_ground_height(&e->world, in->wp.x, in->wp.y);
        float drop_h = (-j->rb.pos.z) - tgt_ground;            /* release height above the target (equals AGL over flat ground) */
        /* The bomb model includes quadratic drag; this calibrated coefficient
           tracks its 50 ms ballistic integration over the CAS release envelope. */
        float range = 0.946f * j->gs * sqrtf(2.0f * hgt / VIPER_G0) + 130.0f;
        if (e->dr_eff > 0.0f) range = ccip_range(e, j, drop_h) + 6.0f;   /* randomised world: true kinematic CCIP against the target elevation (+6 m = legacy calibration) */
        (void)0;
        /* stateless ripple: bomb k of 4 is released once the ballistic miss distance falls below its own offset, so the decision
           is a pure function of (miss distance, bombs left) and the 4 bombs straddle the target with ~REL_SP m spacing */
        float off = ((float)j->n_bomb - 1.0f) * CAS_REL_SP + CAS_REL_OFF;   /* n=4:+216 3:+144 2:+72 1:0 (matches the tuned ripple) */
        float trk = (e->dr_eff > 0.0f) ? atan2f(j->rb.vel.y, j->rb.vel.x) : j->yaw;                 /* bombs fly the ground track */
        float lat = -dx * sinf(trk) + dy * cosf(trk);
        if (j->n_bomb > 0 && (d - range) < off && (d - range) > off - 40.0f && (dx * cosf(j->yaw) + dy * sinf(j->yaw)) > 0 &&
            (e->dr_eff <= 0.0f || fabsf(lat) < 70.0f))     /* randomised world: only release on the run-in line (legacy spawns are aligned by construction) */
            *weapon = WPN_HARM_BOMB;
    } break;
    default:
        cruise(a, j, in->wp, in->des_alt, in->des_speed, c);
    }
    /* Red and scripted wingmen crank/be a missile by holding a steady bank
       toward a beam aspect; a launch warning raises the break to 6G. */
    int launch_m = -1, lock_jet = -1;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &e->missiles[m];
        if (e->rwr[i][ENT_MISSILE0 + m] == 3 && ms->active && ms->team != j->team && ms->target == i) {
            launch_m = m;
            break;
        }
    }
    if (launch_m < 0) {
        for (int k = 0; k < e->n_jets; k++) {
            if (k != i && e->jets[k].alive && e->jets[k].team != j->team && e->rwr[i][k] == 2) {
                lock_jet = k;
                break;
            }
        }
    }
    if ((launch_m >= 0 || lock_jet >= 0) && !j->wow && j->gear_pos < 0.5f) {
        Vec3 threat_pos = launch_m >= 0 ? e->missiles[launch_m].pos : e->jets[lock_jet].rb.pos;
        Vec3 rel_body = qrot_inv(j->rb.q, v3sub(threat_pos, j->rb.pos));
        if (a->evade_dir == 0) {                           /* SEAD terrain worlds: already set by viper_sead_evade_update() */
            if (fabsf(rel_body.y) > 25.0f) a->evade_dir = (rel_body.y > 0.0f) ? -1 : 1;
            else a->evade_dir = ((i + (launch_m >= 0 ? launch_m : lock_jet)) & 1) ? 1 : -1;
        }
        float bank = (e->scenario_cur == SCEN_WVR ? (launch_m >= 0 ? 100.0f : 65.0f) : (launch_m >= 0 ? 80.0f : 38.0f)) * DEG2RAD * (float)a->evade_dir;
        c->roll = vclampf(2.5f * (bank - j->roll) - 0.8f * j->rb.omega.x, -1.0f, 1.0f);
        c->pitch = (launch_m >= 0) ? (j->V < 200.0f ? 4.0f : 6.0f) : 3.0f;
        if (launch_m >= 0 && (e->scenario_cur == SCEN_BVR || (e->scenario_cur == SCEN_SEAD && e->dr_eff > 0.0f))) {
            /* beam/notch: bank first, then pull just enough to hold altitude (a 55 deg pull climbed ~4 km and wasted the break) */
            float cr = fmaxf(cosf(j->roll), 0.17f);
            c->pitch = (fabsf(j->roll) > 50.0f * DEG2RAD) ? vclampf(1.1f / cr - 12.0f * fmaxf(j->pitch, 0.0f), 0.3f, 6.5f) : 1.0f;
        }
        c->throttle = 1.0f; c->ab = 1.0f; c->gear = 0; c->speedbrake = 0.0f;
    } else {
        a->evade_dir = 0;
    }
    int terrain_recovery = j->agl < 600.0f && (j->pitch < -0.1f || j->agl < 300.0f);
    if (!j->wow && j->gear_pos < 0.5f) {
        if (e->scenario_cur == SCEN_WVR && terrain_recovery) {
            c->pitch = fmaxf(c->pitch, 4.0f);
            c->roll = vclampf(-2.0f * j->roll, -1.0f, 1.0f);
        } else if (!terrain_recovery && (e->scenario_cur == SCEN_WVR || j->agl > 600.0f)) {
            if (e->scenario_cur == SCEN_WVR && fabsf(j->roll) < 65.0f * DEG2RAD)
                c->pitch = fminf(c->pitch, 1.5f);
            if (j->pitch > 22.0f * DEG2RAD) {
                c->pitch = fminf(c->pitch, 0.3f);
                if (e->scenario_cur != SCEN_WVR || j->pitch > 35.0f * DEG2RAD)
                    c->roll = vclampf(-2.0f * j->roll, -1.0f, 1.0f);
            }
            if (e->scenario_cur == SCEN_WVR && j->V < 195.0f && j->agl > 600.0f)
                c->pitch = fminf(c->pitch, 1.0f);
        }
    }
    /* Dispense chaff when the RWR reports an active missile launch. */
    if (launch_m >= 0 && j->cm_charges > 0 && j->cm_timer <= 0.0f) *cm = 1;
}

void viper_autopilot_action(ViperEnv* e, int i, int32_t* act) {
    ViperCmd c; int w, cm;
    viper_autopilot_cmd(e, i, &c, &w, &cm);
    viper_cmd_to_action(&e->jets[i], &c, w, cm, act);
}

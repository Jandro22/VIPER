/* viper_autopilot.c - the scripted tactician.  It acts ONLY through the discrete v2 interface and reads ONLY the v2
 * observation and the action masks (design doc 8.4 "script-from-obs gate"): no simulator state is visible to it.  Used as the
 * Red pilot, as the Sprint 1 mission gate and as the (Ablation 1b+) teacher prior. */
#include <math.h>
#include <string.h>
#include "viper_types.h"
#include "viper_math.h"
#include "viper_sim.h"
#include "viper_fpec.h"

#ifndef HARM_OVER
#define HARM_OVER  3500.0f
#define HARM_CLOSE 22000.0f
#define HARM_SPARE 2.5f
#endif
#define TENT(o, s) ((o) + V2_OWN_DIM + (s) * V2_ENT_DIM)

static int tbin_el(float rad) { int b = 0; float bd = 1e9f; for (int k = 0; k < VIPER_N_DEL; k++) { float d = fabsf(viper_del_rad(k) - rad); if (d < bd) { bd = d; b = k; } } return b; }
static int twpn_ok(const unsigned char* m, int s, int w) { return m[VM_WPN + s * VIPER_N_WPN + w]; }
static int tref_ok(const unsigned char* m, int s, int r) { return m[VM_REF + s * VIPER_N_REF + r]; }
static float trange(const float* p) { return p[E_RVALID] > 0.5f ? powf(10.0f, p[E_LOGR] * 6.0f) - 1.0f : 60000.0f; }

/* best slot of a type: smallest score, -1 if none.  mode 0: nearest; 1: nearest with no friendly missile on the way */
static int tpick(const float* o, const unsigned char* m, int type, int uncovered) {
    int best = -1; float bs = 1e12f;
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const float* p = TENT(o, s);
        if (p[E_VALID] < 0.5f || p[E_TYPE + type] < 0.5f || !m[VM_TGT + s]) continue;
        float sc = trange(p) + (p[E_RWR] > 0.6f ? -15000.0f : 0.0f) + (uncovered && p[E_FRINN] > 0.0f ? 1e6f : 0.0f);
        if (sc < bs) { bs = sc; best = s; }
    }
    return best;
}

static void tset(const unsigned char* m, int32_t* a, int s, int ref) {
    a[A_TGT] = s;
    a[A_REF] = tref_ok(m, s, ref) ? ref : (tref_ok(m, s, REF_TARGET_LOS) ? REF_TARGET_LOS : REF_OWN_VEL);
}

static int tbin_az(float rad) { int b = 0; float bd = 1e9f; for (int k = 0; k < VIPER_N_DAZ; k++) { float d = fabsf(viper_daz_rad(k) - rad); if (d < bd) { bd = d; b = k; } } return b; }

/* the long axis of the briefed vehicles around the strike point, as a heading relative to own ground track in (-90, 90] deg:
 * a bomb ripple only covers a column that is attacked along its length.  Returns 0 if there is no clear axis. */
static int taxis(const float* o, int strike, float* axis) {
    const float* w = TENT(o, strike);
    float wr = trange(w), wa = -w[E_ALTD] * 10000.0f, wd = sqrtf(fmaxf(wr * wr - wa * wa, 0.0f));
    float wx = wd * w[E_HCOS], wy = wd * w[E_HSIN], sxx = 0.0f, syy = 0.0f, sxy = 0.0f; int n = 0;
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const float* p = TENT(o, s);
        if (p[E_VALID] < 0.5f || p[E_TYPE + ETYPE_GROUND] < 0.5f) continue;
        float r = trange(p), a = -p[E_ALTD] * 10000.0f, d = sqrtf(fmaxf(r * r - a * a, 0.0f));
        float dx = d * p[E_HCOS] - wx, dy = d * p[E_HSIN] - wy;
        if (dx * dx + dy * dy > 110.0f * 110.0f) continue;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy; n++;
    }
    float tr = sxx + syy, df = sqrtf((sxx - syy) * (sxx - syy) + 4.0f * sxy * sxy);
    if (n < 3 || df < 0.5f * tr) return 0;
    *axis = 0.5f * atan2f(2.0f * sxy, sxx - syy);
    return 1;
}

void viper_tactician(const float* o, const unsigned char* m, int profile, int32_t* a) {
    memset(a, 0, sizeof(int32_t) * VIPER_ACT_BRANCHES);
    a[A_TGT] = VIPER_NONE_SLOT; a[A_REF] = tref_ok(m, VIPER_NONE_SLOT, REF_WAYPOINT) ? REF_WAYPOINT : REF_OWN_VEL;
    a[A_DAZ] = VIPER_DAZ_ZERO; a[A_DEL] = VIPER_DEL_ZERO; a[A_GFRAC] = 2; a[A_SPEED] = SPD_440; a[A_FLOOR] = profile == 2 ? 0 : 1;
    float alt = o[O_MSL] * 15000.0f, keas = o[O_KEAS] * 700.0f;
    int prev_pump = o[O_PREV_REF + REF_PUMP] > 0.5f;

    /* ground, landing and departure */
    if (o[O_WOW] > 0.5f) {
        if (o[O_ATC + 1] > 0.5f) a[A_SPEED] = SPD_MAXAB;
        else a[A_SPEED] = m[VM_SPEED + SPD_VREF] ? SPD_VREF : SPD_340;
        return;
    }
    if (o[O_ILSV] > 0.5f && (o[O_ATC + 2] > 0.5f || o[O_ATC + 3] > 0.5f)) { a[A_REF] = REF_ILS; a[A_SPEED] = SPD_VREF; a[A_GFRAC] = 1; a[A_FLOOR] = 0; return; }
    if (o[O_ATC + 1] > 0.5f) { a[A_GFRAC] = 1; a[A_FLOOR] = 0; return; }

    /* missile / SAM launch defence: beam it, terrain-aware side from the FCC, dispense late */
    int msl = -1; float urg = 1.0f / 35.0f;
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const float* p = TENT(o, s);
        if (p[E_VALID] > 0.5f && p[E_TYPE + ETYPE_MISSILE_IN] > 0.5f && p[E_TTI] > urg) { urg = p[E_TTI]; msl = s; }
    }
    int sam_launch = -1;
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const float* p = TENT(o, s);
        if (p[E_VALID] > 0.5f && p[E_TYPE + ETYPE_SAM] > 0.5f && p[E_EMODE + 3] > 0.5f) sam_launch = s;
    }
    if (msl >= 0) {
        int s = (sam_launch >= 0 && twpn_ok(m, sam_launch, VWPN_HARM)) ? sam_launch : msl;
        const float* p = TENT(o, s);
        int prefl = p[E_NOTCHL] > p[E_NOTCHR];                                       /* smaller turn: larger body-x component */
        if (p[E_NLCLR] > 0.5f && p[E_NRCLR] < 0.5f) prefl = 1;
        if (p[E_NRCLR] > 0.5f && p[E_NLCLR] < 0.5f) prefl = 0;
        if (o[O_PREV_REF + REF_NOTCH_L] > 0.5f && p[E_NLCLR] > 0.5f) prefl = 1;
        if (o[O_PREV_REF + REF_NOTCH_R] > 0.5f && p[E_NRCLR] > 0.5f) prefl = 0;
        tset(m, a, s, prefl ? REF_NOTCH_L : REF_NOTCH_R);
        if (s == sam_launch && twpn_ok(m, s, VWPN_HARM)) a[A_WPN] = VWPN_HARM;
        a[A_SPEED] = SPD_MAXAB; a[A_GFRAC] = 3;
        if (urg > 1.0f / 14.0f && m[VM_CM + VCM_BOTH]) a[A_CM] = VCM_BOTH;
        return;
    }

    /* air combat */
    int air = tpick(o, m, ETYPE_HOSTILE_AIR, 0);
    int sam = tpick(o, m, ETYPE_SAM, 1);
    int harm = o[O_INV + 2] > 0.01f, bombs = o[O_INV + 3] > 0.01f;
    int strike = -1;
    for (int s = 0; s < VIPER_N_SLOTS; s++) {
        const float* p = TENT(o, s);
        if (p[E_VALID] > 0.5f && p[E_TYPE + ETYPE_WAYPOINT] > 0.5f && p[E_ASSIGNED] > 0.5f) strike = s;
    }
    if (strike >= 0 && !bombs) {
        int ground = 0;
        for (int s = 0; s < VIPER_N_SLOTS; s++) if (TENT(o, s)[E_VALID] > 0.5f && TENT(o, s)[E_TYPE + ETYPE_GROUND] > 0.5f) ground = 1;
        if (ground) { tset(m, a, strike, REF_PUMP); a[A_SPEED] = SPD_540; if (alt < 6000.0f) a[A_DEL] = VIPER_DEL_ZERO + 1; return; }   /* Winchester: egress, never overfly */
        strike = -1;
    }
    if (air >= 0 && (trange(TENT(o, air)) < 15000.0f || (strike < 0 && !(harm && sam >= 0)))) {
        const float* p = TENT(o, air);
        float r = trange(p), shoot = profile == 1 ? 0.2f : 0.35f;
        tset(m, a, air, REF_TARGET_LOS);
        if (twpn_ok(m, air, VWPN_GUN)) a[A_WPN] = VWPN_GUN;
        else if (twpn_ok(m, air, VWPN_IR) && p[E_PK_IR] > 0.3f) a[A_WPN] = VWPN_IR;
        else if (twpn_ok(m, air, VWPN_AAM) && p[E_PK_AAM] > shoot && !(profile == 3 && r < 12000.0f)) a[A_WPN] = VWPN_AAM;
        else if (twpn_ok(m, air, VWPN_AAM) && r < 14000.0f && p[E_PK_AAM] > 0.15f) a[A_WPN] = VWPN_AAM;
        int supporting = o[O_NOWN] > 0.0f && o[O_SUPREQ] > 0.5f && r > 12000.0f;
        if (supporting && o[O_FIRE + FS_DWELL] < 0.5f) {                     /* crank: 40 deg off, keeping it inside the gimbal */
            int right = p[E_HSIN] > 0.0f;
            if (tref_ok(m, air, REF_CRANK_L)) tset(m, a, air, right ? REF_CRANK_L : REF_CRANK_R);
            else { tset(m, a, air, REF_TARGET_LOS); a[A_DAZ] = right ? VIPER_DAZ_ZERO - 3 : VIPER_DAZ_ZERO + 3; }
        }
        else if (r < 8000.0f) {
            tset(m, a, air, REF_LEAD); a[A_GFRAC] = 4;
            if (r < 2500.0f && p[E_CLOSURE] > 0.2f) a[A_DEL] = VIPER_DEL_ZERO + 3;                 /* high yo-yo: trade speed for angle */
            else if (keas < 330.0f && p[E_CLOSURE] < 0.0f && o[O_AGL] > 0.3f) a[A_DEL] = VIPER_DEL_ZERO - 3;   /* low yo-yo */
        } else { a[A_SPEED] = SPD_640; if (profile == 1) a[A_DEL] = VIPER_DEL_ZERO + 1; if (p[E_PK_AAM] > 0.05f) a[A_SPEED] = SPD_MAXAB; }
        if ((r < 1200.0f && p[E_CLOSURE] > 0.1f) || (r < 350.0f && a[A_WPN] != VWPN_GUN)) {
            /* merge deconfliction: both aircraft offset to their own right and the higher one goes over the lower one */
            a[A_REF] = REF_TARGET_LOS; a[A_DAZ] = VIPER_DAZ_ZERO + 3;
            a[A_DEL] = p[E_ALTD] > 0.0f ? VIPER_DEL_ZERO - 3 : VIPER_DEL_ZERO + 3;
        }
        if (keas < 330.0f && o[O_VZ] * 150.0f > 0.6f * o[O_MACH] * 300.0f) {       /* steep and slow: bring the nose down before the zoom runs out */
            tset(m, a, air, REF_OWN_VEL); a[A_DEL] = VIPER_DEL_ZERO - 3; a[A_GFRAC] = 4;
        }
        if (keas < 300.0f) a[A_SPEED] = SPD_MAXAB;
        return;
    }

    /* SEAD: nose-on ingress 4.5 km above the site, shoot whenever the fire control allows, egress inside 14 km until 30 km */
    if (sam >= 0 && harm && strike < 0) {
        int shot = -1; float br = 1e12f;
        for (int s = 0; s < VIPER_N_SLOTS; s++) {
            /* shots with a good chance: line of sight and either height over the site for the loft or a short range; take
             * anything inside 18 km (with a spare round, inside 30 km) */
            const float* q = TENT(o, s);
            float rq = trange(q), over = -q[E_ALTD] * 10000.0f;
            int good = (q[E_TMASK] < 0.5f && (over > HARM_OVER || rq < HARM_CLOSE)) || rq < 18000.0f ||
                       (o[O_INV + 2] * 6.0f > HARM_SPARE && rq < 30000.0f);
            if (twpn_ok(m, s, VWPN_HARM) && good && rq < 45000.0f && rq < br) { br = rq; shot = s; }
        }
        const float* p = TENT(o, sam);
        float r = trange(p);
        if (shot >= 0) a[A_WPN] = VWPN_HARM;
        if (r < 14000.0f || (prev_pump && r < 30000.0f)) {
            tset(m, a, shot >= 0 ? shot : sam, REF_PUMP); a[A_SPEED] = SPD_540;
            if (alt > 7500.0f) a[A_DEL] = VIPER_DEL_ZERO - 1;
            return;
        }
        int f = shot >= 0 ? shot : sam;
        p = TENT(o, f);
        float site = alt + p[E_ALTD] * 10000.0f;
        float want = vclampf(site + 4500.0f, 4000.0f, 9000.0f);
        float gam = vclampf((want - alt) * 0.00012f, -0.25f, 0.22f);
        tset(m, a, f, REF_TARGET_LOS);
        a[A_DEL] = tbin_el(gam - p[E_ELEV] * 1.5707963f);
        return;
    }

    /* CAS: CCRP the briefed strike point from above the AAA; go around for another pass if the release point is behind */
    if (strike >= 0) {
        const float* p = TENT(o, strike);
        float r = trange(p), above = -p[E_ALTD] * 10000.0f;                  /* height over the strike point */
        float hd = sqrtf(fmaxf(r * r - above * above, 0.0f));
        float V = 600.0f * sqrtf(o[O_VAIR] * o[O_VAIR] + o[O_VAIR + 1] * o[O_VAIR + 1] + o[O_VAIR + 2] * o[O_VAIR + 2]);
        float standoff = V * sqrtf(2.0f * fmaxf(above, 200.0f) / 9.81f);     /* ballistic release distance, drag neglected */
        float gam = vclampf((4600.0f - above) * 0.00025f, -0.20f, 0.33f);
        float pump_ref = vclampf(-p[E_ELEV] * 1.5707963f, -0.1745f, 0.0873f);   /* climb angle already in the PUMP cue */
        standoff = fminf(standoff, V * 38.0f);
        int behind = p[E_HCOS] < 0.2f, armed = o[O_RIPPLE] > 0.01f;
        int passed = p[E_CCIPA] > 0.5f, off_line = fabsf(p[E_CCIPC]) > 0.4f && fabsf(p[E_CCIPA]) < 1.0f && hd < standoff + 1500.0f;
        int too_low = above < 3800.0f && hd < standoff + 1000.0f;           /* AAA reaches 3.5 km slant */
        a[A_SPEED] = SPD_340;
        /* extend away until the release point can be set up again (further if still climbing above the flak) */
        int extend = prev_pump ? (hd < standoff + 3500.0f || (above < 4100.0f && hd < standoff + 7000.0f))
                               : ((behind || passed || off_line || too_low) && hd < standoff + 1500.0f);
        if (!armed && extend) {
            tset(m, a, strike, REF_PUMP); a[A_SPEED] = SPD_440;
            a[A_DEL] = tbin_el(gam - pump_ref);
            float ax;
            if (hd > 2500.0f && taxis(o, strike, &ax)) {            /* extend back down the target axis */
                float brg = atan2f(p[E_HSIN], p[E_HCOS]);
                if (cosf(ax - brg) < 0.0f) ax += 3.14159265f;       /* run-in direction nearer to "towards the target" */
                float yc = hd * sinf(brg - ax);                     /* + : the target line passes to the right of us */
                float want = ax + 3.14159265f + vclampf(-yc / 3000.0f, -0.8f, 0.8f);
                float off = want - (brg + 3.14159265f);
                off = atan2f(sinf(off), cosf(off));
                a[A_DAZ] = tbin_az(vclampf(off, -0.7f, 0.7f));
            }
            return;
        }
        tset(m, a, strike, REF_CCIP);
        {
            float ax;
            if (!armed && hd > standoff + 1200.0f && taxis(o, strike, &ax)) {   /* intercept the target axis before the release run */
                float brg = atan2f(p[E_HSIN], p[E_HCOS]);
                if (cosf(ax - brg) < 0.0f) ax += 3.14159265f;
                float yc = hd * sinf(brg - ax);
                float want = ax + atanf(yc / fmaxf(0.5f * (hd - standoff), 1500.0f));
                float off = want - brg;
                off = atan2f(sinf(off), cosf(off));
                a[A_DAZ] = tbin_az(vclampf(off, -0.7f, 0.7f));
            }
        }
        /* altitude is adjusted only far out; the release run itself is flown steady */
        if (!armed && hd > standoff + 2500.0f) a[A_DEL] = tbin_el(gam);
        if (above < 4000.0f) a[A_SPEED] = SPD_440;
        if (twpn_ok(m, strike, VWPN_BOMB) && !behind && above > 3600.0f && (armed || hd < standoff + 3000.0f)) a[A_WPN] = VWPN_BOMB;
        return;
    }
    if (sam >= 0 && !harm) { tset(m, a, sam, REF_PUMP); if (alt > 7500.0f) a[A_DEL] = VIPER_DEL_ZERO - 1; return; }
}

void viper_autopilot_action(ViperEnv* e, int i, int32_t* act) {
    float obs[VIPER_OBS_DIM];                                       /* the writer fills the extension too */
    unsigned char mask[VIPER_MASK_DIM];
    viper_env_write_obs_agent(e, i, 0, obs, mask);
    viper_tactician(obs, mask, e->jets[i].team == 1 ? e->red_profile : 0, act);
}

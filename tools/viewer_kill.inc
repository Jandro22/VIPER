/* viewer_kill.inc - included by viewer_fx.inc: multi-stage kills.  A pressure ring and an over-bright fireball, burning
 * metal thrown out radially, then the crippled airframe tumbling away on a thick black trail for a few seconds until it
 * bursts again, in the air or where it meets the mountain or the sea.  Everything advances with fx_update, so the live
 * game, the slow-motion kill camera and the 3D replay share it. */
#define NWRECK 24
#define NCHUNK 192
#define NSHOCK 32
#define WRECK_LIFE 4.4f
typedef struct { int used, flying, victim, water; Vec3 pos, vel; Quat q; Vec3 spin; float age, emit, column, column_emit; } Wreck;
typedef struct { Vec3 pos, vel; float age, life, emit, size; } Chunk;
typedef struct { Vector3 p; float age, size; int used; } Shock;
static Wreck wrecks[NWRECK];
static Chunk chunks[NCHUNK];
static Shock shocks[NSHOCK];
static int wreck_next, chunk_next, shock_next;
static int g_fx_silent;                          /* replay seek warm-up: rebuild the picture without replaying the bangs */
static float g_boom_age = 99.0f;
static Vector3 g_boom_pos;

static void kill_reset(void) {
    memset(wrecks, 0, sizeof wrecks); memset(chunks, 0, sizeof chunks); memset(shocks, 0, sizeof shocks);
    wreck_next = chunk_next = shock_next = 0; g_boom_age = 99.0f;
}

static float surface_alt(Vec3 p) { return fmaxf(viper_ground_height(&env.world, p.x, p.y), g_water_level); }

static Vector3 random_dir(void) {
    float z = frnd(-1, 1), a = frnd(0, 6.2831853f), r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    return (Vector3){ r * cosf(a), z, r * sinf(a) };
}

static void shock_add(Vector3 p, float size) {
    shocks[shock_next] = (Shock){ p, 0, size, 1 }; shock_next = (shock_next + 1) % NSHOCK;
}

static void fx_hit_burst(Vector3 p) {
    for (int k = 0; k < 18; k++) {
        Vector3 v = Vector3Scale(random_dir(), frnd(20, 75));
        Bill* b = fx_emit(BK_SPARK, p, v, frnd(.25f, .8f), 1.0f, .3f, WHITE, 2.0f);
        b->dir = norm3(v); b->stretch = 7.0f;
    }
    for (int k = 0; k < 7; k++) fx_emit(BK_FIRE, p, Vector3Scale(random_dir(), frnd(4, 16)), frnd(.25f, .55f), 2.5f, 8.0f, WHITE, 1.0f);
    for (int k = 0; k < 6; k++) fx_emit(BK_SMOKE, p, Vector3Scale(random_dir(), frnd(2, 9)), frnd(1.5f, 3.0f), 3.0f, 11.0f, (Color){ 60, 57, 55, 255 }, .7f);
    fx_emit(BK_GLOW, p, (Vector3){ 0 }, .16f, 8.0f, 14.0f, (Color){ 255, 224, 170, 255 }, 3.0f);
}

static void fx_fireball(Vector3 p, float s, Vector3 carry) {
    fx_emit(BK_GLOW, p, Vector3Scale(carry, .5f), .20f, 26 * s, 62 * s, (Color){ 255, 250, 236, 255 }, 9.0f);   /* blinding core */
    fx_emit(BK_GLOW, p, Vector3Scale(carry, .4f), .75f, 20 * s, 48 * s, (Color){ 255, 160, 70, 255 }, 3.2f);
    for (int k = 0; k < 44; k++) {
        Vector3 v = Vector3Add(Vector3Scale(carry, frnd(.2f, .55f)), Vector3Scale(random_dir(), frnd(6, 46) * s));
        fx_emit(BK_FIRE, p, v, frnd(.45f, 1.35f), frnd(6, 12) * s, frnd(20, 34) * s, WHITE, 1.15f);
    }
    for (int k = 0; k < 28; k++) {
        Vector3 v = Vector3Add(Vector3Scale(carry, frnd(.1f, .35f)), Vector3Scale(random_dir(), frnd(5, 26) * s));
        fx_emit(BK_SMOKE, p, v, frnd(4.0f, 8.5f), 8 * s, frnd(30, 52) * s, (Color){ 52, 47, 44, 255 }, .82f);
    }
}

static void wreck_impact(Wreck* w) {
    w->flying = 0;
    float ground = viper_ground_height(&env.world, w->pos.x, w->pos.y);
    w->water = g_water_level > ground;
    w->pos.z = -(fmaxf(ground, g_water_level) + 2.0f);
    Vector3 p = ned2r(w->pos);
    if (w->water) {
        for (int k = 0; k < 70; k++) {
            Vector3 v = { frnd(-22, 22), frnd(12, 72), frnd(-22, 22) };
            fx_emit(BK_SMOKE, p, v, frnd(1.8f, 4.2f), 4.0f, frnd(14, 26), (Color){ 235, 242, 246, 255 }, .75f);
        }
        for (int k = 0; k < 10; k++) fx_emit(BK_FIRE, p, (Vector3){ frnd(-14, 14), frnd(4, 22), frnd(-14, 14) }, frnd(.3f, .8f), 5, 16, WHITE, 1.0f);
        w->column = 3.5f;
    } else {
        Vector3 lift = { p.x, p.y + 10.0f, p.z };
        fx_fireball(lift, 1.25f, (Vector3){ 0, 38, 0 });
        for (int k = 0; k < 40; k++) {
            Vector3 v = { frnd(-55, 55), frnd(15, 85), frnd(-55, 55) };
            Bill* b = fx_emit(BK_SPARK, lift, v, frnd(.8f, 2.0f), 1.6f, .4f, WHITE, 2.0f);
            b->dir = norm3(v); b->stretch = 9.0f;
        }
        w->column = 9.0f;
    }
    shock_add((Vector3){ p.x, p.y + 4.0f, p.z }, .75f);
    g_boom_age = 0; g_boom_pos = p;
    if (!g_fx_silent) audio_explosion(w->pos, g_listener);
}

/* returns the wreck slot, so the kill camera can follow it */
static int kill_spawn(Vec3 pos, Vec3 vel, Quat q, int livery, int victim) {
    (void)livery;
    int slot = wreck_next; wreck_next = (wreck_next + 1) % NWRECK;
    Wreck* w = &wrecks[slot];
    *w = (Wreck){ 0 };
    w->used = 1; w->flying = 1; w->victim = victim; w->pos = pos; w->vel = v3scale(vel, 0.86f); w->q = q;
    float sgn = frnd(0, 1) < .5f ? -1.0f : 1.0f;
    w->spin = v3(sgn * frnd(3.2f, 6.0f), frnd(-1.5f, 1.5f), frnd(-1.1f, 1.1f));
    Vector3 p = ned2r(pos), carry = ned2r(vel);
    fx_fireball(p, 1.0f, carry);
    shock_add(p, 1.0f);
    for (int k = 0; k < 90; k++) {                                              /* radial burning-metal streaks */
        Vector3 v = Vector3Add(Vector3Scale(carry, .35f), Vector3Scale(random_dir(), frnd(55, 210)));
        Bill* b = fx_emit(BK_SPARK, p, v, frnd(.5f, 1.7f), frnd(.9f, 1.9f), .3f, WHITE, 2.4f);
        b->dir = norm3(v); b->stretch = frnd(8, 18);
    }
    for (int k = 0; k < 14; k++) {
        Vector3 v = Vector3Add(Vector3Scale(carry, .55f), Vector3Scale(random_dir(), frnd(30, 95)));
        chunks[chunk_next] = (Chunk){ pos, v3(-v.z, v.x, -v.y), 0, frnd(1.6f, 3.6f), 0, frnd(.5f, 1.5f) };
        chunk_next = (chunk_next + 1) % NCHUNK;
    }
    g_boom_age = 0; g_boom_pos = p;
    if (!g_fx_silent) audio_explosion(pos, g_listener);
    if (-pos.z <= surface_alt(pos) + 25.0f) wreck_impact(w);
    return slot;
}

static void kill_update(float dt) {
    g_boom_age += dt;
    for (int i = 0; i < NSHOCK; i++) if (shocks[i].used && (shocks[i].age += dt) > 1.15f) shocks[i].used = 0;
    for (int i = 0; i < NCHUNK; i++) {
        Chunk* c = &chunks[i];
        if (c->life <= 0 || c->age >= c->life) continue;
        c->age += dt; c->emit -= dt;
        c->vel.z += 9.81f * dt; c->vel = v3scale(c->vel, expf(-.55f * dt));
        c->pos = v3add(c->pos, v3scale(c->vel, dt));
        if (-c->pos.z <= surface_alt(c->pos)) { c->life = 0; continue; }
        if (c->emit <= 0) {
            c->emit = .035f;
            float fade = 1.0f - c->age / c->life;
            fx_emit(BK_FIRE, ned2r(c->pos), (Vector3){ 0 }, .22f, c->size * 2.2f * fade, c->size * .6f, WHITE, 1.0f);
            fx_emit(BK_SMOKE, ned2r(c->pos), (Vector3){ frnd(-1, 1), 1, frnd(-1, 1) }, 2.2f, c->size * 1.2f, c->size * 6.0f, (Color){ 55, 50, 47, 255 }, .55f * fade);
        }
    }
    for (int i = 0; i < NWRECK; i++) {
        Wreck* w = &wrecks[i];
        if (!w->used) continue;
        if (w->flying) {
            w->age += dt;
            Vec3 before = w->pos;
            w->vel.z += 9.81f * dt; w->vel = v3scale(w->vel, expf(-.30f * dt));
            w->pos = v3add(w->pos, v3scale(w->vel, dt));
            Quat a = w->q; Vec3 s = w->spin; float h = .5f * dt;                 /* q' = q + q * (0, body rates) dt / 2 */
            Quat n = qmake(a.w + h * (-a.x * s.x - a.y * s.y - a.z * s.z), a.x + h * (a.w * s.x + a.y * s.z - a.z * s.y),
                           a.y + h * (a.w * s.y + a.z * s.x - a.x * s.z), a.z + h * (a.w * s.z + a.x * s.y - a.y * s.x));
            float len = sqrtf(n.w * n.w + n.x * n.x + n.y * n.y + n.z * n.z) + 1e-9f;
            w->q = qmake(n.w / len, n.x / len, n.y / len, n.z / len);
            w->emit -= dt;
            while (w->emit <= 0) {
                float f = vclampf(1.0f + w->emit / fmaxf(dt, 1e-4f), 0.0f, 1.0f);
                Vector3 p = ned2r(v3add(before, v3scale(v3sub(w->pos, before), f)));
                fx_emit(BK_SMOKE, p, (Vector3){ frnd(-2, 2), frnd(0, 3), frnd(-2, 2) }, frnd(5.0f, 7.0f), frnd(3.0f, 4.5f), frnd(17, 25), (Color){ 21, 19, 19, 255 }, .93f);
                fx_emit(BK_FIRE, p, (Vector3){ frnd(-4, 4), frnd(-2, 4), frnd(-4, 4) }, frnd(.18f, .40f), frnd(3.0f, 5.5f), 1.5f, WHITE, 1.2f);
                if (frnd(0, 1) < .55f) {
                    Vector3 v = Vector3Add(Vector3Scale(ned2r(w->vel), .55f), Vector3Scale(random_dir(), frnd(8, 34)));
                    fx_emit(BK_SPARK, p, v, frnd(.7f, 1.7f), .85f, .25f, ORANGE, 1.8f);          /* embers */
                }
                w->emit += .016f;
            }
            if (-w->pos.z <= surface_alt(w->pos) + 3.0f) wreck_impact(w);
            else if (w->age >= WRECK_LIFE) {                                    /* the fuel goes: secondary airburst */
                w->flying = 0; w->column = 0;
                Vector3 p = ned2r(w->pos);
                fx_fireball(p, .85f, Vector3Scale(ned2r(w->vel), .6f)); shock_add(p, .7f);
                g_boom_age = 0; g_boom_pos = p;
                if (!g_fx_silent) audio_explosion(w->pos, g_listener);
            }
        } else if (w->column > 0) {
            w->column -= dt; w->column_emit -= dt;
            if (w->column_emit <= 0) {
                w->column_emit = .09f;
                Vector3 p = ned2r(w->pos);
                if (w->water) fx_emit(BK_SMOKE, p, (Vector3){ frnd(-4, 4), frnd(3, 9), frnd(-4, 4) }, 3.0f, 5, 20, (Color){ 220, 228, 232, 255 }, .4f);
                else {
                    fx_emit(BK_SMOKE, p, (Vector3){ frnd(-3, 3), frnd(14, 26), frnd(-3, 3) }, 8.0f, 7, 44, (Color){ 30, 27, 26, 255 }, .85f);
                    fx_emit(BK_FIRE, p, (Vector3){ frnd(-5, 5), frnd(3, 12), frnd(-5, 5) }, .7f, 8, 3, WHITE, 1.0f);
                }
            }
        }
    }
}

/* an orbiting eye that always sees the wreck: the aim point stays above the surface and the eye climbs over any ridge
 * between them (a jet that flew into a mountainside used to leave the camera staring into the rock) */
static void kill_frame_wreck(Vector3* at, Vector3* eye) {
    Vec3 a = v3(-at->z, at->x, -at->y);
    at->y = fmaxf(at->y, fmaxf(viper_ground_height(&env.world, a.x, a.y), g_water_level) + 14.0f);
    Vec3 e = v3(-eye->z, eye->x, -eye->y);
    eye->y = fmaxf(eye->y, fmaxf(viper_ground_height(&env.world, e.x, e.y), g_water_level) + 30.0f);
    for (int k = 0; k < 24; k++) {
        int clear = 1;
        for (int s = 1; s < 16 && clear; s++) {
            Vector3 p = Vector3Lerp(*at, *eye, s / 16.0f);
            clear = p.y > viper_ground_height(&env.world, -p.z, p.x) + 4.0f;
        }
        if (clear) return;
        eye->y += 35.0f;
    }
}

static void kill_draw_wrecks(Vector3 camera) {
    for (int i = 0; i < NWRECK; i++) if (wrecks[i].used && wrecks[i].flying) {
        Pose pose = { wrecks[i].pos, wrecks[i].q };
        g_livery_override = LIV_CHARRED;
        draw_jet(&pose, aircraft_scale(ned2r(pose.pos), camera), NULL);
        g_livery_override = -1;
    }
}

static void ring_strip(Vector3 c, Vector3 ax, Vector3 ay, float r, float width, Color col) {
    const int N = 72;
    const float radius[3] = { r - width, r, r + width * .22f };
    const unsigned char alpha[3] = { 0, col.a, 0 };
    rlBegin(RL_TRIANGLES);
    for (int k = 0; k < N; k++) {
        float a0 = 6.2831853f * k / N, a1 = 6.2831853f * (k + 1) / N;
        Vector3 d0 = Vector3Add(Vector3Scale(ax, cosf(a0)), Vector3Scale(ay, sinf(a0)));
        Vector3 d1 = Vector3Add(Vector3Scale(ax, cosf(a1)), Vector3Scale(ay, sinf(a1)));
        for (int b = 0; b < 2; b++) {
            Vector3 p00 = Vector3Add(c, Vector3Scale(d0, radius[b])), p01 = Vector3Add(c, Vector3Scale(d0, radius[b + 1]));
            Vector3 p10 = Vector3Add(c, Vector3Scale(d1, radius[b])), p11 = Vector3Add(c, Vector3Scale(d1, radius[b + 1]));
            #define RV(p, a) do { rlColor4ub(col.r, col.g, col.b, a); rlVertex3f((p).x, (p).y, (p).z); } while (0)
            RV(p00, alpha[b]); RV(p10, alpha[b]); RV(p11, alpha[b + 1]);
            RV(p00, alpha[b]); RV(p11, alpha[b + 1]); RV(p01, alpha[b + 1]);
            #undef RV
        }
    }
    rlEnd();
}

/* translucent pressure rings, drawn additively with the other hot effects */
static void kill_draw_shocks(Vector3 right, Vector3 up) {
    for (int i = 0; i < NSHOCK; i++) if (shocks[i].used) {
        const Shock* s = &shocks[i];
        float k = vclampf(s->age / 1.15f, 0, 1), r = s->size * (7.0f + 165.0f * (1.0f - expf(-3.1f * s->age)));
        float fade = (1.0f - k) * (1.0f - k);
        ring_strip(s->p, right, up, r, 4.0f * s->size + r * .20f, (Color){ 255, 228, 196, (unsigned char)(150 * fade) });
        ring_strip(s->p, (Vector3){ 1, 0, 0 }, (Vector3){ 0, 0, 1 }, r * 1.18f, 3.0f + r * .09f, (Color){ 200, 224, 255, (unsigned char)(80 * fade) });
    }
}

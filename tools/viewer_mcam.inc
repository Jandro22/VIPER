/* viewer_mcam.inc - included by viewer_game.inc: hold Space after a launch to ride behind your newest live missile.
 * A tap only fires.  The camera eases in once Space has been held (and the missile has flown) MC_HOLD seconds, eases back
 * on release, and returns by itself MC_LINGER seconds after the hit or miss.  While it is up the Instructor holds the jet in
 * gentle level flight. */
#define MC_HOLD 0.22f
#define MC_LINGER 0.6f
static struct {
    int engaged, slot, serial, latched, outcome;      /* outcome: 0 in flight, 1 hit, 2 miss */
    float hold, blend, after, min_range, range, shake_t;
    Vec3 pos, dir, impact;
    Camera3D view;
} mc;
static int mc_serial[VIPER_MAX_MISSILES], mc_serial_next;
static int g_test_space;                               /* --shot mslcam holds the key without a keyboard */

static void mc_reset(void) { memset(&mc, 0, sizeof mc); memset(mc_serial, 0, sizeof mc_serial); mc_serial_next = 0; }
static void mc_note_launch(int m) { mc_serial[m] = ++mc_serial_next; }
static int mc_newest(void) {
    int best = -1, serial = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (env.missiles[m].active && env.missiles[m].owner == 0 && env.missiles[m].team == env.jets[0].team &&
            env.missiles[m].type != MSL_BOMB && mc_serial[m] > serial) { best = m; serial = mc_serial[m]; }
    return best;
}
static int mc_flying(void) { return mc.engaged; }

static void mc_update(float dt) {
    int held = (IsKeyDown(KEY_SPACE) || g_test_space) && !g_spectate && g_state == ST_PLAYING;
    if (!held) { mc.hold = 0; mc.latched = 0; mc.engaged = 0; }
    else mc.hold += dt;
    if (held && !mc.engaged && !mc.latched && mc.hold >= MC_HOLD && env.jets[0].alive) {
        int m = mc_newest();
        if (m >= 0 && env.missiles[m].age >= MC_HOLD) {
            mc.engaged = 1; mc.slot = m; mc.serial = mc_serial[m]; mc.after = -1.0f; mc.min_range = 1e30f; mc.outcome = 0;
            mc.pos = g_mrender[m]; mc.dir = v3scale(env.missiles[m].vel, 1.0f / fmaxf(v3len(env.missiles[m].vel), 1.0f));
        }
    }
    if (mc.engaged) {
        const MissileState* ms = &env.missiles[mc.slot];
        int alive = ms->active && mc_serial[mc.slot] == mc.serial && ms->owner == 0;
        if (mc.after < 0.0f) {
            int t = alive ? ms->target : -1;
            if (alive) {
                mc.pos = g_mrender[mc.slot];
                mc.dir = v3scale(ms->vel, 1.0f / fmaxf(v3len(ms->vel), 1.0f));
                if (t >= 0 && t < VIPER_MAX_JETS) {
                    mc.range = v3len(v3sub(env.jets[t].rb.pos, mc.pos));
                    mc.impact = env.jets[t].rb.pos;
                    if (mc.range < mc.min_range) mc.min_range = mc.range;
                    else if (mc.range > mc.min_range + 180.0f && mc.min_range < 1500.0f) { mc.after = 0; mc.outcome = 2; mc.impact = mc.pos; }
                    if (!env.jets[t].alive) { mc.after = 0; mc.outcome = 1; }
                }
            } else {
                mc.after = 0;
                mc.outcome = mc.min_range < 250.0f ? 1 : 2;
                if (mc.outcome == 2) mc.impact = mc.pos;
            }
        } else {
            mc.after += dt;
            if (mc.after >= MC_LINGER) { mc.engaged = 0; mc.latched = 1; }
        }
    }
    float want = mc.engaged ? 1.0f : 0.0f;
    mc.blend += (want - mc.blend) * (1.0f - expf(-dt * (mc.engaged ? 7.0f : 13.0f)));
    if (fabsf(mc.blend - want) < 0.004f) mc.blend = want;
    mc.shake_t += dt;
}

/* blend the missile view over whatever the chase rig produced this frame */
static void mc_apply(Camera3D* cam) {
    if (mc.blend <= 0.0f) return;
    if (mc.engaged) {
        Vector3 p = ned2r(mc.pos), d = norm3(ned2r(mc.dir));
        Vector3 side = norm3(Vector3CrossProduct(d, (Vector3){ 0, 1, 0 })), up = Vector3CrossProduct(side, d);
        Camera3D v = *cam;
        if (mc.after < 0.0f) {
            const MissileState* ms = &env.missiles[mc.slot];
            float young = 1.0f - vclampf((ms->age - 0.3f) / 1.1f, 0.0f, 1.0f); young *= young;   /* off the rail: stand clear of our own jet */
            v.position = Vector3Add(Vector3Subtract(p, Vector3Scale(d, 8.6f)), Vector3Add(Vector3Scale(up, 2.0f + 7.0f * young), Vector3Scale(side, 1.7f + 15.0f * young)));
            v.target = Vector3Add(p, Vector3Scale(d, 70.0f - 55.0f * young));
            float amp = ms->age < ms->burn_t ? 0.11f : 0.025f, s = mc.shake_t * 91.0f;     /* rocket motor buzz */
            Vector3 j = Vector3Add(Vector3Scale(up, amp * sinf(s * 1.31f)), Vector3Scale(side, amp * .8f * sinf(s)));
            v.position = Vector3Add(v.position, j); v.target = Vector3Add(v.target, Vector3Scale(j, 1.6f));
        } else {
            Vector3 hit = ned2r(mc.impact);
            float back = 95.0f + 60.0f * mc.after;
            v.position = Vector3Add(Vector3Subtract(hit, Vector3Scale(d, back)), Vector3Add(Vector3Scale(up, 26.0f), Vector3Scale(side, 22.0f)));
            v.target = hit;
        }
        v.up = (Vector3){ 0, 1, 0 }; v.fovy = 68.0f;
        mc.view = v;
    }
    float w = mc.blend * mc.blend * (3.0f - 2.0f * mc.blend);
    cam->position = Vector3Lerp(cam->position, mc.view.position, w);
    cam->target = Vector3Lerp(cam->target, mc.view.target, w);
    cam->up = norm3(Vector3Lerp(cam->up, mc.view.up, w));
    cam->fovy += (mc.view.fovy - cam->fovy) * w;
}

static void mc_overlay(void) {
    if (mc.blend <= 0.01f) return;
    int W = GetScreenWidth(), H = GetScreenHeight();
    unsigned char a = (unsigned char)(150 * mc.blend);
    Color dark = { 2, 6, 12, a }, clear = { 2, 6, 12, 0 };
    DrawRectangleGradientH(0, 0, W / 5, H, dark, clear); DrawRectangleGradientH(W - W / 5, 0, W / 5, H, clear, dark);
    DrawRectangleGradientV(0, 0, W, H / 5, dark, clear); DrawRectangleGradientV(0, H - H / 5, W, H / 5, clear, dark);
    if (!mc.engaged) return;
    const char* text = mc.after < 0.0f ? TextFormat("MSL CAM // %.1f KM", mc.range * 0.001f)
                       : mc.outcome == 1 ? "MSL CAM // HIT" : "MSL CAM // MISS";
    Color ink = mc.after >= 0.0f && mc.outcome == 1 ? (Color){ 255, 88, 66, 255 } : (Color){ 240, 244, 248, 255 };
    int w = MeasureText(text, 24);
    DrawRectangle(W / 2 - w / 2 - 18, H - 118, w + 36, 42, (Color){ 4, 9, 16, 170 });
    DrawLine(W / 2 - w / 2 - 18, H - 118, W / 2 + w / 2 + 18, H - 118, Fade(ink, .8f));
    DrawText(text, W / 2 - w / 2, H - 109, 24, ink);
    const char* name = env.missiles[mc.slot].type == MSL_AMRAAM ? "AIM-120" : "AIM-9X";
    DrawText(TextFormat("%s  |  RELEASE [SPACE] TO RETURN", name), W / 2 - MeasureText(TextFormat("%s  |  RELEASE [SPACE] TO RETURN", name), 12) / 2, H - 70, 12, Fade(RAYWHITE, .75f));
}

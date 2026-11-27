/* viewer_fly.inc - included by viper_viewer.c: the player-flown jet (War Thunder style mouse aim, core/src/viper_mouseaim.c),
 * its HUD, and instanced lit-cube particles (smoke trails, fire, debris).
 *
 * Fly mode (F, or --fly):  mouse = aim circle | W/S pitch, A/D roll, Q/E rudder overrides | Shift/Ctrl throttle (past 100 %
 * = afterburner) | hold C = free look | LMB fire | RMB next target | 1-5 AMRAAM / AIM-9X / HARM / BOMB / GUN | X flares+chaff
 * | B speedbrake | G gear | F1-F6 mission | Esc leaves fly mode.  The other jets keep their pilots (red: brain with Y). */
#include <stdlib.h>
#include "viper_mouseaim.h"
#include "viper_sim.h"
#include "viper_fcc.h"
#include "viper_fpec.h"

/* ------------------------------------------------------------------ instanced particles */
#define NPART 6000
enum { PK_FIRE = 0, PK_SMOKE, PK_DEBRIS, PK_N };
typedef struct { Vector3 p, v; float age, life, size; uint8_t kind, alive; } Particle;
static Particle parts[NPART];
static int part_next;
static Mesh part_mesh; static Material part_mat; static Shader part_shader; static int part_ready, part_light_loc = -1, part_emit_loc = -1;
static Matrix part_xf[PK_N][NPART];

static const char* PART_VS =
    "#version 330\n in vec3 vertexPosition; in vec3 vertexNormal; in mat4 instanceTransform; uniform mat4 mvp;"
    " out vec3 n; void main(){ n=normalize(mat3(instanceTransform)*vertexNormal); gl_Position=mvp*instanceTransform*vec4(vertexPosition,1.0);}";
static const char* PART_FS =
    "#version 330\n in vec3 n; uniform vec4 colDiffuse; uniform vec3 uLight; uniform float uEmit; out vec4 finalColor;"
    " void main(){ float d=max(dot(normalize(n),-uLight),0.0); vec3 c=colDiffuse.rgb*mix(0.35+0.75*d,1.0,uEmit); finalColor=vec4(c,1.0);}";

static void particles_init(void) {
    part_shader = LoadShaderFromMemory(PART_VS, PART_FS);
    if (!IsShaderValid(part_shader)) { fprintf(stderr, "particle shader invalid: particles off\n"); return; }
    part_shader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(part_shader, "mvp");
    part_shader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocationAttrib(part_shader, "instanceTransform");
    part_light_loc = GetShaderLocation(part_shader, "uLight"); part_emit_loc = GetShaderLocation(part_shader, "uEmit");
    part_mesh = GenMeshCube(1, 1, 1);
    part_mat = LoadMaterialDefault(); part_mat.shader = part_shader;
    part_ready = 1;
}
static void particles_unload(void) { if (part_ready) { UnloadMesh(part_mesh); UnloadShader(part_shader); part_ready = 0; } }

static float frand(float a, float b) { return a + (b - a) * (float)rand() / (float)RAND_MAX; }
static void emit(Vector3 p, Vector3 v, float life, float size, int kind) {
    Particle* q = &parts[part_next]; part_next = (part_next + 1) % NPART;
    *q = (Particle){ p, v, 0.0f, life, size, (uint8_t)kind, 1 };
}
/* a Teardown style burst of lit cubes: fireball, rolling smoke, falling debris */
static void explode(Vector3 p, float scale) {
    for (int k = 0; k < 70; k++) emit(p, (Vector3){ frand(-40, 40) * scale, frand(-20, 50) * scale, frand(-40, 40) * scale }, frand(0.4f, 1.1f), frand(3, 9) * scale, PK_FIRE);
    for (int k = 0; k < 60; k++) emit(p, (Vector3){ frand(-15, 15) * scale, frand(0, 25) * scale, frand(-15, 15) * scale }, frand(3, 7), frand(5, 14) * scale, PK_SMOKE);
    for (int k = 0; k < 40; k++) emit(p, (Vector3){ frand(-80, 80) * scale, frand(10, 90) * scale, frand(-80, 80) * scale }, frand(2, 4), frand(0.8f, 2.5f), PK_DEBRIS);
}

static float emit_clock;
static void particles_update(float dt) {
    if (dt <= 0.0f) return;
    emit_clock += dt;
    int puff = 0; while (emit_clock > 0.025f) { emit_clock -= 0.025f; puff++; }
    if (puff > 8) puff = 8;
    for (int k = 0; k < puff; k++) {
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (env.missiles[m].active) {          /* motor smoke */
            Vector3 p = ned2r(env.missiles[m].pos);
            emit((Vector3){ p.x + frand(-1, 1), p.y + frand(-1, 1), p.z + frand(-1, 1) }, (Vector3){ frand(-2, 2), frand(0, 3), frand(-2, 2) }, frand(2.5f, 4.5f), frand(2, 4), PK_SMOKE);
        }
        for (int i = 0; i < env.n_jets; i++) {
            const JetState* j = &env.jets[i];
            if (!j->alive) continue;
            Vector3 tail = ned2r(v3add(j->rb.pos, qrot(j->rb.q, v3(-8, 0, 0))));
            if (j->health < 0.7f) emit(tail, (Vector3){ frand(-3, 3), frand(0, 4), frand(-3, 3) }, frand(3, 6), frand(3, 7), PK_SMOKE);   /* damaged */
            if (j->health < 0.35f) emit(tail, (Vector3){ 0, 0, 0 }, 0.35f, frand(2, 4), PK_FIRE);
            if (j->ab > 0.3f && k == 0) emit(tail, (Vector3){ 0, 0, 0 }, 0.08f, 1.6f, PK_FIRE);       /* afterburner flame */
        }
    }
    for (int i = 0; i < NPART; i++) {
        Particle* q = &parts[i];
        if (!q->alive) continue;
        q->age += dt;
        if (q->age >= q->life) { q->alive = 0; continue; }
        float drag = q->kind == PK_DEBRIS ? 0.4f : (q->kind == PK_FIRE ? 2.5f : 1.2f);
        q->v = Vector3Scale(q->v, expf(-drag * dt));
        if (q->kind == PK_DEBRIS) q->v.y -= 9.8f * dt;
        if (q->kind == PK_SMOKE) q->v.y += 1.5f * dt;                                          /* smoke rises */
        q->p = Vector3Add(q->p, Vector3Scale(q->v, dt));
        if (q->kind == PK_DEBRIS) { float g = viper_ground_height(&env.world, -q->p.z, q->p.x); if (q->p.y < g) { q->p.y = g; q->v = (Vector3){ 0, 0, 0 }; } }
    }
}

static void particles_draw(Vector3 sun) {
    if (!part_ready) return;
    int n[PK_N] = { 0 };
    for (int i = 0; i < NPART; i++) {
        const Particle* q = &parts[i];
        if (!q->alive) continue;
        float t = q->age / q->life;
        float s = q->kind == PK_SMOKE ? q->size * (0.6f + 1.4f * t) : (q->kind == PK_FIRE ? q->size * (1.0f - 0.7f * t) : q->size);
        Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(s, s, s), MatrixRotateXYZ((Vector3){ q->age * 1.7f + i, q->age * 1.3f + i * 0.5f, 0 })),
                                  MatrixTranslate(q->p.x, q->p.y, q->p.z));
        part_xf[q->kind][n[q->kind]++] = m;
    }
    float L[3] = { sun.x, sun.y, sun.z };
    SetShaderValue(part_shader, part_light_loc, L, SHADER_UNIFORM_VEC3);
    static const Color col[PK_N] = { { 255, 150, 40, 255 }, { 120, 120, 125, 255 }, { 45, 40, 38, 255 } };
    for (int k = 0; k < PK_N; k++) {
        if (!n[k]) continue;
        float emit_v = k == PK_FIRE ? 1.0f : 0.0f;
        SetShaderValue(part_shader, part_emit_loc, &emit_v, SHADER_UNIFORM_FLOAT);
        part_mat.maps[MATERIAL_MAP_DIFFUSE].color = col[k];
        rlDrawRenderBatchActive();
        DrawMeshInstanced(part_mesh, part_mat, part_xf[k], n[k]);
    }
}

/* ------------------------------------------------------------------ player-flown jet */
static int fly = 0, fly_weapon = VWPN_AAM, freelook = 0;
static float fl_yaw = 0, fl_pit = 0.2f, fire_cool = 0, end_timer = 0;
static const char* fly_result = NULL;
static Vector3 fly_up = { 0, 1, 0 };
static Vec3 r2ned(Vector3 v) { return v3(-v.z, v.x, -v.y); }

static void fly_enter(void) {
    fly = 1; freelook = 0; end_timer = 0; fly_result = NULL;
    env.player_jet = 0; env.live_accum = 0; env.live_phase = 0; env.max_ticks = 100000000u;
    viper_mouseaim_reset(&env.player_aim, &env.jets[0]); env.player_aim.enabled = 1;
    viper_set_ai_hook(&env, use_nn && nn ? viper_brain_hook : NULL, &blue_pilot);   /* blue wingmen, if any */
    DisableCursor();
}
static void fly_leave(void) { fly = 0; env.player_jet = 255; env.player_aim.enabled = 0; EnableCursor(); }

static int enemies_left(void) {
    int n = 0;
    for (int i = 0; i < env.n_jets; i++) n += env.jets[i].alive && env.jets[i].team == 1;
    if (scen_idx == SCEN_SEAD || scen_idx == SCEN_MIXED) for (int s = 0; s < VIPER_MAX_SAMS; s++) n += env.sams[s].alive;
    if (scen_idx == SCEN_CAS || scen_idx == SCEN_MIXED) for (int g = 0; g < VIPER_MAX_GROUND; g++) n += env.ground[g].alive && env.ground[g].type != GU_FRIENDLY_TROOPS;
    return n;
}

static void cycle_target(void) {
    JetState* me = &env.jets[0];
    int start = me->target < 0 ? -1 : me->target;
    for (int k = 1; k <= ENT_MISSILE0; k++) {
        int c = (start + k + ENT_MISSILE0) % ENT_MISSILE0;
        Vec3 p, v; float rc; int kd;
        if (c == 0 || !viper_entity(&env, c, me->team, &p, &v, &rc, &kd)) continue;
        if (kd == EK_ENEMY_JET || kd == EK_SAM || kd == EK_HOSTILE_GND) { me->target = (int8_t)c; return; }
    }
}

/* one rendered frame of play: input -> aim / overrides, then the live simulation at full physics rate */
static void fly_frame(float dt, int paused, Camera3D* cam) {
    ViperMouseAim* m = &env.player_aim;
    Vector2 md = IsWindowFocused() && !getenv("VIPER_NO_MOUSE") ? GetMouseDelta() : (Vector2){ 0, 0 };
    freelook = IsKeyDown(KEY_C);
    if (freelook) { fl_yaw -= md.x * 0.004f; fl_pit = vclampf(fl_pit + md.y * 0.004f, -1.4f, 1.4f); }
    else {
        Vec3 cr = r2ned(norm3(Vector3CrossProduct(Vector3Subtract(cam->target, cam->position), cam->up)));
        Vec3 cu = r2ned(norm3(cam->up));
        viper_mouseaim_orbit(m, cr, cu, md.x * 0.0022f, -md.y * 0.0022f);
        fl_yaw *= expf(-dt * 6.0f); fl_pit += (0.2f - fl_pit) * fminf(1, dt * 6.0f);
    }
    m->pitch_ovr = (int8_t)(IsKeyDown(KEY_W) - IsKeyDown(KEY_S));
    m->roll_ovr = (int8_t)(IsKeyDown(KEY_D) - IsKeyDown(KEY_A));
    m->yaw_ovr = (int8_t)(IsKeyDown(KEY_E) - IsKeyDown(KEY_Q));
    if (IsKeyDown(KEY_LEFT_SHIFT)) m->throttle = fminf(1.5f, m->throttle + 0.6f * dt);
    if (IsKeyDown(KEY_LEFT_CONTROL)) m->throttle = fmaxf(0.0f, m->throttle - 0.6f * dt);
    m->throttle -= GetMouseWheelMove() * -0.05f; m->throttle = vclampf(m->throttle, 0.0f, 1.5f);
    if (IsKeyPressed(KEY_B)) m->speedbrake ^= 1;
    if (IsKeyPressed(KEY_G)) m->gear ^= 1;
    for (int k = 0; k < 5; k++) if (IsKeyPressed(KEY_ONE + k)) fly_weapon = VWPN_AAM + k;
    if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) cycle_target();
    int weapon = 0, cm = IsKeyPressed(KEY_X) ? 1 : 0;
    fire_cool -= dt;
    if (fly_weapon == VWPN_GUN ? IsMouseButtonDown(MOUSE_BUTTON_LEFT) && fire_cool <= 0 : IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) { weapon = fly_weapon; fire_cool = 0.1f; }
    if (paused) return;
    viper_set_player(&env, 0, NULL, weapon, cm);

    /* same event detection as sim_tick: blasts, particle bursts, trails */
    snapshot_prev();
    uint8_t ja[VIPER_MAX_JETS], sa[VIPER_MAX_SAMS], ga[VIPER_MAX_GROUND]; float health[VIPER_MAX_JETS];
    for (int i = 0; i < VIPER_MAX_JETS; i++) { ja[i] = env.jets[i].alive; health[i] = env.jets[i].health; }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) sa[i] = env.sams[i].alive;
    for (int i = 0; i < VIPER_MAX_GROUND; i++) ga[i] = env.ground[i].alive;
    viper_step_live(&env, dt);
    for (int i = 0; i < VIPER_MAX_JETS; i++) if (ja[i] && (!env.jets[i].alive || env.jets[i].health < health[i] - 0.05f)) { add_blast(env.jets[i].rb.pos); }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) if (sa[i] && !env.sams[i].alive) add_blast(env.sams[i].pos);
    for (int i = 0; i < VIPER_MAX_GROUND; i++) if (ga[i] && !env.ground[i].alive) add_blast(env.ground[i].pos);
    static float trail_clock; trail_clock += dt;
    if (trail_clock > 0.2f) {
        trail_clock = 0;
        for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive) trail_push(&jtrail[i], ned2r(env.jets[i].rb.pos));
        for (int i = 0; i < VIPER_MAX_MISSILES; i++) { if (env.missiles[i].active) trail_push(&mtrail[i], ned2r(env.missiles[i].pos)); else mtrail[i].n = 0; }
    }
    snapshot_prev();                                   /* fly mode renders the current state (f = 1) */
    if (!fly_result) {
        if (!env.jets[0].alive) fly_result = env.jets[0].crash_reason == CRASH_SHOT ? "SHOT DOWN" : "CRASHED";
        else if (enemies_left() == 0) fly_result = "MISSION COMPLETE";
        if (fly_result) { end_timer = 4.0f; episodes++; successes += fly_result[0] == 'M'; }
    } else if ((end_timer -= dt) <= 0.0f) { seed++; sim_reset(); fly_enter(); }
}

/* chase camera on the aim direction, horizon-levelled, own up vector only near the vertical; C = free look */
static void fly_camera(Camera3D* cam, float dt) {
    const JetState* j = &env.jets[0];
    Vector3 pos = ned2r(j->rb.pos);
    Vector3 aim = ned2r(env.player_aim.aim);
    if (freelook) {
        Vector3 off = { 90.0f * cosf(fl_pit) * sinf(fl_yaw + atan2f(-aim.x, -aim.z)), 90.0f * sinf(fl_pit), 90.0f * cosf(fl_pit) * cosf(fl_yaw + atan2f(-aim.x, -aim.z)) };
        cam->position = Vector3Add(pos, off); cam->target = pos; cam->up = (Vector3){ 0, 1, 0 };
        if (j->target >= 0) {                                                          /* padlock: keep the target in view */
            Vec3 p, v; float rc; int kd;
            if (viper_entity(&env, j->target, j->team, &p, &v, &rc, &kd) && IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
                Vector3 to = norm3(Vector3Subtract(ned2r(p), pos));
                cam->position = Vector3Subtract(pos, Vector3Scale(to, 90.0f)); cam->position.y += 15.0f; cam->target = ned2r(p);
            }
        }
        return;
    }
    Vector3 want_up = { 0, 1, 0 };
    if (fabsf(aim.y) > 0.92f) want_up = ned2r(qrot(j->rb.q, v3(0, 0, -1)));             /* near vertical: the jet's own up */
    fly_up = norm3(Vector3Lerp(fly_up, want_up, fminf(1.0f, dt * 3.0f)));
    cam->position = Vector3Add(Vector3Subtract(pos, Vector3Scale(aim, 55.0f)), Vector3Scale(fly_up, 11.0f));
    cam->target = Vector3Add(pos, Vector3Scale(aim, 400.0f));
    cam->up = fly_up;
}

static int to_screen(Camera3D cam, Vec3 p_ned, Vector2* s) {
    Vector3 p = ned2r(p_ned);
    if (Vector3DotProduct(Vector3Subtract(p, cam.position), Vector3Subtract(cam.target, cam.position)) <= 0) return 0;
    *s = GetWorldToScreen(p, cam); return 1;
}

static void fly_hud(Camera3D cam) {
    const JetState* j = &env.jets[0];
    ViperMouseAim* m = &env.player_aim;
    const Color G = { 120, 255, 140, 255 }, Y = { 255, 230, 90, 255 }, R = { 255, 80, 70, 255 };
    Vector2 s;
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0)), vh = v3scale(j->rb.vel, 1.0f / fmaxf(v3len(j->rb.vel), 1));
    if (!freelook && to_screen(cam, v3add(j->rb.pos, v3scale(m->aim, 2000.0f)), &s)) DrawCircleLines((int)s.x, (int)s.y, 16, RAYWHITE);   /* mouse circle */
    if (to_screen(cam, v3add(j->rb.pos, v3scale(nose, 2000.0f)), &s)) {                                                                 /* boresight */
        DrawLine((int)s.x - 14, (int)s.y, (int)s.x - 4, (int)s.y, G); DrawLine((int)s.x + 4, (int)s.y, (int)s.x + 14, (int)s.y, G);
        DrawLine((int)s.x, (int)s.y - 14, (int)s.x, (int)s.y - 4, G); DrawLine((int)s.x, (int)s.y + 4, (int)s.x, (int)s.y + 14, G);
    }
    if (to_screen(cam, v3add(j->rb.pos, v3scale(vh, 2000.0f)), &s)) {                                                                   /* flight path marker */
        DrawCircleLines((int)s.x, (int)s.y, 6, G); DrawLine((int)s.x - 16, (int)s.y, (int)s.x - 6, (int)s.y, G); DrawLine((int)s.x + 6, (int)s.y, (int)s.x + 16, (int)s.y, G);
        DrawLine((int)s.x, (int)s.y - 6, (int)s.x, (int)s.y - 12, G);
    }
    /* target diamond, range, DLZ bar */
    int W = GetScreenWidth(), H = GetScreenHeight();
    if (j->target >= 0) {
        Vec3 p, v; float rc; int kd;
        if (viper_entity(&env, j->target, j->team, &p, &v, &rc, &kd)) {
            float r = v3len(v3sub(p, j->rb.pos));
            if (to_screen(cam, p, &s)) {
                Vector2 d[5] = { { s.x, s.y - 14 }, { s.x + 14, s.y }, { s.x, s.y + 14 }, { s.x - 14, s.y }, { s.x, s.y - 14 } };
                DrawLineStrip(d, 5, Y); DrawText(TextFormat("%.1f km", r / 1000.0f), (int)s.x + 18, (int)s.y - 8, 16, Y);
                if (fly_weapon == VWPN_GUN && r < 2500.0f) {                                    /* gun lead (time of flight at 1000 m/s) */
                    float tof = r / 1000.0f; Vec3 lead = v3add(p, v3scale(v3sub(v, j->rb.vel), tof));
                    Vector2 ls; if (to_screen(cam, lead, &ls)) DrawCircleLines((int)ls.x, (int)ls.y, 9, Y);
                }
            }
            int slot = viper_fcc_slot_of(&env, 0, j->target);
            if (slot >= 0) {
                const FccTrack* t = &env.fcc[0].trk[slot];
                float rn = fminf(t->rn[0], 2.0f), pk = fly_weapon == VWPN_IR ? t->pk_ir : (fly_weapon == VWPN_HARM ? t->pk_harm : t->pk_aam);
                int x = W - 60, y0 = H / 2 - 120, h = 240;
                DrawRectangleLines(x, y0, 14, h, G);
                DrawLine(x - 6, y0 + h / 2, x + 20, y0 + h / 2, G);                              /* r50 */
                int ty = y0 + h - (int)(h * rn / 2.0f);
                DrawTriangle((Vector2){ (float)x - 2, (float)ty }, (Vector2){ (float)x - 14, (float)ty + 7 }, (Vector2){ (float)x - 14, (float)ty - 7 }, rn < 1 ? Y : G);
                DrawText(TextFormat("Pk %.0f%%", 100 * pk), x - 30, y0 + h + 8, 16, pk > 0.5f ? Y : G);
                if (pk > 0.5f) DrawText("SHOOT", x - 30, y0 - 24, 18, R);
            }
        }
    }
    /* CCIP pipper */
    ViperHud hud; viper_get_hud(&env, 0, &hud);
    if (j->n_bomb > 0 && hud.ccip_valid && to_screen(cam, v3(hud.ccip[0], hud.ccip[1], hud.ccip[2]), &s)) {
        DrawCircleLines((int)s.x, (int)s.y, 10, G); DrawCircle((int)s.x, (int)s.y, 2, G);
        if (to_screen(cam, v3add(j->rb.pos, v3scale(vh, 2000.0f)), &s)) { Vector2 c; to_screen(cam, v3(hud.ccip[0], hud.ccip[1], hud.ccip[2]), &c); DrawLineV(s, c, G); }
    }
    /* RWR ring */
    int cx = 110, cy = H - 120, rr = 80;
    DrawCircleLines(cx, cy, (float)rr, G); DrawCircleLines(cx, cy, rr * 0.5f, (Color){ 120, 255, 140, 90 });
    DrawText("RWR", cx - 14, cy - rr - 18, 14, G);
    for (int k = 0; k < hud.n_rwr; k++) {
        const ViperHudRwr* w = &hud.rwr[k];
        float rad = rr * (w->state >= 2 ? 0.45f : 0.85f);
        int x = cx + (int)(rad * sinf(w->bearing)), y = cy - (int)(rad * cosf(w->bearing));
        Color c = w->state >= 3 ? R : (w->state == 2 ? Y : G);
        DrawText(w->is_missile ? "M" : (w->is_sam ? "S" : "F"), x - 4, y - 7, 16, c);
        if (w->state >= 3 && ((int)(GetTime() * 6) & 1)) DrawCircleLines(x, y, 11, R);
    }
    /* tapes and stores */
    float th = m->throttle;
    DrawText(TextFormat("%4.0f kt  M%.2f", j->V * 1.944f, j->mach), W / 2 - 300, H / 2 - 10, 20, G);
    DrawText(TextFormat("%5.0f ft", -j->rb.pos.z * 3.281f), W / 2 + 200, H / 2 - 10, 20, G);
    DrawText(TextFormat("G %.1f  AoA %.0f", j->nz, j->alpha * 57.3f), W / 2 - 300, H / 2 + 16, 18, G);
    DrawText(TextFormat("THR %3.0f%%%s%s%s", 100 * fminf(th, 1), th > 1 ? " AB" : "", m->speedbrake ? "  SPD BRK" : "", m->gear ? "  GEAR" : ""), W / 2 - 300, H / 2 + 40, 18, th > 1 ? Y : G);
    static const char* WN[6] = { "-", "AMRAAM", "AIM-9X", "HARM", "BOMB", "GUN" };
    int cnt[6] = { 0, j->n_amraam, j->n_aim9, j->n_harm, j->n_bomb, j->gun_rounds };
    DrawText(TextFormat("%s x%d   CM %d   %s", WN[fly_weapon], cnt[fly_weapon], j->cm_charges, m->blend > 0.5f ? "MANOEUVRE" : "PRECISION"), W / 2 - 120, H - 60, 20, G);
    DrawText("mouse aim | W/S A/D Q/E override | Shift/Ctrl thr | C look | LMB fire | RMB target | 1-5 weapon | X cm | B brk | G gear | F1-F6 mission | Esc exit",
             10, H - 22, 14, LIGHTGRAY);
    if (fly_result) { int w = MeasureText(fly_result, 48); DrawText(fly_result, W / 2 - w / 2, H / 3, 48, fly_result[0] == 'M' ? Y : R); }
    if (j->wow == 0 && viper_gcas_predict(j, &env.world)) DrawText("PULL UP", W / 2 - 60, H / 2 + 90, 28, R);
}

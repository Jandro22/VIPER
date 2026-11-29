/* Viewer-only recording and the replay theater.  The match is sampled at 10 Hz (every jet's full pose and control state,
 * missiles in a sparse stream).  Playback has five views, cycled with [C]: the AC04 hologram, an automatic director,
 * chase cameras on either side and a free orbit.  The 3D views interpolate between samples (Hermite positions, normalised
 * quaternions, linear surfaces) and write the result into the live sim state, so the ordinary renderer, particle effects,
 * clouds and sound play the recording back; the live state is saved on entry and restored on exit. */
enum { REPLAY_FRAMES = 9061, REPLAY_MISSILES = 90000, REPLAY_DECISIONS = 24000, REPLAY_JETS = 4, REPLAY_TAIL = 45 };
enum { RP_LAUNCH = 1, RP_FLARE = 2, RP_HIT = 4, RP_KILL = 8 };
enum { RV_HOLOGRAM = 0, RV_DIRECTOR, RV_CHASE_BLUE, RV_CHASE_RED, RV_ORBIT, RV_COUNT };
static const char* REPLAY_VIEWS[RV_COUNT] = { "HOLOGRAM", "3D DIRECTOR", "3D CHASE BLUE", "3D CHASE RED", "3D FREE ORBIT" };
typedef struct {
    Vec3 pos, vel;
    Quat q;
    float mach, g, health, ab, power, alpha, de, da, dr;
    int16_t gun;
    uint8_t ref, confidence, events, charges, aim9, amraam, gen, livery, present;
} ReplayJet;
typedef struct {
    ReplayJet jet[REPLAY_JETS];
    uint32_t missile_start;
    uint8_t missile_count;
} ReplayFrame;
typedef struct {
    Vec3 pos, vel;
    float age, burn;
    uint16_t serial;
    uint8_t slot, team, type;
    int8_t owner, target;
} ReplayMissile;
typedef struct {
    uint32_t tick;
    uint8_t jet, ref, weapon, cm, ref_pct, weapon_pct, cm_pct;
} ReplayDecision;
static struct {
    ReplayFrame frame[REPLAY_FRAMES];
    ReplayMissile missile[REPLAY_MISSILES];
    ReplayDecision decision[REPLAY_DECISIONS];
    int count, missile_count, decision_count, merge_frame, launches;
    float next, closest, peak_g, cursor, yaw, pitch, zoom, speed;
    int playing, auto_frame;
    /* recording identity of missiles */
    uint16_t serial[VIPER_MAX_MISSILES], serial_next;
    float last_age[VIPER_MAX_MISSILES];
    uint8_t was_active[VIPER_MAX_MISSILES];
    char name[REPLAY_JETS][16];
    uint8_t team[REPLAY_JETS];
    /* 3D playback */
    int view, hud_off, focus, fx_dirty, scrubbing, orbiting;
    Vector2 press;
    float fx_cursor, orbit_yaw, orbit_pitch, orbit_dist;
    Camera3D cam;
    const char* shot_name;
    int shot_jet;
} replay;
static ViperEnv replay_env_backup;
static char replay_callsign_backup[VIPER_MAX_JETS][16];
static uint8_t replay_livery_backup[VIPER_MAX_JETS];
static int replay_env_saved;

static void render_world(Camera3D cam, Vec3 focus, int hidden_jet);

static void replay_reset(void) {
    replay.count = replay.missile_count = replay.decision_count = replay.launches = 0;
    replay.next = 0;
    replay.merge_frame = 0;
    replay.closest = INFINITY;
    replay.peak_g = 0;
    replay.serial_next = 0;
    memset(replay.was_active, 0, sizeof replay.was_active);
    replay_env_saved = 0;
    g_fx_replay = 0;
}

static void replay_decision(int jet, const ViperNetTrace* trace) {
    if (replay.decision_count >= REPLAY_DECISIONS || jet >= REPLAY_JETS) return;
    const int cm_offset = VIPER_N_TGT+VIPER_N_WPN+VIPER_N_REF+VIPER_N_DAZ+VIPER_N_DEL+
                          VIPER_N_GFRAC+VIPER_N_SPEED+VIPER_N_FLOOR;
    int ref=trace->action[A_REF], weapon=trace->action[A_WPN], cm=trace->action[A_CM];
    replay.decision[replay.decision_count++] = (ReplayDecision){
        (uint32_t)roundf(100*g_match_t),(uint8_t)jet,(uint8_t)ref,(uint8_t)weapon,(uint8_t)cm,
        (uint8_t)roundf(100*trace->probability[VIPER_N_TGT+VIPER_N_WPN+ref]),
        (uint8_t)roundf(100*trace->probability[VIPER_N_TGT+weapon]),
        (uint8_t)roundf(100*trace->probability[cm_offset+cm])
    };
}

static void replay_capture(int terminal) {
    if (replay.count >= REPLAY_FRAMES || (!terminal && g_match_t+.0001f < replay.next)) return;
    int frame_index = replay.count++;
    replay.next = replay.count*.1f;
    ReplayFrame* frame = &replay.frame[frame_index];
    ReplayFrame* prev = frame_index ? frame-1 : NULL;
    memset(frame,0,sizeof *frame);
    for (int i = 0; i < REPLAY_JETS && i < env.n_jets; ++i) {
        const JetState* s = &env.jets[i];
        ReplayJet* j = &frame->jet[i];
        replay.team[i] = s->team;
        snprintf(replay.name[i], sizeof replay.name[i], "%s", g_callsign[i]);
        j->present = 1;
        j->pos = s->rb.pos; j->vel = s->rb.vel; j->q = s->rb.q;
        j->mach = s->mach; j->g = s->nz; j->health = s->alive ? fmaxf(s->health, .001f) : 0;
        j->ab = s->ab; j->power = s->power; j->alpha = s->alpha; j->de = s->de; j->da = s->da; j->dr = s->dr;
        j->gun = s->gun_rounds; j->charges = s->cm_charges;
        j->aim9 = (uint8_t)(s->n_aim9 > 0 ? s->n_aim9 : 0); j->amraam = (uint8_t)(s->n_amraam > 0 ? s->n_amraam : 0);
        j->gen = (uint8_t)(g_mode == MODE_GAUNTLET && i == 1 ? g_wave : 0);
        j->livery = g_livery[i];
        j->ref = (uint8_t)gp.last[i][A_REF];
        const ViperNetTrace* trace = &gp.trace[i];
        if (trace->hidden_count && j->ref < VIPER_N_REF && trace->action[A_REF] == j->ref) {
            float p = trace->probability[VIPER_N_TGT+VIPER_N_WPN+j->ref];
            j->confidence = (uint8_t)(1+roundf(vclampf(p,0,1)*100));
        }
        if (prev && prev->jet[i].present && prev->jet[i].gen == j->gen) {
            const ReplayJet* before = &prev->jet[i];
            if (j->health < before->health - .02f) j->events |= RP_HIT;
            if (j->health <= 0 && before->health > 0) j->events |= RP_KILL;
            if (j->charges < before->charges) j->events |= RP_FLARE;
        }
        if (i == 0) replay.peak_g = fmaxf(replay.peak_g,fabsf(j->g));
    }
    for (int a = 0; a < REPLAY_JETS; ++a) for (int b = 0; b < REPLAY_JETS; ++b) {
        const ReplayJet* x = &frame->jet[a], * y = &frame->jet[b];
        if (!x->present || !y->present || replay.team[a] != 0 || replay.team[b] != 1 || x->health <= 0 || y->health <= 0) continue;
        float d = v3len(v3sub(x->pos, y->pos));
        if (d < replay.closest) { replay.closest = d; replay.merge_frame = frame_index; }
    }
    frame->missile_start = (uint32_t)replay.missile_count;
    for (int i = 0; i < VIPER_MAX_MISSILES; ++i) {
        const MissileState* m = &env.missiles[i];
        if (!m->active) { replay.was_active[i] = 0; continue; }
        int fresh = !replay.was_active[i] || m->age < replay.last_age[i];
        if (fresh) replay.serial[i] = ++replay.serial_next;
        replay.was_active[i] = 1; replay.last_age[i] = m->age;
        if (replay.missile_count >= REPLAY_MISSILES) continue;
        replay.missile[replay.missile_count++] = (ReplayMissile){ m->pos, m->vel, m->age, m->burn_t, replay.serial[i],
                                                                  (uint8_t)i, m->team, m->type, m->owner, m->target };
        frame->missile_count++;
        if (fresh && m->owner >= 0 && m->owner < REPLAY_JETS) {
            frame->jet[m->owner].events |= RP_LAUNCH;
            if (m->owner == 0) replay.launches++;
        }
    }
}

/* ------------------------------------------------------------------ interpolation */
static float replay_end(void) { return (float)(replay.count - 1) + (replay.view == RV_HOLOGRAM ? 0 : REPLAY_TAIL); }

static Vec3 hermite(Vec3 p0, Vec3 v0, Vec3 p1, Vec3 v1, float f) {
    float f2 = f * f, f3 = f2 * f;
    Vec3 a = v3add(v3scale(p0, 2 * f3 - 3 * f2 + 1), v3scale(v0, .1f * (f3 - 2 * f2 + f)));
    Vec3 b = v3add(v3scale(p1, -2 * f3 + 3 * f2), v3scale(v1, .1f * (f3 - f2)));
    return v3add(a, b);
}

/* the state of one jet at fractional frame t; past the last frame the survivors fly on */
static ReplayJet replay_sample(int i, float t) {
    int k = (int)vclampf(floorf(t), 0, (float)(replay.count - 1));
    ReplayJet out = replay.frame[k].jet[i];
    float f = vclampf(t - k, 0, 1);
    if (k >= replay.count - 1) {
        float tail = fmaxf(0.0f, t - k) * .1f;
        if (out.health > 0) out.pos = v3add(out.pos, v3scale(out.vel, tail));
        return out;
    }
    const ReplayJet* a = &replay.frame[k].jet[i], * b = &replay.frame[k + 1].jet[i];
    if (!a->present || !b->present || a->gen != b->gen || a->health <= 0) return out;
    if (b->health <= 0) { out.pos = v3add(a->pos, v3scale(a->vel, .1f * f)); return out; }
    out.pos = hermite(a->pos, a->vel, b->pos, b->vel, f);
    out.vel = v3add(a->vel, v3scale(v3sub(b->vel, a->vel), f));
    out.q = lerp_pose((Pose){ a->pos, a->q }, (Pose){ b->pos, b->q }, f).q;
    #define RL(field) out.field = a->field + (b->field - a->field) * f
    RL(mach); RL(g); RL(ab); RL(power); RL(alpha); RL(de); RL(da); RL(dr);
    #undef RL
    return out;
}

static void replay_apply(float t) {
    int k = (int)vclampf(floorf(t), 0, (float)(replay.count - 1));
    float f = vclampf(t - k, 0, 1);
    for (int i = 0; i < REPLAY_JETS && i < env.n_jets; ++i) {
        ReplayJet s = replay_sample(i, t);
        JetState* j = &env.jets[i];
        if (!s.present) { j->alive = 0; continue; }
        j->rb.pos = s.pos; j->rb.vel = s.vel; j->rb.q = s.q;
        j->alive = s.health > 0; j->crashed = !j->alive; j->health = s.health;
        j->mach = s.mach; j->nz = s.g; j->ab = s.ab; j->power = s.power; j->alpha = s.alpha; j->de = s.de; j->da = s.da; j->dr = s.dr;
        j->V = v3len(s.vel);
        j->gun_rounds = s.gun; j->cm_charges = s.charges; j->n_aim9 = s.aim9; j->n_amraam = s.amraam;
        g_livery[i] = s.livery;
        if (s.gen >= 1 && s.gen <= 3) snprintf(g_callsign[i], sizeof g_callsign[i], "%s", ACES[s.gen - 1].name);
        prev_j[i].pos = s.pos; prev_j[i].q = s.q;
    }
    for (int m = 0; m < VIPER_MAX_MISSILES; ++m) env.missiles[m].active = 0;
    const ReplayFrame* frame = &replay.frame[k];
    float past = t - (replay.count - 1);
    if (past < 0.5f) for (int q = 0; q < frame->missile_count; ++q) {
        const ReplayMissile* a = &replay.missile[frame->missile_start + q], * b = NULL;
        if (k + 1 < replay.count) {
            const ReplayFrame* nf = frame + 1;
            for (int p = 0; p < nf->missile_count; ++p)
                if (replay.missile[nf->missile_start + p].serial == a->serial) { b = &replay.missile[nf->missile_start + p]; break; }
        }
        float step = k >= replay.count - 1 ? past : f;
        Vec3 pos = b ? hermite(a->pos, a->vel, b->pos, b->vel, f) : v3add(a->pos, v3scale(a->vel, .1f * step));
        MissileState* m = &env.missiles[a->slot];
        memset(m, 0, sizeof *m);
        m->active = 1; m->pos = pos; m->vel = b ? v3add(a->vel, v3scale(v3sub(b->vel, a->vel), f)) : a->vel;
        m->age = a->age + .1f * step; m->burn_t = a->burn; m->type = a->type; m->team = a->team; m->owner = a->owner; m->target = a->target;
        g_mrender[a->slot] = pos;
    }
    g_mrender_on = 1;
    env.time_s = t * .1f;
}

/* advance the effects layer along the timeline, firing the recorded hits and kills as the cursor crosses them */
static void replay_fx_step(float from, float to) {
    float t = from;
    while (t < to - 1e-4f) {
        float next = fminf(t + 0.5f, to);
        replay_apply(next);
        for (int k = (int)floorf(t) + 1; k <= (int)floorf(next) && k < replay.count; ++k)
            for (int i = 0; i < REPLAY_JETS; ++i) {
                const ReplayJet* j = &replay.frame[k].jet[i];
                if (!j->present || k < 1) continue;
                const ReplayJet* b = &replay.frame[k - 1].jet[i];
                if (j->events & RP_KILL) kill_spawn(j->pos, b->vel, b->q, b->livery, i);
                else if (j->events & RP_HIT) fx_hit_burst(ned2r(j->pos));
            }
        fx_update((next - t) * .1f);
        t = next;
    }
    replay_apply(to);
}

static void replay_fx_seek(float to) {
    fx_reset(); clear_trails(); audio_reset();
    float from = fmaxf(0.0f, to - 70.0f);
    replay_apply(from);
    g_fx_silent = 1;
    replay_fx_step(from, to);
    g_fx_silent = 0;
    audio_reset();
}

/* ------------------------------------------------------------------ open / close / input */
static void replay_open(int end) {
    if (!replay.count) return;
    if (!replay_env_saved) {
        replay_env_backup = env;
        memcpy(replay_callsign_backup, g_callsign, sizeof g_callsign);
        memcpy(replay_livery_backup, g_livery, sizeof g_livery);
        replay_env_saved = 1;
    }
    g_state = ST_REPLAY;
    g_fx_replay = 1;
    replay.view = RV_HOLOGRAM;
    replay.cursor = end ? (float)(replay.count-1) : 0;
    replay.yaw = .64f;
    replay.pitch = .74f;
    replay.zoom = 24500;
    replay.speed = 1;
    replay.playing = !end;
    replay.auto_frame = 1;
    replay.hud_off = 0; replay.focus = 0; replay.fx_dirty = 1; replay.scrubbing = replay.orbiting = 0;
    replay.orbit_yaw = .7f; replay.orbit_pitch = .22f; replay.orbit_dist = 110;
    replay.shot_name = ""; replay.shot_jet = 0;
    viewer_cursor(1);
    audio_ui_confirm();
}

static void replay_close(void) {
    if (replay_env_saved) {
        env = replay_env_backup;
        memcpy(g_callsign, replay_callsign_backup, sizeof g_callsign);
        memcpy(g_livery, replay_livery_backup, sizeof g_livery);
        replay_env_saved = 0;
    }
    g_fx_replay = 0;
    fx_reset(); clear_trails(); missile_interp_reset(); audio_reset();
    aftermath_valid = 0;
    g_state = ST_DEBRIEF;
}

static void replay_set_view(int view) {
    replay.view = view;
    replay.fx_dirty = 1;
    if (view == RV_CHASE_BLUE || view == RV_CHASE_RED) {
        int team = view == RV_CHASE_RED;
        for (int i = 0; i < REPLAY_JETS; ++i) if (replay.frame[0].jet[i].present && replay.team[i] == team) { replay.focus = i; break; }
    }
    replay.cursor = vclampf(replay.cursor, 0, replay_end());
}

/* next jet for [Tab]: within the chased side, or any jet in the free orbit */
static void replay_cycle_focus(void) {
    for (int step = 1; step <= REPLAY_JETS; ++step) {
        int i = (replay.focus + step) % REPLAY_JETS;
        if (!replay.frame[0].jet[i].present) continue;
        if (replay.view == RV_CHASE_BLUE && replay.team[i] != 0) continue;
        if (replay.view == RV_CHASE_RED && replay.team[i] != 1) continue;
        replay.focus = i; return;
    }
}

static void replay_camera(void);

/* one layout for drawing and clicking: view tabs along the top, scrubber and buttons in a bar that always keeps a margin
 * above the bottom edge, whatever the window size */
typedef struct { Rectangle tab[RV_COUNT], bar, track, play, speed[3], hud, rematch, back; } ReplayUI;
static ReplayUI replay_ui(void) {
    ReplayUI u;
    float W = (float)GetScreenWidth(), H = (float)GetScreenHeight();
    float tw = vclampf((W - 640.0f) / RV_COUNT, 104.0f, 150.0f), tx = floorf((W - tw * RV_COUNT) * .5f);
    for (int v = 0; v < RV_COUNT; ++v) u.tab[v] = (Rectangle){ tx + v * tw, 22, tw - 4, 30 };
    u.bar = (Rectangle){ 24, H - 108, W - 48, 84 };                      /* 24 px clear below */
    u.track = (Rectangle){ 44, u.bar.y + 8, W - 88, 26 };
    float by = u.bar.y + 42;
    u.play = (Rectangle){ 44, by, 118, 30 };
    for (int k = 0; k < 3; ++k) u.speed[k] = (Rectangle){ 172.0f + k * 50, by, 46, 30 };
    u.back = (Rectangle){ W - 44 - 112, by, 112, 30 };
    u.rematch = (Rectangle){ u.back.x - 136, by, 130, 30 };
    u.hud = (Rectangle){ u.rematch.x - 106, by, 100, 30 };
    return u;
}

static void replay_toggle_play(void) {
    if (!replay.playing && replay.cursor >= replay_end()) replay.cursor = 0;
    replay.playing ^= 1;
}

static void replay_update(float dt) {
    if (g_controls) return;                             /* the controls sheet is up */
    if (IsKeyPressed(KEY_ESCAPE) && !g_esc_used) { replay_close(); return; }
    if (IsKeyPressed(KEY_R)) { viewer_reset_match(g_mode,g_diff,g_spectate,ST_COUNTDOWN); return; }
    if (IsKeyPressed(KEY_C)) replay_set_view((replay.view + 1) % RV_COUNT);
    if (IsKeyPressed(KEY_H)) replay.hud_off ^= 1;
    if (IsKeyPressed(KEY_TAB)) replay_cycle_focus();
    if (IsKeyPressed(KEY_SPACE)) replay_toggle_play();
    if (IsKeyPressed(KEY_ONE)) replay.speed = 1;
    if (IsKeyPressed(KEY_TWO)) replay.speed = 2;
    if (IsKeyPressed(KEY_THREE)) replay.speed = 4;
    if (IsKeyPressed(KEY_F)) replay.auto_frame ^= 1;
    if (IsKeyPressed(KEY_LEFT)) { replay.cursor -= 10; replay.playing = 0; }
    if (IsKeyPressed(KEY_RIGHT)) { replay.cursor += 10; replay.playing = 0; }
    if (!IsWindowHidden() || g_test_mouse) {
        ReplayUI u = replay_ui();
        Vector2 point = viewer_mouse();
        if (viewer_mouse_pressed()) {
            replay.press = point; replay.scrubbing = replay.orbiting = 0;
            if (replay.hud_off) replay.orbiting = 1;
            else {
                int used = 0;
                for (int v = 0; v < RV_COUNT; ++v) if (CheckCollisionPointRec(point, u.tab[v])) { replay_set_view(v); audio_ui_click(); used = 1; }
                if (CheckCollisionPointRec(point, u.play)) { replay_toggle_play(); audio_ui_click(); used = 1; }
                for (int k = 0; k < 3; ++k) if (CheckCollisionPointRec(point, u.speed[k])) { replay.speed = (float)(1 << k); audio_ui_click(); used = 1; }
                if (CheckCollisionPointRec(point, u.hud)) { replay.hud_off = 1; audio_ui_click(); used = 1; }
                if (CheckCollisionPointRec(point, u.rematch)) { audio_ui_confirm(); viewer_reset_match(g_mode,g_diff,g_spectate,ST_COUNTDOWN); return; }
                if (CheckCollisionPointRec(point, u.back)) { audio_ui_click(); replay_close(); return; }
                if (CheckCollisionPointRec(point, u.track)) replay.scrubbing = 1;
                else if (!used && !CheckCollisionPointRec(point, u.bar)) replay.orbiting = 1;
            }
        }
        if (replay.scrubbing && viewer_mouse_down()) {
            replay.cursor = (point.x - u.track.x) / u.track.width * replay_end();
            replay.playing = 0;
        } else if (replay.orbiting && viewer_mouse_down()) {
            Vector2 movement = GetMouseDelta();
            if (replay.view == RV_HOLOGRAM) {
                replay.yaw -= movement.x*.006f;
                replay.pitch = vclampf(replay.pitch-movement.y*.006f,.16f,1.42f);
            } else if (replay.view == RV_ORBIT) {
                replay.orbit_yaw -= movement.x*.005f;
                replay.orbit_pitch = vclampf(replay.orbit_pitch+movement.y*.005f,-1.3f,1.4f);
            }
        }
        if (viewer_mouse_released()) {
            if (replay.hud_off && replay.orbiting && Vector2Distance(point, replay.press) < 6) replay.hud_off = 0;   /* a plain click brings the HUD back */
            replay.scrubbing = replay.orbiting = 0;
        }
    }
    float wheel = GetMouseWheelMove();
    if (replay.view == RV_HOLOGRAM) replay.zoom = vclampf(replay.zoom*expf(-wheel*.12f),4500,68000);
    else replay.orbit_dist = vclampf(replay.orbit_dist*expf(-wheel*.12f),28,5000);
    if (replay.playing) replay.cursor += 10*dt*replay.speed;
    replay.cursor = vclampf(replay.cursor,0,replay_end());
    if (replay.cursor >= replay_end()) replay.playing = 0;
    if (replay.view != RV_HOLOGRAM) {
        float moved = replay.cursor - replay.fx_cursor;
        if (replay.fx_dirty || moved < -1e-4f || moved > 12.0f) replay_fx_seek(replay.cursor);
        else if (moved > 1e-4f) replay_fx_step(replay.fx_cursor, replay.cursor);
        else replay_apply(replay.cursor);
        replay.fx_cursor = replay.cursor; replay.fx_dirty = 0;
        replay_camera();
    }
}

/* ------------------------------------------------------------------ 3D cameras */
static Vector3 replay_dir(const ReplayJet* j) { return norm3(ned2r(v3len(j->vel) > 1 ? j->vel : qrot(j->q, v3(1, 0, 0)))); }

static void replay_clamp_camera(Camera3D* c) {
    Vec3 n = v3(-c->position.z, c->position.x, -c->position.y);
    float floor_y = fmaxf(viper_ground_height(&env.world, n.x, n.y), g_water_level) + 7.0f;
    if (c->position.y < floor_y) c->position.y = floor_y;
}

/* latest recorded kill within [t - span, t] */
static int replay_recent_kill(float t, float span, int* victim) {
    for (int k = (int)fminf(t, (float)(replay.count - 1)); k >= 0 && k >= (int)(t - span); --k)
        for (int i = 0; i < REPLAY_JETS; ++i)
            if (replay.frame[k].jet[i].present && (replay.frame[k].jet[i].events & RP_KILL)) { *victim = i; return k; }
    return -1;
}

static Vector3 replay_wreck_position(int victim, int k, float t) {
    for (int n = 0; n < NWRECK; ++n) {
        int i = (wreck_next - 1 - n + 2 * NWRECK) % NWRECK;
        if (wrecks[i].used && wrecks[i].victim == victim) return ned2r(wrecks[i].pos);
    }
    const ReplayJet* j = &replay.frame[k].jet[victim];
    return ned2r(v3add(j->pos, v3scale(j->vel, fmaxf(0.0f, t - k) * .07f)));
}

static void replay_kill_shot(Camera3D* c, int victim, int k, float t, float radius) {
    Vector3 at = replay_wreck_position(victim, k, t);
    float age = (t - k) * .1f, angle = .9f + victim * 1.7f + age * .45f;
    c->position = Vector3Add(at, (Vector3){ radius * cosf(angle), radius * .22f + 5.0f * age, radius * sinf(angle) });
    kill_frame_wreck(&at, &c->position);
    c->target = at; c->fovy = 52;
}

static void replay_camera(void) {
    Camera3D c = { 0 };
    c.up = (Vector3){ 0, 1, 0 }; c.projection = CAMERA_PERSPECTIVE; c.fovy = 58;
    float t = replay.cursor;
    if (replay.view == RV_DIRECTOR) {
        const int SEG = 42;
        int victim = 0, kill = replay_recent_kill(t, 44, &victim);
        int missile = -1; float missile_score = -1;
        if (kill < 0) for (int m = 0; m < VIPER_MAX_MISSILES; ++m) {
            const MissileState* ms = &env.missiles[m];
            if (!ms->active || ms->type == MSL_BOMB) continue;
            float range = ms->target >= 0 && ms->target < env.n_jets ? v3len(v3sub(env.jets[ms->target].rb.pos, ms->pos)) : 1e9f;
            if (!(ms->age < 2.6f || range < 1600.0f)) continue;
            float score = range < 1600.0f ? 2000.0f - range : 100.0f - ms->age;
            if (score > missile_score) { missile_score = score; missile = m; }
        }
        int seg = (int)(t / SEG), alive[REPLAY_JETS], n = 0;
        for (int i = 0; i < REPLAY_JETS; ++i) { ReplayJet s = replay_sample(i, t); if (s.present && s.health > 0) alive[n++] = i; }
        if (kill >= 0) {
            replay.shot_name = "KILL CAM"; replay.shot_jet = victim;
            replay_kill_shot(&c, victim, kill, t, 125.0f);
        } else if (missile >= 0) {
            const MissileState* ms = &env.missiles[missile];
            Vector3 p = ned2r(ms->pos), d = norm3(ned2r(ms->vel));
            Vector3 side = norm3(Vector3CrossProduct(d, c.up)), up = Vector3CrossProduct(side, d);
            replay.shot_name = "MISSILE TRACK"; replay.shot_jet = ms->owner >= 0 ? ms->owner : 0;
            float young = 1.0f - vclampf((ms->age - 0.3f) / 1.4f, 0.0f, 1.0f); young *= young;
            c.position = Vector3Add(Vector3Subtract(p, Vector3Scale(d, 10.5f)), Vector3Add(Vector3Scale(up, 2.3f + 8.0f * young), Vector3Scale(side, 3.4f + 24.0f * young)));
            c.target = Vector3Add(p, Vector3Scale(d, 55.0f - 48.0f * young)); c.fovy = 60;
        } else if (n) {
            int i = alive[seg % n], shot = seg % 4;
            ReplayJet s = replay_sample(i, t);
            Vector3 p = ned2r(s.pos), d = replay_dir(&s);
            Vector3 side = norm3(Vector3CrossProduct(d, c.up));
            replay.shot_jet = i;
            if (shot == 0) {                          /* low-angle fly-by: the camera waits where the jet is about to be */
                ReplayJet a = replay_sample(i, fminf((float)(seg * SEG) + 24.0f, replay_end()));
                Vector3 ap = ned2r(a.pos), ad = replay_dir(&a), as = norm3(Vector3CrossProduct(ad, c.up));
                replay.shot_name = "FLY-BY";
                c.position = Vector3Add(ap, Vector3Add(Vector3Scale(as, (seg & 4) ? -48.0f : 48.0f), (Vector3){ 0, -17.0f, 0 }));
                c.target = p;
                c.fovy = vclampf(2.0f * atanf(26.0f / fmaxf(Vector3Distance(c.position, p), 1.0f)) * RAD2DEG, 9.0f, 62.0f);
            } else if (shot == 1) {
                replay.shot_name = "CHASE";
                c.position = Vector3Add(Vector3Subtract(p, Vector3Scale(d, 27.0f)), Vector3Add((Vector3){ 0, 6.0f, 0 }, Vector3Scale(side, 7.0f)));
                c.target = Vector3Add(p, Vector3Scale(d, 30.0f)); c.fovy = 60;
            } else if (shot == 2) {
                float swing = (t - seg * SEG) / SEG;
                replay.shot_name = "FRONT QUARTER";
                c.position = Vector3Add(p, Vector3Add(Vector3Scale(d, 33.0f - 20.0f * swing), Vector3Add(Vector3Scale(side, 18.0f + 8.0f * swing), (Vector3){ 0, -5.0f, 0 })));
                c.target = p; c.fovy = 46;
            } else {
                int other = -1;
                for (int k = 0; k < n; ++k) if (replay.team[alive[k]] != replay.team[i]) { other = alive[k]; break; }
                Vector3 look = d;
                if (other >= 0) { ReplayJet o = replay_sample(other, t); look = norm3(Vector3Subtract(ned2r(o.pos), p)); }
                Vector3 ls = norm3(Vector3CrossProduct(look, c.up));
                replay.shot_name = "OVER THE SHOULDER";
                c.position = Vector3Add(Vector3Subtract(p, Vector3Scale(look, 36.0f)), Vector3Add((Vector3){ 0, 9.0f, 0 }, Vector3Scale(ls, 9.0f)));
                c.target = Vector3Add(p, Vector3Scale(look, 220.0f)); c.fovy = 52;
            }
        } else { replay.shot_name = "AFTERMATH"; replay_kill_shot(&c, replay.shot_jet, replay.count - 1, t, 180.0f); }
    } else {
        int i = replay.focus;
        ReplayJet s = replay_sample(i, t);
        if (!s.present) { i = replay.focus = 0; s = replay_sample(0, t); }
        if (s.health <= 0 && replay.view != RV_ORBIT) {      /* a few seconds on the wreck, then back to a survivor of that side */
            int k = (int)fminf(t, (float)(replay.count - 1));
            while (k > 0 && !(replay.frame[k].jet[i].events & RP_KILL)) --k;
            if (t - k > 55.0f) for (int o = 0; o < REPLAY_JETS; ++o) {
                ReplayJet other = replay_sample(o, t);
                if (other.present && other.health > 0 && replay.team[o] == replay.team[i]) { i = replay.focus = o; s = other; break; }
            }
        }
        replay.shot_jet = i;
        Vector3 p = ned2r(s.pos), d = replay_dir(&s);
        int dead = s.health <= 0;
        if (dead) {
            int k = (int)fminf(t, (float)(replay.count - 1));
            while (k > 0 && !(replay.frame[k].jet[i].events & RP_KILL)) --k;
            p = replay_wreck_position(i, k, t);
        }
        if (replay.view == RV_ORBIT) {
            replay.shot_name = "FREE ORBIT";
            c.position = Vector3Add(p, (Vector3){ replay.orbit_dist * cosf(replay.orbit_pitch) * sinf(replay.orbit_yaw),
                                                  replay.orbit_dist * sinf(replay.orbit_pitch),
                                                  replay.orbit_dist * cosf(replay.orbit_pitch) * cosf(replay.orbit_yaw) });
            c.target = p;
        } else if (dead) {
            replay.shot_name = "DOWN";
            c.position = Vector3Add(p, (Vector3){ 90.0f, 26.0f, 60.0f }); c.target = p;
        } else {
            replay.shot_name = "CHASE";
            Vector3 up = fabsf(d.y) > .93f ? ned2r(qrot(s.q, v3(0, 0, -1))) : (Vector3){ 0, 1, 0 };
            c.position = Vector3Add(Vector3Subtract(p, Vector3Scale(d, 44.0f)), Vector3Scale(up, 10.0f));
            c.target = Vector3Add(p, Vector3Add(Vector3Scale(d, 110.0f), Vector3Scale(up, 9.0f)));
            c.up = up; c.fovy = 60.0f + 7.0f * s.ab;
        }
    }
    replay_clamp_camera(&c);
    if (g_boom_age < .8f) {                                        /* the blast reaches the camera */
        float amp = (.8f - g_boom_age) * vclampf(1.0f - Vector3Distance(c.position, g_boom_pos) / 900.0f, 0, 1) * 1.4f;
        float s = g_boom_age * 83.0f;
        c.position.x += amp * sinf(s); c.position.y += amp * .7f * sinf(s * 1.37f); c.target.x += amp * .5f * cosf(s * .9f);
    }
    replay.cam = c;
}

/* ------------------------------------------------------------------ drawing */
static float replay_ground(Vector3 p) {
    return viper_ground_height(&env.world,-p.z,p.x);
}

static void replay_drop(Vector3 p, Color color) {
    Vector3 ground = {p.x,replay_ground(p),p.z};
    DrawLine3D(p,ground,color);
    DrawLine3D(Vector3Add(ground,(Vector3){-95,0,-95}),Vector3Add(ground,(Vector3){95,0,95}),color);
    DrawLine3D(Vector3Add(ground,(Vector3){95,0,-95}),Vector3Add(ground,(Vector3){-95,0,95}),color);
}

static void replay_box(int x,int y,int w,int h,const char* title) {
    Color ice = {154,209,255,220};
    DrawRectangle(x,y,w,h,(Color){4,15,35,218});
    DrawRectangleLines(x,y,w,h,Fade(ice,.66f));
    g_display_face = 1;
    DrawText(title,x+10,y+8,14,ice);
    g_display_face = 0;
}

static Color replay_colour(int i) {
    static const Color blue[2] = { {116,224,255,255}, {96,255,208,255} }, red[2] = { {255,103,78,255}, {255,165,84,255} };
    int nth = 0;
    for (int k = 0; k < i; ++k) nth += replay.team[k] == replay.team[i];
    return replay.team[i] ? red[nth & 1] : blue[nth & 1];
}

static void replay_button(Rectangle r, const char* label, int selected, int size) {
    int hover = CheckCollisionPointRec(viewer_mouse(), r);
    DrawRectangleRec(r, selected ? (Color){ 226, 240, 255, 240 } : hover ? (Color){ 52, 98, 150, 230 } : (Color){ 6, 16, 34, 205 });
    DrawRectangleLinesEx(r, 1, (Color){ 154, 209, 255, selected || hover ? 255 : 120 });
    while (size > 9 && MeasureText(label, size) > r.width - 8) --size;
    DrawText(label, (int)(r.x + (r.width - MeasureText(label, size)) * .5f), (int)(r.y + (r.height - size) * .5f), size,
             selected ? (Color){ 6, 16, 34, 255 } : (Color){ 220, 238, 255, 255 });
}

/* view tabs, timeline scrubber and transport buttons, shared by all five views */
static void replay_controls(void) {
    ReplayUI u = replay_ui();
    Color ice={153,214,255,255}, amber={255,189,91,255};
    for (int v = 0; v < RV_COUNT; ++v) replay_button(u.tab[v], v == RV_DIRECTOR ? "3D DIRECTOR" : v == RV_CHASE_BLUE ? "CHASE BLUE" :
                                                     v == RV_CHASE_RED ? "CHASE RED" : v == RV_ORBIT ? "FREE ORBIT" : "HOLOGRAM", replay.view == v, 13);
    DrawRectangleRec(u.bar, (Color){ 3, 10, 24, 190 });
    DrawRectangleLinesEx(u.bar, 1, Fade(ice, .35f));
    float end = fmaxf(1.0f, replay_end());
    int left = (int)u.track.x, width = (int)u.track.width, y = (int)(u.track.y + u.track.height * .5f);
    DrawRectangle(left, y - 1, width, 2, Fade(ice, .45f));
    DrawRectangle(left, y - 2, (int)(width * replay.cursor / end), 4, ice);
    for (int k=0;k<replay.count;++k) {
        int flags = 0;
        for (int i = 0; i < REPLAY_JETS; ++i) flags |= replay.frame[k].jet[i].events;
        if (!flags && k!=replay.merge_frame) continue;
        Color tick=flags&RP_KILL?(Color){255,62,90,255}:flags&RP_LAUNCH?amber:flags&RP_FLARE?Fade(RAYWHITE,.55f):ice;
        int x=left+(int)(k*width/end), h = flags & RP_KILL ? 20 : flags & RP_LAUNCH ? 13 : 8;
        DrawRectangle(x, y - h / 2, flags & RP_KILL ? 3 : 1, h, tick);
    }
    int hx = left + (int)(replay.cursor * width / end);
    DrawRectangle(hx - 3, y - 11, 6, 22, RAYWHITE);
    replay_button(u.play, replay.playing ? "PAUSE  [SPACE]" : "PLAY  [SPACE]", 0, 13);
    for (int k = 0; k < 3; ++k) replay_button(u.speed[k], k == 0 ? "1X" : k == 1 ? "2X" : "4X", replay.speed == (float)(1 << k), 13);
    replay_button(u.hud, "HIDE HUD  [H]", 0, 12);
    replay_button(u.rematch, "REMATCH  [R]", 0, 12);
    replay_button(u.back, "BACK  [ESC]", 0, 12);
    const char* clock = TextFormat("%05.1f / %05.1f S", replay.cursor * .1f, replay_end() * .1f);
    int cx = (int)u.speed[2].x + 62, room = (int)u.hud.x - cx - 12;
    if (MeasureText(clock, 15) < room) DrawText(clock, cx, (int)u.play.y + 8, 15, ice);
    const char* keys = "[LEFT/RIGHT] 1 S   [C] NEXT VIEW   [TAB] JET";
    int used = MeasureText(clock, 15) + 26;
    if (MeasureText(keys, 11) < room - used) DrawText(keys, cx + used, (int)u.play.y + 10, 11, Fade(ice, .75f));
}

static void viewer_end_frame(void);

static void replay_render_3d(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    ReplayJet lead = replay_sample(0, replay.cursor);
    render_world(replay.cam, lead.pos, -1);
    cloud_overlay();
    if (!replay.hud_off) {
        ReplayUI u = replay_ui();
        if (replay.view == RV_DIRECTOR) {
            DrawRectangle(0, 0, W, 64, (Color){ 0, 0, 0, 215 });
            DrawRectangle(0, (int)u.bar.y - 10, W, H - (int)u.bar.y + 10, (Color){ 0, 0, 0, 215 });
        } else DrawRectangleGradientV(0, 0, W, 80, (Color){ 0, 0, 0, 150 }, (Color){ 0, 0, 0, 0 });
        int i = replay.shot_jet;
        ReplayJet s = replay_sample(i, replay.cursor);
        if (u.tab[0].x > 230) DrawText("REPLAY THEATER", 36, 30, 15, RAYWHITE);
        int ny = (int)u.bar.y - 62;
        DrawRectangle(36, ny + 2, 4, 36, replay_colour(i));
        DrawText(g_callsign[i], 48, ny, 20, RAYWHITE);
        DrawText(s.health > 0 ? TextFormat("%s   M %.2f   %.1f G   %.0f M", replay.shot_name, s.mach, s.g, -s.pos.z)
                              : TextFormat("%s   AIRCRAFT LOST", replay.shot_name), 48, ny + 24, 12, replay_colour(i));
        if (replay.view != RV_DIRECTOR) for (int k = 0; k < REPLAY_JETS; ++k) {
            ReplayJet o = replay_sample(k, replay.cursor);
            if (k == i || !o.present || o.health <= 0) continue;
            Vector2 sc;
            if (hud_target_visible(replay.cam, o.pos, &sc)) {
                DrawRectangleLines((int)sc.x - 7, (int)sc.y - 7, 14, 14, replay_colour(k));
                DrawText(g_callsign[k], (int)sc.x - MeasureText(g_callsign[k], 11) / 2, (int)sc.y - 24, 11, replay_colour(k));
            }
        }
        replay_controls();
    }
    viewer_end_frame();
}

/* ------------------------------------------------------------------ the hologram, drawn as anti-aliased screen-space vectors */
typedef struct { Matrix m; float W, H; } HoloView;
static int holo_project(const HoloView* v, Vector3 p, Vector2* s) {
    const Matrix* m = &v->m;
    float x = m->m0 * p.x + m->m4 * p.y + m->m8 * p.z + m->m12, y = m->m1 * p.x + m->m5 * p.y + m->m9 * p.z + m->m13;
    float w = m->m3 * p.x + m->m7 * p.y + m->m11 * p.z + m->m15;
    if (w < 60.0f) return 0;
    s->x = (x / w * .5f + .5f) * v->W; s->y = (.5f - y / w * .5f) * v->H;
    return s->x > -200 && s->y > -200 && s->x < v->W + 200 && s->y < v->H + 200;
}

/* a polyline with soft edges: opaque down the middle, clear at both sides, brightness running from a0 at the tail to a1 */
static void holo_strip(const Vector2* p, int n, float half, Color c, float a0, float a1) {
    if (n < 2) return;
    Vector2 pl = { 0 }, pr = { 0 }, pc = { 0 }; unsigned char pa = 0;
    rlBegin(RL_TRIANGLES);
    for (int k = 0; k < n; ++k) {
        Vector2 d = Vector2Subtract(p[k + 1 < n ? k + 1 : k], p[k > 0 ? k - 1 : k]);
        float len = sqrtf(d.x * d.x + d.y * d.y);
        Vector2 nn = len > 1e-4f ? (Vector2){ -d.y / len, d.x / len } : (Vector2){ 0, 1 };
        Vector2 l = { p[k].x + nn.x * half, p[k].y + nn.y * half }, r = { p[k].x - nn.x * half, p[k].y - nn.y * half };
        unsigned char a = (unsigned char)(c.a * (a0 + (a1 - a0) * (float)k / (float)(n - 1)));
        #define HV(q, alpha) do { rlColor4ub(c.r, c.g, c.b, alpha); rlVertex2f((q).x, (q).y); } while (0)
        if (k) {
            rlCheckRenderBatchLimit(12);
            HV(pl, 0); HV(pc, pa); HV(p[k], a);   HV(pl, 0); HV(p[k], a); HV(l, 0);
            HV(pc, pa); HV(pr, 0); HV(r, 0);      HV(pc, pa); HV(r, 0); HV(p[k], a);
        }
        #undef HV
        pl = l; pr = r; pc = p[k]; pa = a;
    }
    rlEnd();
}

static void holo_ring(Vector2 c, float r, float half, Color col) {
    Vector2 p[66];
    for (int k = 0; k < 66; ++k) { float a = 6.2831853f * k / 64.0f; p[k] = (Vector2){ c.x + cosf(a) * r, c.y + sinf(a) * r }; }
    holo_strip(p, 66, half, col, 1, 1);
}

static Texture2D holo_dot_texture(void) {
    static Texture2D dot;
    if (!dot.id) {
        Image img = GenImageColor(32, 32, BLANK);
        for (int y = 0; y < 32; ++y) for (int x = 0; x < 32; ++x) {
            float dx = (x - 15.5f) / 15.5f, dy = (y - 15.5f) / 15.5f, d = sqrtf(dx * dx + dy * dy);
            ImageDrawPixel(&img, x, y, (Color){ 255, 255, 255, (unsigned char)(255 * vclampf((1.0f - d) * 2.2f, 0, 1)) });
        }
        dot = LoadTextureFromImage(img); UnloadImage(img);
        GenTextureMipmaps(&dot); SetTextureFilter(dot, TEXTURE_FILTER_TRILINEAR);
    }
    return dot;
}

#define HOLO_N 121
/* evenly spaced terrain dot grid on a world-anchored lattice, with elevation contours picking out the ridges */
static void holo_terrain(const HoloView* view, Vector3 center, float radius, Vector3 eye) {
    static float height[HOLO_N][HOLO_N]; static Vector2 scr[HOLO_N][HOLO_N]; static unsigned char seen[HOLO_N][HOLO_N];
    static float cached_x = 1e30f, cached_z, cached_step; static const float* cached_map; static unsigned cached_seed;
    float step = 200.0f * fmaxf(1.0f, roundf(radius / 64.0f / 200.0f));
    float x0 = (floorf(center.x / step) - HOLO_N / 2) * step, z0 = (floorf(center.z / step) - HOLO_N / 2) * step;
    if (x0 != cached_x || z0 != cached_z || step != cached_step || cached_map != env.world.heightmap || cached_seed != seed) {
        for (int a = 0; a < HOLO_N; ++a) for (int b = 0; b < HOLO_N; ++b)
            height[a][b] = replay_ground((Vector3){ x0 + a * step, 0, z0 + b * step });
        cached_x = x0; cached_z = z0; cached_step = step; cached_map = env.world.heightmap; cached_seed = seed;
    }
    float sea = g_water_level, reach = step * (HOLO_N / 2 - 1);
    static float fade[HOLO_N][HOLO_N];
    for (int a = 0; a < HOLO_N; ++a) for (int b = 0; b < HOLO_N; ++b) {
        Vector3 p = { x0 + a * step, fmaxf(height[a][b], sea), z0 + b * step };
        seen[a][b] = (unsigned char)holo_project(view, p, &scr[a][b]);
        float dx = p.x - center.x, dz = p.z - center.z, d = sqrtf(dx * dx + dz * dz) / reach;
        float edge = 1.0f - cl_smooth(.52f, .98f, d);
        float far_ = 1.0f - .55f * vclampf((Vector3Distance(p, eye) - radius * .8f) / (radius * 1.4f), 0, 1);
        fade[a][b] = edge * far_;
    }
    Texture2D dot = holo_dot_texture();
    Rectangle src = { 0, 0, 32, 32 };
    for (int a = 1; a < HOLO_N - 1; ++a) for (int b = 1; b < HOLO_N - 1; ++b) {
        if (!seen[a][b] || fade[a][b] < .03f) continue;
        float h = height[a][b], peak = vclampf((h - sea) / 2600.0f, 0, 1);
        float shade_ = vclampf(.62f - (height[a + 1][b] - height[a - 1][b] + .7f * (height[a][b + 1] - height[a][b - 1])) / (step * 2.6f), .22f, 1.0f);
        Color c = h <= sea ? (Color){ 28, 74, 168, (unsigned char)(110 * fade[a][b]) }
                           : (Color){ (unsigned char)(34 + 120 * peak * shade_), (unsigned char)fminf(250.0f, 104 + 140 * peak * shade_ + 30 * shade_), 255,
                                      (unsigned char)((105 + 150 * shade_) * fade[a][b]) };
        float size = h <= sea ? 2.4f : 3.0f + 1.2f * peak;
        DrawTexturePro(dot, src, (Rectangle){ scr[a][b].x - size * .5f, scr[a][b].y - size * .5f, size, size }, (Vector2){ 0 }, 0, c);
    }
    /* contour lines every 450 m (marching squares on the same lattice) */
    for (int level = 1; level <= 8; ++level) {
        float iso = sea + 60.0f + 450.0f * (level - 1);
        for (int a = 0; a < HOLO_N - 1; ++a) for (int b = 0; b < HOLO_N - 1; ++b) {
            if (!(seen[a][b] && seen[a + 1][b] && seen[a][b + 1] && seen[a + 1][b + 1]) || fade[a][b] < .06f) continue;
            const int ca[4] = { a, a + 1, a + 1, a }, cb[4] = { b, b, b + 1, b + 1 };
            Vector2 cut[4]; int n = 0;
            for (int e = 0; e < 4; ++e) {
                float h0 = height[ca[e]][cb[e]], h1 = height[ca[(e + 1) & 3]][cb[(e + 1) & 3]];
                if ((h0 < iso) == (h1 < iso)) continue;
                cut[n++] = Vector2Lerp(scr[ca[e]][cb[e]], scr[ca[(e + 1) & 3]][cb[(e + 1) & 3]], (iso - h0) / (h1 - h0));
            }
            Color c = { 70, 168, 255, (unsigned char)((level >= 4 ? 96 : 54) * fade[a][b]) };
            for (int k = 0; k + 1 < n; k += 2) DrawLineV(cut[k], cut[k + 1], c);
        }
    }
}

static void replay_render(void) {
    if (replay.view != RV_HOLOGRAM) { replay_render_3d(); return; }
    int W = GetScreenWidth(), H = GetScreenHeight(), index = (int)vclampf(replay.cursor, 0, (float)(replay.count-1));
    const ReplayFrame* frame = &replay.frame[index];
    int n_jets = 0;
    while (n_jets < REPLAY_JETS && replay.frame[0].jet[n_jets].present) ++n_jets;
    Vector3 aircraft[REPLAY_JETS], mean = { 0 };
    float spread = 0; int living = 0;
    for (int i = 0; i < n_jets; ++i) aircraft[i] = ned2r(replay_sample(i, replay.cursor).pos);
    for (int i = 0; i < n_jets; ++i) if (frame->jet[i].health > 0) { mean = Vector3Add(mean, aircraft[i]); ++living; }
    if (living) mean = Vector3Scale(mean, 1.0f / living); else mean = aircraft[0];
    for (int i = 0; i < n_jets; ++i) if (frame->jet[i].health > 0) spread = fmaxf(spread, 2.0f * Vector3Distance(aircraft[i], mean));
    Color ice={153,214,255,255}, amber={255,189,91,255};
    Vector3 center = replay.auto_frame ? mean : ned2r(replay.frame[0].jet[0].pos);
    center.y *= .38f;
    float radius = replay.zoom*fmaxf(1,spread/20000.f);
    Vector3 eye = Vector3Add(center,(Vector3){cosf(replay.yaw)*cosf(replay.pitch)*radius,sinf(replay.pitch)*radius,sinf(replay.yaw)*cosf(replay.pitch)*radius});
    Camera3D camera = { eye, center, { 0, 1, 0 }, 47, CAMERA_PERSPECTIVE };
    HoloView view = { MatrixMultiply(MatrixLookAt(eye, center, camera.up), MatrixPerspective(47.0f * DEG2RAD, (double)W / H, 20.0, 140000.0)), (float)W, (float)H };
    BeginDrawing();
    DrawRectangleGradientV(0,0,W,H,(Color){2,8,22,255},(Color){4,20,48,255});
    rlDrawRenderBatchActive(); rlDisableBackfaceCulling();
    BeginBlendMode(BLEND_ADDITIVE);
    holo_terrain(&view, center, radius, eye);
    static Vector2 path[REPLAY_FRAMES + 1];
    /* flight ribbons: one continuous glow per aircraft (split only where a wave replaced it or it was lost) */
    for (int i = 0; i < n_jets; ++i) {
        Color c = replay_colour(i);
        int n = 0;
        for (int k = 0; k <= index + 1; ++k) {
            Vector3 p; int ok = 0, split = k > 0 && k <= index && replay.frame[k].jet[i].gen != replay.frame[k - 1].jet[i].gen;
            if (k <= index) { const ReplayJet* j = &replay.frame[k].jet[i]; p = ned2r(j->pos); ok = j->present && (k == 0 || replay.frame[k - 1].jet[i].health > 0 || split); }
            else { p = aircraft[i]; ok = frame->jet[i].health > 0; }
            Vector2 s_;
            if (ok) ok = holo_project(&view, p, &s_);
            if ((!ok || split || k == index + 1) && n) {
                if (ok && !split && k == index + 1) path[n++] = s_;
                float tail = vclampf(1.0f - n / 900.0f, .28f, .75f);
                holo_strip(path, n, 7.0f, (Color){ c.r, c.g, c.b, 58 }, tail * .6f, 1);
                holo_strip(path, n, 1.7f, (Color){ c.r, c.g, c.b, 245 }, tail, 1);
                n = 0;
                if (!ok || k == index + 1) continue;
            }
            if (ok && (!n || fabsf(s_.x - path[n - 1].x) + fabsf(s_.y - path[n - 1].y) > 2.2f)) path[n++] = s_;
        }
    }
    /* missile tracks */
    for (int k = 2; k <= index; k += 2) {
        const ReplayFrame* curr = &replay.frame[k], * last = curr - 2;
        for (int q = 0; q < curr->missile_count; ++q) {
            const ReplayMissile* m = &replay.missile[curr->missile_start + q];
            for (int p = 0; p < last->missile_count; ++p) {
                const ReplayMissile* b = &replay.missile[last->missile_start + p];
                if (m->serial != b->serial) continue;
                Vector2 a_, b_;
                if (holo_project(&view, ned2r(b->pos), &a_) && holo_project(&view, ned2r(m->pos), &b_)) {
                    Vector2 seg[2] = { a_, b_ };
                    holo_strip(seg, 2, 1.3f, m->team ? (Color){ 255, 118, 40, 220 } : (Color){ 255, 205, 110, 220 }, 1, 1);
                }
                break;
            }
        }
    }
    /* events and aircraft */
    for (int k = 1; k <= index; ++k) for (int i = 0; i < n_jets; ++i) {
        const ReplayJet* j = &replay.frame[k].jet[i];
        Vector2 s_;
        if ((j->events & RP_LAUNCH) && holo_project(&view, ned2r(j->pos), &s_)) DrawPolyLinesEx(s_, 4, 6.0f, 0, 1.3f, amber);
        else if ((j->events & RP_FLARE) && !(replay.frame[k - 1].jet[i].events & RP_FLARE) && !(k > 3 && (replay.frame[k - 3].jet[i].events & RP_FLARE)) &&
                 holo_project(&view, ned2r(j->pos), &s_)) holo_ring(s_, 2.6f, 1.4f, Fade(RAYWHITE, .75f));
    }
    for (int i = 0; i < n_jets; ++i) {
        ReplayJet j = replay_sample(i, replay.cursor);
        if (j.health <= 0) continue;
        Color c = replay_colour(i);
        Vector2 at, ahead, foot;
        if (!holo_project(&view, aircraft[i], &at)) continue;
        Vector3 ground = { aircraft[i].x, fmaxf(replay_ground(aircraft[i]), g_water_level), aircraft[i].z };
        if (holo_project(&view, ground, &foot)) {
            Vector2 drop[2] = { at, foot };
            holo_strip(drop, 2, 1.0f, Fade(ice, .55f), 1, .5f);
            holo_ring(foot, 3.5f, 1.2f, Fade(ice, .5f));
        }
        Vector2 d = { 1, 0 };
        if (holo_project(&view, Vector3Add(aircraft[i], Vector3Scale(replay_dir(&j), 400.0f)), &ahead)) d = Vector2Normalize(Vector2Subtract(ahead, at));
        Vector2 side = { -d.y, d.x };
        Vector2 nose = Vector2Add(at, Vector2Scale(d, 13)), notch = Vector2Subtract(at, Vector2Scale(d, 3));
        Vector2 left = Vector2Add(Vector2Subtract(at, Vector2Scale(d, 9)), Vector2Scale(side, 8)), right = Vector2Subtract(Vector2Subtract(at, Vector2Scale(d, 9)), Vector2Scale(side, 8));
        DrawTriangle(nose, left, notch, Fade(c, .75f)); DrawTriangle(nose, notch, left, Fade(c, .75f));
        DrawTriangle(nose, notch, right, Fade(c, .75f)); DrawTriangle(nose, right, notch, Fade(c, .75f));
        Vector2 outline[5] = { nose, left, notch, right, nose };
        for (int k = 0; k < 4; ++k) { Vector2 e[2] = { outline[k], outline[k + 1] }; holo_strip(e, 2, 1.4f, RAYWHITE, 1, 1); }
    }
    /* one thin expanding ring at each kill, settling to a small marker */
    for (int k = 0; k <= index; ++k) for (int i = 0; i < n_jets; ++i) if (replay.frame[k].jet[i].events & RP_KILL) {
        Vector2 s_;
        if (!holo_project(&view, ned2r(replay.frame[k].jet[i].pos), &s_)) continue;
        float age = (replay.cursor - k) * .1f;
        holo_ring(s_, 13.0f, 1.8f, (Color){ 255, 48, 84, 255 });
        if (age >= 0 && age < 2.6f) holo_ring(s_, 13.0f + 62.0f * (1.0f - expf(-1.8f * age)), 1.8f, (Color){ 255, 48, 84, (unsigned char)(255 * (1.0f - age / 2.6f)) });
    }
    rlDrawRenderBatchActive(); EndBlendMode(); rlDrawRenderBatchActive(); rlEnableBackfaceCulling();
    for (int i = 0; i < n_jets; ++i) {
        Vector2 at;
        if (frame->jet[i].health > 0 && holo_project(&view, aircraft[i], &at)) {
            const char* who = frame->jet[i].gen >= 1 && frame->jet[i].gen <= 3 ? ACES[frame->jet[i].gen - 1].name : replay.name[i];
            DrawText(who, (int)at.x + 14, (int)at.y + 6 + 2 * i, 11, replay_colour(i));
        }
    }
    int placed_n = 0; Rectangle placed[16];
    for (int k = 0; k <= index; ++k) for (int i = 0; i < n_jets; ++i) if (replay.frame[k].jet[i].events & RP_KILL) {
        Vector2 s_;
        if (placed_n >= 16 || !holo_project(&view, ned2r(replay.frame[k].jet[i].pos), &s_)) continue;
        const char* who = replay.frame[k].jet[i].gen >= 1 && replay.frame[k].jet[i].gen <= 3 ? ACES[replay.frame[k].jet[i].gen - 1].name : replay.name[i];
        const char* tag = TextFormat("SPLASH  %s", who);
        Rectangle box = { s_.x + 30, s_.y - 40, (float)MeasureText(tag, 13) + 16, 22 };
        for (int pass = 0; pass < placed_n; ++pass)
            for (int p = 0; p < placed_n; ++p) if (CheckCollisionRecs(box, placed[p])) box.y = placed[p].y - 26;
        placed[placed_n++] = box;
        DrawLineEx((Vector2){ s_.x + 10, s_.y - 9 }, (Vector2){ box.x, box.y + box.height }, 1.2f, (Color){ 255, 78, 106, 220 });
        DrawRectangleRec(box, (Color){ 24, 4, 14, 225 }); DrawRectangleLinesEx(box, 1, (Color){ 255, 62, 90, 255 });
        DrawText(tag, (int)box.x + 8, (int)box.y + 5, 13, (Color){ 255, 205, 212, 255 });
    }
    /* a whisper of CRT: fine scanlines and a vignette */
    for (int y=2;y<H;y+=3) DrawRectangle(0,y,W,1,(Color){0,4,12,18});
    DrawRectangleGradientH(0,0,W/7,H,(Color){0,3,10,125},(Color){0,3,10,0});
    DrawRectangleGradientH(W-W/7,0,W/7,H,(Color){0,3,10,0},(Color){0,3,10,125});
    if (replay.hud_off) { viewer_end_frame(); return; }
    ReplayUI u = replay_ui();
    DrawRectangleLines(12,12,W-24,H-24,Fade(ice,.6f));
    replay_box(24,62,252,120,"FLIGHT RECORD");
    DrawText(TextFormat("TIME > %05.1f S",replay.cursor*.1f),35,90,14,ice);
    DrawText(TextFormat("SCENARIO > %s",MODE_NAMES[g_mode]),35,112,14,ice);
    ReplayJet lead = replay_sample(0, replay.cursor);
    DrawText(TextFormat("X %+.0f  Y %+.0f",lead.pos.y,lead.pos.x),35,134,14,ice);
    DrawText(TextFormat("ALT %.0f M   MACH %.2f",-lead.pos.z,lead.mach),35,156,14,ice);
    replay_box(W-276,62,252,137,"EVALUATION");
    int rank = g_rank >= 0 ? g_rank : g_result && !g_spectate ? match_rank() : -1;
    DrawText(rank >= 0 ? RANK_NAMES[rank] : "-",W-64,83,44,RAYWHITE);
    int hostile = 0, hostile_n = 0, missiles = frame->missile_count;
    for (int i=0;i<n_jets;++i) if (replay.team[i]) { ++hostile_n; hostile += frame->jet[i].health>0; }
    DrawText(TextFormat("BANDITS > %d/%d",hostile,hostile_n),W-265,90,14,ice);
    DrawText(TextFormat("MISSILES > %d",missiles),W-265,114,14,ice);
    DrawText(TextFormat("PEAK G > %.1f",replay.peak_g),W-265,138,14,ice);
    DrawText(isfinite(replay.closest)?TextFormat("MERGE > %.2f KM",replay.closest*.001f):"MERGE > -",W-265,162,14,ice);
    int panel_h = 88 + 20*n_jets, panel_y=(int)u.bar.y - 10 - panel_h;
    replay_box(W-314,panel_y,290,panel_h,"NEURAL INTENT");
    for (int i=0;i<n_jets;++i) {
        const ReplayJet* j=&frame->jet[i];
        const char* ref=j->health<=0?"LOST":j->ref<VIPER_N_REF?REF_NAMES[j->ref]:"HOLD";
        const char* confidence=j->confidence&&j->health>0?TextFormat(" %d%%",j->confidence-1):"";
        const char* who = j->gen>=1&&j->gen<=3?ACES[j->gen-1].name:replay.name[i];
        DrawText(TextFormat("%s  %s%s",who,ref,confidence),W-303,panel_y+30+i*20,13,replay_colour(i));
    }
    int log_y = panel_y+34+n_jets*20;
    DrawText("AI DECISION LOG",W-303,log_y,12,ice);
    int lines = 0;
    static const char* weapon_names[] = {"HOLD","AIM-120","AIM-9X","HARM","BOMB","GUN"};
    for (int k=replay.decision_count-1;k>=0 && lines<2;--k) {
        const ReplayDecision* d=&replay.decision[k];
        if (d->tick > replay.cursor*10) continue;
        const ReplayDecision* previous=NULL;
        for (int b=k-1;b>=0;--b)
            if (replay.decision[b].jet == d->jet) { previous=&replay.decision[b]; break; }
        const char* text=NULL;
        unsigned int probability=0;
        if (d->weapon && (!previous || d->weapon!=previous->weapon)) {
            text=TextFormat("FIRE %s",weapon_names[d->weapon]);
            probability=d->weapon_pct;
        } else if (d->cm>=VCM_FLARE && (!previous || d->cm!=previous->cm)) {
            text="FLARE"; probability=d->cm_pct;
        } else if (!previous || d->ref!=previous->ref) {
            text=REF_NAMES[d->ref]; probability=d->ref_pct;
        }
        if (!text) continue;
        DrawText(TextFormat("%05.1f %s %s %u%%",d->tick*.01f,replay.name[d->jet],text,probability),
                 W-303,log_y+18+lines*17,11,replay_colour(d->jet));
        ++lines;
    }
    int plan_y = (int)u.bar.y - 156;
    replay_box(24,plan_y,218,146,"PLAN VIEW");
    DrawRectangleLines(43,plan_y+38,180,87,(Color){222,72,79,180});
    int mx = 133, my = plan_y + 81;
    for (int k=1;k<=index;++k) for (int i=0;i<n_jets;++i) {
        if (replay.frame[k].jet[i].gen != replay.frame[k-1].jet[i].gen) continue;
        Vector3 a = ned2r(replay.frame[k-1].jet[i].pos), b = ned2r(replay.frame[k].jet[i].pos);
        DrawLine(mx+(int)vclampf((a.x-center.x)*.0038f,-89,89),my+(int)vclampf((a.z-center.z)*.0038f,-43,43),
                 mx+(int)vclampf((b.x-center.x)*.0038f,-89,89),my+(int)vclampf((b.z-center.z)*.0038f,-43,43),replay_colour(i));
    }
    replay_controls();
    viewer_end_frame();
}

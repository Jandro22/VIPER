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
    int view, hud_off, focus, fx_dirty;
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
    replay.hud_off = 0; replay.focus = 0; replay.fx_dirty = 1;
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

static void replay_update(float dt) {
    if (IsKeyPressed(KEY_ESCAPE)) { replay_close(); return; }
    if (IsKeyPressed(KEY_R)) { viewer_reset_match(g_mode,g_diff,g_spectate,ST_COUNTDOWN); return; }
    if (IsKeyPressed(KEY_C)) replay_set_view((replay.view + 1) % RV_COUNT);
    if (IsKeyPressed(KEY_H)) replay.hud_off ^= 1;
    if (IsKeyPressed(KEY_TAB)) replay_cycle_focus();
    if (IsKeyPressed(KEY_SPACE)) {
        if (!replay.playing && replay.cursor >= replay_end()) replay.cursor = 0;
        replay.playing ^= 1;
    }
    if (IsKeyPressed(KEY_ONE)) replay.speed = 1;
    if (IsKeyPressed(KEY_TWO)) replay.speed = 2;
    if (IsKeyPressed(KEY_THREE)) replay.speed = 4;
    if (IsKeyPressed(KEY_F)) replay.auto_frame ^= 1;
    if (IsKeyPressed(KEY_LEFT)) { replay.cursor -= 10; replay.playing = 0; }
    if (IsKeyPressed(KEY_RIGHT)) { replay.cursor += 10; replay.playing = 0; }
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) && !IsWindowHidden()) {
        Vector2 point = GetMousePosition();
        if (point.y > GetScreenHeight()-66) {
            replay.cursor = (point.x-36)*replay_end()/fmaxf(GetScreenWidth()-72.f,1);
            replay.playing = 0;
        } else {
            Vector2 movement = GetMouseDelta();
            if (replay.view == RV_HOLOGRAM) {
                replay.yaw -= movement.x*.006f;
                replay.pitch = vclampf(replay.pitch-movement.y*.006f,.16f,1.42f);
            } else if (replay.view == RV_ORBIT) {
                replay.orbit_yaw -= movement.x*.005f;
                replay.orbit_pitch = vclampf(replay.orbit_pitch+movement.y*.005f,-1.3f,1.4f);
            }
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
            c.position = Vector3Add(Vector3Subtract(p, Vector3Scale(d, 10.5f)), Vector3Add(Vector3Scale(up, 2.3f), Vector3Scale(side, 3.4f)));
            c.target = Vector3Add(p, Vector3Scale(d, 55.0f)); c.fovy = 60;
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

static void replay_timeline(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    Color ice={153,214,255,255}, amber={255,189,91,255};
    int left=36, width=W-72, y=H-57;
    float end = fmaxf(1.0f, replay_end());
    DrawLine(left,y,left+width,y,ice);
    for (int k=0;k<replay.count;++k) {
        int flags = 0;
        for (int i = 0; i < REPLAY_JETS; ++i) flags |= replay.frame[k].jet[i].events;
        if (!flags && k!=replay.merge_frame) continue;
        Color tick=flags&RP_KILL?RED:flags&RP_LAUNCH?amber:flags&RP_FLARE?RAYWHITE:ice;
        int x=left+(int)(k*width/end);
        DrawLine(x,y-(flags&RP_KILL?11:7),x,y+6,tick);
    }
    DrawRectangle(left+(int)(replay.cursor*width/end)-2,y-9,5,19,RAYWHITE);
    DrawText(TextFormat("[SPACE] %s   [LEFT/RIGHT] 1 S   [1/2/3] %.0fX   [C] VIEW MODE: %s%s   [H] HUD   [R] REMATCH   [ESC] BACK",
                        replay.playing?"PAUSE":"PLAY",replay.speed,REPLAY_VIEWS[replay.view],
                        replay.view==RV_HOLOGRAM?(replay.auto_frame?"   [F] AUTO":"   [F] FIXED"):replay.view==RV_DIRECTOR?"":"   [TAB] JET"),left,y+15,13,ice);
}

static void replay_render_3d(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    ReplayJet lead = replay_sample(0, replay.cursor);
    render_world(replay.cam, lead.pos, -1);
    cloud_overlay();
    if (!replay.hud_off) {
        if (replay.view == RV_DIRECTOR) {
            DrawRectangle(0, 0, W, 34, (Color){ 0, 0, 0, 215 });
            DrawRectangle(0, H - 92, W, 92, (Color){ 0, 0, 0, 215 });
        } else DrawRectangleGradientV(0, H - 100, W, 100, (Color){ 0, 0, 0, 0 }, (Color){ 0, 0, 0, 190 });
        int i = replay.shot_jet;
        ReplayJet s = replay_sample(i, replay.cursor);
        DrawText(TextFormat("REPLAY THEATER  //  %s", REPLAY_VIEWS[replay.view]), 36, 10, 15, RAYWHITE);
        const char* clock = TextFormat("%05.1f / %05.1f S", replay.cursor * .1f, replay_end() * .1f);
        DrawText(clock, W - 36 - MeasureText(clock, 15), 10, 15, RAYWHITE);
        DrawRectangle(36, H - 134, 4, 34, replay_colour(i));
        DrawText(g_callsign[i], 48, H - 136, 20, RAYWHITE);
        DrawText(s.health > 0 ? TextFormat("%s   M %.2f   %.1f G   %.0f M", replay.shot_name, s.mach, s.g, -s.pos.z)
                              : TextFormat("%s   AIRCRAFT LOST", replay.shot_name), 48, H - 114, 12, replay_colour(i));
        if (replay.view != RV_DIRECTOR) for (int k = 0; k < REPLAY_JETS; ++k) {
            ReplayJet o = replay_sample(k, replay.cursor);
            if (k == i || !o.present || o.health <= 0) continue;
            Vector2 sc;
            if (hud_target_visible(replay.cam, o.pos, &sc)) {
                DrawRectangleLines((int)sc.x - 7, (int)sc.y - 7, 14, 14, replay_colour(k));
                DrawText(g_callsign[k], (int)sc.x - MeasureText(g_callsign[k], 11) / 2, (int)sc.y - 24, 11, replay_colour(k));
            }
        }
        replay_timeline();
    }
    EndDrawing();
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
    Color ice={153,214,255,255};
    Vector3 center = replay.auto_frame ? mean : ned2r(replay.frame[0].jet[0].pos);
    center.y *= .38f;
    float radius = replay.zoom*fmaxf(1,spread/20000.f);
    Camera3D camera = {0};
    camera.target = center;
    camera.position = Vector3Add(center,(Vector3){cosf(replay.yaw)*cosf(replay.pitch)*radius,sinf(replay.pitch)*radius,sinf(replay.yaw)*cosf(replay.pitch)*radius});
    camera.up = (Vector3){0,1,0}; camera.fovy = 47; camera.projection = CAMERA_PERSPECTIVE;
    BeginDrawing();
    DrawRectangleGradientV(0,0,W,H,(Color){2,9,24,255},(Color){5,22,51,255});
    rlSetClipPlanes(20,140000);
    BeginMode3D(camera);
    const int grid_step = 450, grid_radius = 39;
    float x0 = floorf(center.x/grid_step)*grid_step, z0 = floorf(center.z/grid_step)*grid_step;
    rlBegin(RL_LINES);
    for (int a=-grid_radius; a<=grid_radius; ++a) {
        for (int b=-grid_radius; b<=grid_radius; ++b) {
            Vector3 p = {x0+a*grid_step,0,z0+b*grid_step};
            p.y = replay_ground(p);
            float peak = vclampf((p.y+350)/3700,0,1);
            float edge = 1.f-.53f*(float)(abs(a)>abs(b)?abs(a):abs(b))/grid_radius;
            rlColor4ub((unsigned char)(18+43*peak),(unsigned char)((70+115*peak)*edge),(unsigned char)((156+90*peak)*edge),255);
            rlVertex3f(p.x-30,p.y,p.z); rlVertex3f(p.x+30,p.y,p.z);
        }
    }
    rlEnd();
    for (int k=1;k<=index;++k) {
        const ReplayFrame* curr=&replay.frame[k];
        const ReplayFrame* last=curr-1;
        for (int i=0;i<n_jets;++i) {
            const ReplayJet* j=&curr->jet[i];
            if (j->gen != last->jet[i].gen || last->jet[i].health <= 0) continue;
            Vector3 p = ned2r(j->pos);
            DrawLine3D(ned2r(last->jet[i].pos),p,replay_colour(i));
            if (j->ref != last->jet[i].ref || j->events) {
                Color event = j->events&RP_KILL ? RED : j->events&RP_LAUNCH ? (Color){255,189,91,255} : j->events&RP_FLARE ? RAYWHITE : replay_colour(i);
                DrawCircle3D(p,j->events?160.f:65.f,(Vector3){1,0,0},90,event);
                if (j->events&(RP_LAUNCH|RP_KILL)) replay_drop(p,Fade(event,.5f));
            }
        }
        if ((k&1) == 0) continue;
        for (int q=0;q<curr->missile_count;++q) {
            const ReplayMissile* m=&replay.missile[curr->missile_start+q];
            for (int p=0;p<last->missile_count;++p) {
                const ReplayMissile* before=&replay.missile[last->missile_start+p];
                if (m->serial==before->serial) {
                    DrawLine3D(ned2r(before->pos),ned2r(m->pos),m->team?ORANGE:(Color){255,189,91,255});
                    break;
                }
            }
        }
    }
    /* faint bloom around the flight ribbons and the splash rings */
    rlDrawRenderBatchActive(); rlDisableDepthMask(); rlDisableBackfaceCulling(); BeginBlendMode(BLEND_ADDITIVE);
    for (int i=0;i<n_jets;++i) {
        Color c = replay_colour(i);
        for (int k=3;k<=index;k+=3) {
            const ReplayJet* a=&replay.frame[k-3].jet[i], * b=&replay.frame[k].jet[i];
            if (a->gen != b->gen || a->health <= 0) continue;
            float fresh = vclampf(1.0f - (index-k)/600.0f, .35f, 1.0f);
            bold_segment(ned2r(a->pos),ned2r(b->pos),camera.position,radius*.0050f,Fade(c,.14f*fresh));
            bold_segment(ned2r(a->pos),ned2r(b->pos),camera.position,radius*.0017f,Fade(c,.26f*fresh));
        }
    }
    for (int k=0;k<=index;++k) for (int i=0;i<n_jets;++i) if (replay.frame[k].jet[i].events&RP_KILL) {
        Vector3 p = ned2r(replay.frame[k].jet[i].pos);
        float age = (replay.cursor-k)*.1f, grow = 1.0f-expf(-1.7f*fmaxf(age,0.0f)), pulse = vclampf(1.0f-age/3.0f,0,1);
        Vector3 ax = {1,0,0}, az = {0,0,1};
        ring_strip(p,ax,az,260.0f+460.0f*grow,120.0f,(Color){232,24,58,235});
        if (pulse > 0) ring_strip(p,ax,az,360.0f+1800.0f*grow,80.0f+230.0f*grow,(Color){255,40,72,(unsigned char)(230*pulse)});
    }
    rlDrawRenderBatchActive(); EndBlendMode(); rlEnableDepthMask(); rlEnableBackfaceCulling();
    for (int i=0;i<n_jets;++i) {
        ReplayJet j = replay_sample(i, replay.cursor);
        if (j.health <= 0) continue;
        Vector3 f = ned2r(qrot(j.q,v3(1,0,0))), up = ned2r(qrot(j.q,v3(0,0,-1)));
        Vector3 right = Vector3CrossProduct(f,up);
        Vector3 nose=Vector3Add(aircraft[i],Vector3Scale(f,420));
        Vector3 tail=Vector3Subtract(aircraft[i],Vector3Scale(f,240));
        DrawLine3D(nose,Vector3Add(tail,Vector3Scale(right,210)),replay_colour(i));
        DrawLine3D(nose,Vector3Subtract(tail,Vector3Scale(right,210)),replay_colour(i));
        replay_drop(aircraft[i],Fade(ice,.75f));
    }
    EndMode3D();
    for (int k=0;k<=index;++k) for (int i=0;i<n_jets;++i) if (replay.frame[k].jet[i].events&RP_KILL) {
        Vector2 s;
        if (hud_target_visible(camera, replay.frame[k].jet[i].pos, &s)) {
            DrawText("SPLASH", (int)s.x+14, (int)s.y-20, 17, (Color){255,62,90,255});
            DrawText(g_callsign[i], (int)s.x+14, (int)s.y, 11, (Color){255,150,160,255});
        }
    }
    /* CRT: scanlines, a slow refresh band and a soft vignette */
    for (int y=3;y<H;y+=4) DrawLine(0,y,W,y,(Color){1,5,13,52});
    int band = (int)fmod(GetTime()*85.0, (double)(H+260)) - 130;
    DrawRectangleGradientV(0,band-70,W,70,(Color){110,190,255,0},(Color){110,190,255,15});
    DrawRectangleGradientV(0,band,W,26,(Color){110,190,255,15},(Color){110,190,255,0});
    DrawRectangleGradientH(0,0,W/6,H,(Color){0,3,10,140},(Color){0,3,10,0});
    DrawRectangleGradientH(W-W/6,0,W/6,H,(Color){0,3,10,0},(Color){0,3,10,140});
    if (replay.hud_off) { EndDrawing(); return; }
    DrawRectangleLines(18,18,W-36,H-36,Fade(ice,.76f));
    DrawRectangleLines(W/2-194,H/2-97,388,194,(Color){194,53,59,69});
    replay_box(34,34,252,120,"FLIGHT RECORD");
    DrawText(TextFormat("TIME > %05.1f S",replay.cursor*.1f),45,62,14,ice);
    DrawText(TextFormat("SCENARIO > %s",MODE_NAMES[g_mode]),45,84,14,ice);
    ReplayJet lead = replay_sample(0, replay.cursor);
    DrawText(TextFormat("X %+.0f  Y %+.0f",lead.pos.y,lead.pos.x),45,106,14,ice);
    DrawText(TextFormat("ALT %.0f M   MACH %.2f",-lead.pos.z,lead.mach),45,128,14,ice);
    replay_box(W-294,34,260,137,"EVALUATION");
    int rank = g_rank >= 0 ? g_rank : g_result && !g_spectate ? match_rank() : -1;
    DrawText(rank >= 0 ? RANK_NAMES[rank] : "-",W-82,55,44,RAYWHITE);
    int hostile = 0, hostile_n = 0, missiles = frame->missile_count;
    for (int i=0;i<n_jets;++i) if (replay.team[i]) { ++hostile_n; hostile += frame->jet[i].health>0; }
    DrawText(TextFormat("BANDITS > %d/%d",hostile,hostile_n),W-283,62,14,ice);
    DrawText(TextFormat("MISSILES > %d",missiles),W-283,86,14,ice);
    DrawText(TextFormat("PEAK G > %.1f",replay.peak_g),W-283,110,14,ice);
    DrawText(isfinite(replay.closest)?TextFormat("MERGE > %.2f KM",replay.closest*.001f):"MERGE > -",W-283,134,14,ice);
    int panel_h = 88 + 20*n_jets, panel_y=H-88-panel_h;
    replay_box(W-324,panel_y,290,panel_h,"NEURAL INTENT");
    for (int i=0;i<n_jets;++i) {
        const ReplayJet* j=&frame->jet[i];
        const char* ref=j->health<=0?"LOST":j->ref<VIPER_N_REF?REF_NAMES[j->ref]:"HOLD";
        const char* confidence=j->confidence&&j->health>0?TextFormat(" %d%%",j->confidence-1):"";
        const char* who = j->gen>=1&&j->gen<=3?ACES[j->gen-1].name:replay.name[i];
        DrawText(TextFormat("%s  %s%s",who,ref,confidence),W-313,panel_y+30+i*20,13,replay_colour(i));
    }
    int log_y = panel_y+34+n_jets*20;
    DrawText("AI DECISION LOG",W-313,log_y,12,ice);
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
                 W-313,log_y+18+lines*17,11,replay_colour(d->jet));
        ++lines;
    }
    replay_box(34,H-234,218,146,"PLAN VIEW");
    DrawRectangleLines(53,H-196,180,87,(Color){222,72,79,180});
    for (int k=1;k<=index;++k) for (int i=0;i<n_jets;++i) {
        if (replay.frame[k].jet[i].gen != replay.frame[k-1].jet[i].gen) continue;
        Vector3 a = ned2r(replay.frame[k-1].jet[i].pos), b = ned2r(replay.frame[k].jet[i].pos);
        DrawLine(143+(int)vclampf((a.x-center.x)*.0038f,-89,89),H-153+(int)vclampf((a.z-center.z)*.0038f,-43,43),
                 143+(int)vclampf((b.x-center.x)*.0038f,-89,89),H-153+(int)vclampf((b.z-center.z)*.0038f,-43,43),replay_colour(i));
    }
    replay_timeline();
    EndDrawing();
}

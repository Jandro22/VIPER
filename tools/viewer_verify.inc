/* viewer_verify.inc - included by viewer_main.inc before main: the headless screenshot and stress modes. */

/* a scripted stand-in for the human: nose on the bandit, missiles inside the envelope, flares when shot at */
static void auto_player(float dt) {
    static float fire_t, cm_t;
    JetState* me = &env.jets[0];
    int o = opponent_of(0);
    if (!me->alive || o < 0 || g_state != ST_PLAYING) return;
    Vec3 d = v3add(v3sub(env.jets[o].rb.pos, me->rb.pos), v3scale(env.jets[o].rb.vel, 0.6f));
    float range = v3len(d);
    d = v3scale(d, 1.0f / fmaxf(range, 1.0f));
    if (me->agl < 1200.0f) { d.z = -0.35f; d = v3scale(d, 1.0f / v3len(d)); }
    env.player_aim.aim = d; env.player_aim.throttle = 1.3f;
    me->target = (int8_t)o;
    fire_t -= dt; cm_t -= dt;
    int fire = 0, cm = 0;
    if (fire_t <= 0 && range < 5500.0f) { fire = me->n_aim9 > 0 && range > 700.0f ? VWPN_IR : range < 900.0f ? VWPN_GUN : 0; fire_t = fire == VWPN_GUN ? 0.15f : 2.0f; }
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (env.missiles[m].active && env.missiles[m].team != me->team && env.missiles[m].target == 0 && cm_t <= 0) { cm = 1; cm_t = 1.5f; }
    viper_set_player(&env, 0, NULL, fire, cm);
}

static void headless_step(float dt) {
    if (!g_spectate) auto_player(dt);
    step_state(dt);
    frame_advance(dt);
}

/* --selftest report.txt: the shipping executable checks itself with a real audio device and a hidden window - what it
 * loaded and from where, a live 2v2 with the player jet taking a hit, the kill camera, the debrief and every replay view */
static void selftest_frame(float dt) {
    headless_step(dt);
    Camera3D view = g_state == ST_REPLAY ? replay.cam : g_cam;
    g_listener = view.position;
    audio_update(dt, view, g_state == ST_REPLAY ? replay.shot_jet : 0,
                 g_state == ST_PLAYING || g_state == ST_COUNTDOWN || g_state == ST_MENU || (g_state == ST_REPLAY && replay.view != RV_HOLOGRAM && replay.playing));
    render();
}

static int run_selftest(const char* report) {
    const float dt = 1.0f / 60.0f;
    FILE* f = fopen(report, "w");
    if (!f) return 3;
    int failures = 0, frames = 0;
    #define ST(ok, ...) do { int ok_ = (ok); failures += !ok_; fprintf(f, "%s ", ok_ ? "ok  " : "FAIL"); fprintf(f, __VA_ARGS__); fputc('\n', f); fflush(f); } while (0)
    fprintf(f, "VIPER self-test\nexecutable folder: %s\n", GetApplicationDirectory());
    ST(nn != NULL && !strcmp(g_pilot_source, "embedded"), "pilot weights loaded from %s", g_pilot_source);
    ST(!strcmp(g_dlz_source, "embedded"), "launch-zone table loaded from %s", g_dlz_source);
    ST(g_island && !strcmp(g_vmap_source, "embedded"), "Isle of Man terrain loaded from %s", g_vmap_source[0] ? g_vmap_source : "nowhere");
    ST(g_fonts_embedded == 2, "fonts from memory: %d of 2", g_fonts_embedded);
    ST(fx_ready, "all shaders compiled and linked");
    ST(au_ready, "audio device open");
    ST(au_from_memory == SL_N + SO_N && !au_from_disk && !au_missing, "audio from memory: %d of %d (disk %d, missing %d)", au_from_memory, SL_N + SO_N, au_from_disk, au_missing);
    SetMasterVolume(0.0f); g_vol_master = 0.0f;                      /* silent: this is a check, not a show */
    viewer_reset_match(MODE_FURBALL, DIFF_ACE, 1, ST_MENU);
    for (int k = 0; k < 60; k++, frames++) selftest_frame(dt);
    viewer_reset_match(MODE_FURBALL, DIFF_ACE, 0, ST_COUNTDOWN);
    for (int k = 0; k < 720; k++, frames++) { env.jets[0].health = 1.0f; selftest_frame(dt); }
    ST(g_state == ST_PLAYING && g_match_t > 7.0f && env.jets[0].gun_rounds <= PLAYER_GUN_ROUNDS && env.jets[1].gun_rounds <= 510,
       "live 2v2 duel ran %.1f s, player gun %d, wingman gun %d", g_match_t, env.jets[0].gun_rounds, env.jets[1].gun_rounds);
    int playing = 0; for (int k = 0; k < SL_N; k++) playing += au_loop_ok[k] && IsMusicStreamPlaying(au_loop[k]);
    ST(playing == SL_N && GetMusicTimePlayed(au_loop[SL_HUM]) > 0.0f, "music streams playing from memory: %d of %d", playing, SL_N);
    audio_player_hit(0);
    int ringing = 0; for (int v = 0; v < SO_VOICES; v++) ringing |= IsSoundPlaying(au_voice[SO_PLAYER_HIT][v]);
    ST(ringing, "player-hit impact sound plays from memory");
    for (int i = 0; i < env.n_jets; i++) if (env.jets[i].team == 1 && env.jets[i].alive) {
        g_force_kill = i;
        for (int k = 0; k < 90; k++, frames++) { env.jets[0].health = 1.0f; selftest_frame(dt); }
    }
    for (int k = 0; k < 420 && g_state != ST_DEBRIEF; k++, frames++) selftest_frame(dt);
    ST(g_state == ST_DEBRIEF && g_result && !strcmp(g_result, "VICTORY"), "fight won, kill camera, debrief (result %s)", g_result ? g_result : "-");
    replay_open(0);
    ST(g_state == ST_REPLAY && replay.count > 50, "replay opened with %d recorded frames", replay.count);
    for (int v = 0; v < RV_COUNT; v++) {
        replay_set_view(v); replay.cursor = replay_end() * 0.5f; replay.playing = 1;
        for (int k = 0; k < 90; k++, frames++) selftest_frame(dt);
        ST(replay.view == v && replay.cursor > replay_end() * 0.5f, "replay view %s plays", REPLAY_VIEWS[v]);
    }
    replay_close();
    viewer_reset_match(MODE_WVR, DIFF_ACE, 1, ST_MENU);
    for (int k = 0; k < 30; k++, frames++) selftest_frame(dt);
    ST(g_state == ST_MENU, "back at the menu");
    fprintf(f, "frames rendered: %d\nSELF-TEST: %s (%d failures)\n", frames, failures ? "FAIL" : "PASS", failures);
    #undef ST
    fclose(f);
    return failures ? 1 : 0;
}

static int run_shot(const char* path, const char* state, int mode, int diff, float seconds, int view) {
    const float dt = 1.0f / 60.0f;
    #define IS(s) (!strcmp(state, s))
    viewer_reset_match(mode, DIFF_ACE, 1, ST_MENU);
    if (IS("briefing")) { g_menu_page = 1; g_mode = mode; }
    if (IS("settings")) g_menu_page = 2;
    if (IS("controls")) { g_menu_page = 1; g_controls = CONTROLS_PREFLIGHT; }
    Vector3 low_camera = {0};
    if (IS("cloud-low")) {
        float nearest = 1e30f;
        for (int a = -28; a <= 28; ++a) for (int b = -28; b <= 28; ++b) {
            float x = a * 500.0f, y = b * 500.0f, dist = x*x + y*y;
            if (dist < nearest && viper_ground_height(&env.world,x,y) < (world_is_island() ? 0.5f : -40.0f)) { nearest = dist; low_camera = ned2r(v3(x,y,-850.0f)); }
        }
    }
    int player_state = IS("duel") || IS("pause") || IS("debrief") || IS("mslcam") || IS("wave") || IS("livery");
    int watch_state = IS("spectate") || IS("scripted") || IS("replay") || IS("replay3d") || IS("kill") || IS("dive");
    if (player_state) viewer_reset_match(mode, IS("mslcam") ? DIFF_ROOKIE : diff, 0, ST_COUNTDOWN);
    else if (watch_state) { g_spec_red_script = IS("scripted"); viewer_reset_match(mode, diff, 1, ST_COUNTDOWN); }
    if (IS("kill") || IS("replay") || IS("replay3d")) {
        /* play the fight out (at most `seconds`), stopping just after the result or, for "kill", just after the first loss */
        float after = -1.0f;
        for (float t = 0; t < seconds && after < (IS("kill") ? (getenv("VIPER_KILL_T") ? (float)atof(getenv("VIPER_KILL_T")) : 0.3f) : 1.0f); t += dt) {
            headless_step(dt);
            int down = IS("kill") ? jets_alive(0) + jets_alive(1) < env.n_jets : g_result != NULL;
            if (IS("kill") && down && after < 0) g_spec_cam = wrecks[(wreck_next + NWRECK - 1) % NWRECK].victim;
            if (down) after = after < 0 ? 0 : after + dt;
        }
    } else if (IS("mslcam")) {
        float held = 0;
        for (float t = 0; t < seconds && held < 1.1f; t += dt) {
            env.jets[0].health = 1.0f;
            headless_step(dt);
            if (mc_newest() >= 0) g_test_space = 1;
            held = mc.engaged && mc.after < 0 ? held + dt : 0;
        }
        printf("missile cam engaged %d, blend %.2f, range %.0f m\n", mc.engaged, mc.blend, mc.range);
    } else if (IS("wave")) {
        for (float t = 0; t < seconds; t += dt) { env.jets[0].health = 1.0f; headless_step(dt); }
        for (int wave = 2; wave <= 3; wave++) {
            g_force_kill = opponent_of(0);
            for (float t = 0; t < WAVE_CLEAR_S + (wave == 3 ? 2.0f : 1.0f); t += dt) { env.jets[0].health = 1.0f; headless_step(dt); }
        }
    } else for (float t = 0; t < seconds; t += dt) headless_step(dt);
    if (IS("replay") || IS("replay3d")) {
        if (!replay.count) { fprintf(stderr, "Replay capture requires recorded live frames\n"); return 2; }
        replay_open(IS("replay"));
        if (IS("replay3d")) {
            int victim = 0, kill = replay_recent_kill((float)replay.count, (float)replay.count, &victim);
            float at = getenv("VIPER_REPLAY_T") ? (float)atof(getenv("VIPER_REPLAY_T")) * 10.0f : kill >= 0 ? kill + 7.0f : replay.count * 0.6f;
            replay_set_view(view);
            replay.cursor = vclampf(at, 0, replay_end()); replay.playing = 1;
        }
    }
    if (IS("pause")) g_state = ST_PAUSED;
    if (IS("debrief")) { if (!g_result) { g_result = "VICTORY"; snprintf(g_cause, sizeof g_cause, "AIM-9X SPLASH"); g_end_t = g_match_t; g_rank = match_rank(); } g_state = ST_DEBRIEF; }
    Vector3 dive = { 0 };
    if (IS("dive")) {
        Vector3 o = ned2r(env.jets[0].rb.pos); float best = 0;
        for (int a = -40; a <= 40; a++) for (int b = -40; b <= 40; b++)
        for (float y = g_cloud_base + .17f * g_cloud_thick; y <= g_cloud_base + .61f * g_cloud_thick; y += .11f * g_cloud_thick) {
            Vector3 c = { o.x + a * 300.0f, y, o.z + b * 300.0f };
            float d = cloud_density_at(c, fx_time) + cloud_density_at((Vector3){ c.x, c.y, c.z - 250 }, fx_time);
            if (d > best) { best = d; dive = (Vector3){ c.x, c.y, c.z + 40 }; }
        }
        printf("dive point density %.2f at %.0f m\n", best * 0.5f, dive.y);
    }
    if (IS("livery")) {                                     /* close pass on the gauntlet ace of wave --view */
        for (int wave = 2; wave <= view && wave <= 3; wave++) {
            g_force_kill = opponent_of(0);
            for (float t = 0; t < WAVE_CLEAR_S + 1.0f; t += dt) { env.jets[0].health = 1.0f; headless_step(dt); }
        }
        Pose p = { env.jets[1].rb.pos, env.jets[1].rb.q };
        g_cam.position = body2r(&p, 7.0f, 13.0f, -9.0f, 1); g_cam.target = body2r(&p, -0.5f, 0, 0, 1);
        g_cam.up = (Vector3){ 0, 1, 0 }; g_cam.fovy = 48;
    }
    Vec3 steep = env.jets[0].rb.pos;
    if (IS("terrain")) {
        /* close pass along the steepest slope below the cloud deck */
        float best = 0; Vec3 fall = v3(1, 0, 0);
        for (int a = -60; a <= 60; a++) for (int b = -60; b <= 60; b++) {
            float x = env.jets[0].rb.pos.x + a * 200.0f, y = env.jets[0].rb.pos.y + b * 200.0f, h = viper_ground_height(&env.world, x, y);
            if (h < 700.0f || h > 1500.0f) continue;
            float gx = (viper_ground_height(&env.world, x + 200, y) - viper_ground_height(&env.world, x - 200, y)) / 400.0f;
            float gy = (viper_ground_height(&env.world, x, y + 200) - viper_ground_height(&env.world, x, y - 200)) / 400.0f;
            float g = sqrtf(gx * gx + gy * gy);
            if (g > best) { best = g; steep = v3(x, y, -h); fall = v3(-gx / g, -gy / g, 0); }
        }
        Vec3 eye = v3(steep.x + fall.x * 2600.0f - fall.y * 1300.0f, steep.y + fall.y * 2600.0f + fall.x * 1300.0f, 0);
        eye.z = -fmaxf(-steep.z + 480.0f, fmaxf(viper_ground_height(&env.world, eye.x, eye.y), g_water_level) + 120.0f);
        g_cam.position = ned2r(eye); g_cam.target = ned2r(steep); g_cam.up = (Vector3){ 0, 1, 0 }; g_cam.fovy = 55;
        printf("terrain slope %.2f at %.0f m\n", best, -steep.z);
    }
    printf("state %d  t %.1f s  result %s  alive blue %d red %d  frames recorded %d\n", g_state, g_match_t, g_result ? g_result : "-", jets_alive(0), jets_alive(1), replay.count);
    int frames = getenv("VIPER_FRAMES") ? atoi(getenv("VIPER_FRAMES")) : 4;
    double t0 = 0;
    for (int k = 0; k < frames; k++) {
        if (k == 3) t0 = GetTime();                     /* skip shader and mesh warm-up in the timing */
        if (g_state == ST_REPLAY) {
            if (IS("replay3d") && (k > 3 || k == 0)) replay_update(k == 0 ? 0.0f : dt);
            if (IS("replay3d")) cloud_update(dt, replay.cam);
        } else if (k > 3 && frames > 8 && g_state != ST_PAUSED && !IS("dive")) headless_step(dt);
        if (IS("cloud-low")) { g_cam.position = low_camera; g_cam.target = Vector3Add(low_camera, (Vector3){1200, 1650, -2000}); g_cam.up = (Vector3){0,1,0}; }
        if (IS("dive")) {                                   /* a camera flown through the thickest nearby cloud */
            Vector3 fly = Vector3Add(dive, (Vector3){ 0, 0, -3.7f * k });
            g_cam.position = fly; g_cam.target = Vector3Add(fly, (Vector3){ 0, -2, -120 }); g_cam.up = (Vector3){ 0, 1, 0 };
            cloud_update(dt, g_cam); camera_shake(dt);
        }
        if (IS("terrain") || IS("livery")) {
            render_world(g_cam, IS("livery") ? env.jets[1].rb.pos : steep, -1);
            if (IS("livery")) DrawText(g_callsign[1], 40, 40, 24, RAYWHITE);
            EndDrawing();
        } else render();
    }
    if (frames > 3) printf("rendered %d frames, %.2f ms per frame (simulation included, vsync off)\n", frames - 3, (GetTime() - t0) * 1000.0 / (frames - 3));
    if (fx_ready && IS("cloud-low") && getenv("VIPER_CLOUD_COVERAGE")) {
        Image cloud = LoadImageFromTexture(cloud_rt.texture);
        if (cloud.data && cloud.format == PIXELFORMAT_UNCOMPRESSED_R16G16B16A16) {
            const unsigned short* pixels = cloud.data;
            int covered = 0, count = cloud.width * cloud.height;
            for (int i = 0; i < count; ++i) covered += pixels[4*i+3] >= 0x3400;       /* binary16 0.25 */
            printf("below-deck viewport cloud coverage (opacity >= 25%%): %.1f%%\n", 100.0 * covered / count);
        }
        if (cloud.data) UnloadImage(cloud);
    }
    TakeScreenshot(path);
    return 0;
    #undef IS
}

/* --stress: AI-only and stand-in runs of both multi-jet modes; blue is made unkillable by weapons in the gauntlet */
static int run_stress_test(float seconds) {
    const float dt = 1.0f / 60.0f;
    int failures = 0;
    printf("[viewer stress] %.0f s of match time per configuration\n", seconds);
    for (int config = 0; config < 4; config++) {
        int mode = config < 2 ? MODE_FURBALL : MODE_GAUNTLET, spectate = !(config & 1);
        int matches = 0, bad_numbers = 0, max_wave = 1, advances = 0, forced = 0, splashes = 0, wing_lost = 0, results[3] = { 0 }, replays = 0;
        g_friendly_collisions = 0; g_min_friendly_sep = 1e30f;
        g_launches = g_envelope_faults = 0; g_longest_ir = 0;
        float total = 0, wave_age = 0, after = 0; int wave = 1; long step = 0;
        viewer_reset_match(mode, DIFF_ACE, spectate, ST_COUNTDOWN);
        while (total < seconds) {
            if (mode == MODE_GAUNTLET) env.jets[0].health = 100.0f;     /* blue cannot be shot down, so the ladder is exercised */
            headless_step(dt); total += dt; step++;
            if (g_wave != wave) { wave = g_wave; wave_age = 0; advances++; if (wave > max_wave) max_wave = wave; }
            wave_age += dt;
            if (mode == MODE_GAUNTLET && g_state == ST_PLAYING && wave_age > 40.0f && jets_alive(1) > 0 && !g_result) {
                g_force_kill = opponent_of(0); forced++; wave_age = 0;
            }
            for (int i = 0; i < env.n_jets; i++) {
                const JetState* j = &env.jets[i];
                if (j->alive && !(isfinite(j->rb.pos.x) && isfinite(j->rb.pos.y) && isfinite(j->rb.pos.z) && isfinite(j->rb.vel.x))) bad_numbers++;
            }
            if (!isfinite(g_cam.position.x) || !isfinite(g_cam.position.y)) bad_numbers++;
            if (step % 6 == 0) render();
            if (spectate && step % 900 == 0) spectate_cycle();
            int over = g_result != NULL && (g_state == ST_DEBRIEF || (after += dt) > 4.0f);
            if (over) {
                if (getenv("VIPER_STRESS_LOG")) printf("      match %d: %.0f s %s / %s (wave %d)\n", matches + 1, g_end_t, g_result, g_cause[0] ? g_cause : "-", g_wave);
                matches++; splashes += g_splashes; wing_lost += mode == MODE_FURBALL && !env.jets[1].alive;
                results[!strcmp(g_result, "DRAW") ? 2 : (!strcmp(g_result, "VICTORY") || !strcmp(g_result, "BLUE WINS")) ? 0 : 1]++;
                if (replay.count > 20) {                  /* play the recording back through every view */
                    replay_open(0); replays++;
                    for (int v = 0; v < RV_COUNT; v++) {
                        replay_set_view(v);
                        replay.cursor = replay_end() * (0.18f * (v + 1)); replay.playing = 1; replay.speed = 4;
                        for (int k = 0; k < 90; k++) { replay_update(dt); if (k % 3 == 0) render(); }
                    }
                    replay_close();
                }
                viewer_reset_match(mode, DIFF_ACE, spectate, ST_COUNTDOWN); wave = 1; wave_age = 0; after = 0;
            }
        }
        splashes += g_splashes;
        int ok = !g_friendly_collisions && !bad_numbers && !g_envelope_faults && (mode != MODE_GAUNTLET || (max_wave == 3 && advances >= 2));
        failures += !ok;
        printf("  %s %-12s %-9s: %.0f s, %d finished (win %d / loss %d / draw %d), splashes %d, friendly collisions %d, closest friendly pass %.0f m, "
               "wingman lost %d, highest wave %d, wave advances %d (forced kills %d), bad numbers %d, replays played %d\n",
               ok ? "ok  " : "FAIL", MODE_NAMES[mode], spectate ? "all-AI" : "stand-in", total, matches, results[0], results[1], results[2], splashes,
               g_friendly_collisions, g_min_friendly_sep < 1e29f ? g_min_friendly_sep : -1.0f, wing_lost, max_wave, advances, forced, bad_numbers, replays);
        printf("      missile launches %d, longest AIM-9X shot %.2f km, outside the shared envelope %d\n", g_launches, g_longest_ir * 0.001f, g_envelope_faults);
    }
    printf("VIEWER STRESS: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

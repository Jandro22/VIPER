/* viewer_main.inc - the showcase's main loop (state machine in viewer_game.inc, visuals in viewer_fx.inc).
 *   viper_viewer.exe [--weights brain.bin] [--smoke TICKS]
 *                    [--shot out.png --state menu|duel|spectate|pause|debrief --mode wvr|bvr|gauntlet --diff 0-2 --seconds S --preset 0-2]
 * --shot runs the simulation S seconds headless-fast, renders a few frames and saves a screenshot (verification). */

static Camera3D g_cam;
static int g_duels, g_timeouts; static float g_duel_time;
static float menu_cine_t;
static int g_inside_jet;
static int follow_jet(void);
static float camera_shake_level, camera_shake_phase, previous_ab;
static int previous_gun_rounds, shock_was[VIPER_MAX_MISSILES];

static void camera_shake(float dt) {
    int followed=g_spectate?follow_jet():0;
    if(followed>=0 && followed<env.n_jets) {
        const JetState* jet=&env.jets[followed];
        if(jet->alive) {
            if(jet->ab>.5f && previous_ab<=.5f) camera_shake_level=fmaxf(camera_shake_level,.28f);
            if(followed==0 && jet->gun_rounds<previous_gun_rounds) camera_shake_level=fmaxf(camera_shake_level,.19f);
            if(followed==0) {
                float buffet=vclampf((jet->nz-6.5f)/3.0f,0,1);
                camera_shake_level=fmaxf(camera_shake_level,.08f+.34f*buffet);
            }
            previous_ab=jet->ab;
            previous_gun_rounds=jet->gun_rounds;
            for(int m=0;m<VIPER_MAX_MISSILES;m++) {
                const MissileState* missile=&env.missiles[m];
                if(!missile->active) { shock_was[m]=0; continue; }
                float distance=v3len(v3sub(missile->pos,jet->rb.pos));
                if(distance<350 && !shock_was[m]) camera_shake_level=fmaxf(camera_shake_level,.72f);
                shock_was[m]=distance<500;
            }
        }
    }
    camera_shake_level*=expf(-dt*3.7f);
    camera_shake_phase+=dt*75.0f;
    Vector3 offset={camera_shake_level*(.11f*sinf(camera_shake_phase)+.045f*sinf(camera_shake_phase*2.31f)),
                    camera_shake_level*(.08f*sinf(camera_shake_phase*1.37f)),
                    camera_shake_level*(.10f*cosf(camera_shake_phase*.91f))};
    g_cam.position=Vector3Add(g_cam.position,offset);
    g_cam.target=Vector3Add(g_cam.target,Vector3Scale(offset,.45f));
}

static Vector3 wreck_position(void) {
    float flight = 6.0f * (1.0f - expf(-aftermath_t / 6.0f));
    Vector3 wreck = Vector3Add(aftermath_origin, Vector3Scale(aftermath_velocity, flight));
    wreck.y -= 4.9f * aftermath_t * aftermath_t;
    wreck.y = fmaxf(wreck.y, viper_ground_height(&env.world, -wreck.z, wreck.x) + 2.0f);
    return wreck;
}

static void update_aftermath(float dt, float time_scale) {
    if (!aftermath_valid || (g_state != ST_KILLCAM && g_state != ST_DEBRIEF)) return;
    aftermath_t += dt * time_scale;
    aftermath_smoke -= dt * time_scale;
    if (aftermath_smoke <= 0) {
        Vector3 p = wreck_position();
        aftermath_smoke = .045f;
        fx_emit(BK_SMOKE, p, (Vector3){ 2, 6, 2 }, 10, 4.5f, 40, (Color){ 48, 46, 48, 255 }, .7f);
        if (aftermath_t < 10.0f) fx_emit(BK_FIRE, p, (Vector3){ 0, 3, 0 }, 5, .44f, 9, ORANGE, 1);
    }
}
static int follow_jet(void) {
    int red = opponent_of(0);
    if (g_spec_cam == 1 && red >= 0) return red;
    return env.jets[0].alive || red < 0 ? 0 : red;
}

static void update_camera(float dt) {
    g_inside_jet = 0;
    if (aftermath_valid && (g_state == ST_KILLCAM || g_state == ST_DEBRIEF)) {
        Vector3 at = wreck_position();
        float angle = .8f + aftermath_t * .30f;
        Vector3 eye = Vector3Add(at, (Vector3){ 85.0f * cosf(angle), 24, 85.0f * sinf(angle) });
        float settle = 1.0f - expf(-7.0f * dt);
        g_cam.position = Vector3Lerp(g_cam.position, eye, settle);
        g_cam.target = Vector3Lerp(g_cam.target, at, settle);
        g_cam.up = (Vector3){ 0, 1, 0 };
        g_cam.fovy += (54.0f - g_cam.fovy) * settle;
        camera_shake_level=fmaxf(camera_shake_level,.5f*(1.0f-aftermath_t/.275f));
        camera_shake(dt);
        return;
    }
    int player = !g_spectate && g_state != ST_MENU;
    if (player) {
        const JetState* j = &env.jets[0];
        if (IsKeyDown(KEY_C) && g_state != ST_PAUSED) { rig_orbit(&g_cam, 0, dt); camera_shake(dt); return; }
        if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT) && g_state != ST_PAUSED) {          /* padlock */
            int o = j->target >= 0 && j->target < VIPER_MAX_JETS && env.jets[j->target].alive ? j->target : opponent_of(0);
            if (o >= 0) { rig_chase(&g_cam, 0, norm3(Vector3Subtract(ned2r(env.jets[o].rb.pos), ned2r(j->rb.pos))), dt, 0); camera_shake(dt); return; }
        }
        rig_chase(&g_cam, 0, ned2r(env.player_aim.aim), dt, 1);
        if (g_player_cam && j->alive) {
            Pose pose = { j->rb.pos, j->rb.q };
            g_cam.position = body2r(&pose, g_player_cam == 1 ? 6.0f : 2.1f, 0, -1.1f, 1);
            g_cam.target = body2r(&pose, 1000.0f, 0, -1.1f, 1);
            g_cam.up = ned2r(qrot(j->rb.q, v3(0, 0, -1)));
            g_inside_jet = g_player_cam;
        }
        camera_shake(dt);
        return;
    }
    if (g_state == ST_MENU) {                                                          /* cinematic: cut every 8 s */
        menu_cine_t += dt;
        int shot = ((int)(menu_cine_t / 8.0f)) % 3;
        g_spec_cam = shot;
    }
    int jet = follow_jet();
    if (g_spec_cam == 2) rig_orbit(&g_cam, jet, dt);
    else rig_chase(&g_cam, jet, norm3(ned2r(env.jets[jet].rb.vel)), dt, 1);
    camera_shake(dt);
}

static void step_state(float dt) {
    if (g_state == ST_REPLAY) { replay_update(dt); return; }
    if (g_state == ST_PAUSED || g_state == ST_DEBRIEF) return;
    if (g_state == ST_KILLCAM) {
        if (aftermath_t >= .275f) { g_state = ST_DEBRIEF; viewer_cursor(1); }
        else {
            viper_step_live(&env, dt * .25f);
            missile_interp_after_step();
            snapshot_prev();
        }
        return;
    }
    if (g_state == ST_COUNTDOWN || (g_state == ST_MENU && g_count > 0)) {
        g_count -= dt;
        gp.hold = 1;
        for (int i = 0; i < env.n_jets; i++) { env.agent[i].intent.roe = 0; env.jets[i].target = ENT_NONE; }   /* weapons hold, seekers cold */
        if (g_count <= 0) {
            gp.hold = 0;
            for (int i = 0; i < env.n_jets; i++) env.agent[i].intent.roe = 1;
            if (g_state == ST_COUNTDOWN) g_state = ST_PLAYING;
        }
    } else gp.hold = 0;
    game_sim(dt);
    if (getenv("VIPER_TRACE") && g_match_t > 60.0f && fmodf(g_match_t, 10.0f) < dt) {
        int r = opponent_of(0);
        if (r >= 0) { const JetState *B = &env.jets[0], *R = &env.jets[r];
            printf("TRACE seed %u t %.0f range %.0f alt %.0f/%.0f V %.0f/%.0f nz %.1f/%.1f quiet %.0f turn %.0f/%.0f brk %.1f/%.1f aim9 %d/%d gun %d/%d ref %d/%d\n", seed, g_match_t,
                   v3len(v3sub(B->rb.pos, R->rb.pos)), -B->rb.pos.z, -R->rb.pos.z, B->V, R->V, B->nz, R->nz, gp.quiet_s, gp.turn_s[0], gp.turn_s[r], gp.brk[0], gp.brk[r],
                   B->n_aim9, R->n_aim9, B->gun_rounds, R->gun_rounds, gp.last[0][A_REF], gp.last[r][A_REF]); } }
    if (g_state == ST_PLAYING || g_state == ST_MENU) {
        g_match_t += dt;
        int recording = g_state == ST_PLAYING && !g_result;
        game_check_end();
        if (recording) replay_capture(g_result != NULL);
        if (g_state == ST_PLAYING) tactical_radio_update();
        if (g_result && !g_spectate && g_state == ST_PLAYING) {
            viper_set_player(&env, 0, NULL, 0, 0);
            g_state = aftermath_valid ? ST_KILLCAM : ST_DEBRIEF;
            if (g_state == ST_DEBRIEF) viewer_cursor(1);
            return;
        }
        if (g_result && g_match_t - g_end_t > (g_spectate || g_state == ST_MENU ? 4.0f : 2.5f)) {
            if (g_state == ST_MENU) viewer_reset_match(g_mode, DIFF_ACE, 1, ST_MENU);
            else if (g_spectate) { g_duels++; g_timeouts += !strcmp(g_cause, "TIME LIMIT"); g_duel_time += g_end_t; g_state = ST_DEBRIEF; viewer_cursor(1); }
            else { g_state = ST_DEBRIEF; viewer_cursor(1); }
        }
    }
}

static void update_viewer_effects(float dt) {
    if (g_state == ST_REPLAY) return;
    float time_scale = g_state == ST_KILLCAM ? .25f : 1.0f;
    update_aftermath(dt, time_scale);
    missile_interp_frame(dt * time_scale);
    fx_update(dt * time_scale);
}

static void render(void) {
    if (g_state == ST_REPLAY) { replay_render(); return; }
    const Preset* P = &PRESETS[preset_i];
    g_sun = P->sun; g_fog[0] = P->fog.x; g_fog[1] = P->fog.y; g_fog[2] = P->fog.z;
    g_terrain_sun_color = P->sun_col; g_terrain_sky = P->zenith;
    fx_active = fx_ready;
    if (fx_ready) { fx_targets(); BeginTextureMode(scene_rt); } else BeginDrawing();
    ClearBackground((Color){ (unsigned char)(255 * P->horizon.x), (unsigned char)(255 * P->horizon.y), (unsigned char)(255 * P->horizon.z), 255 });
    if (fx_ready) fx_sky(g_cam);
    rlSetClipPlanes(2.0, 120000.0);
    BeginMode3D(g_cam);
    rlDisableBackfaceCulling();
    int aftermath = aftermath_valid && (g_state == ST_KILLCAM || g_state == ST_DEBRIEF);
    Vector3 wreck = aftermath ? wreck_position() : (Vector3){0};
    Vec3 focus = aftermath ? v3(-wreck.z, wreck.x, -wreck.y) : env.jets[follow_jet()].rb.pos;
    draw_terrain(focus, g_cam.position);
    Vector3 sun = viewer_sun_dir(); float cpos[3] = { g_cam.position.x, g_cam.position.y, g_cam.position.z }, sdir[3] = { sun.x, sun.y, sun.z };
    SetShaderValue(unit_shader, unit_camera_loc, cpos, SHADER_UNIFORM_VEC3);
    SetShaderValue(unit_shader, unit_sun_loc, sdir, SHADER_UNIFORM_VEC3);
    rlDrawRenderBatchActive();
    if (IsShaderValid(unit_shader)) BeginShaderMode(unit_shader);
    rlDrawRenderBatchActive();
    draw_world(1.0f, g_debug, 1.0f, g_cam.position, g_inside_jet ? 0 : -1);
    if (aftermath) {
        Pose pose = { focus, aftermath_attitude };
        draw_jet(&pose, 1.0f, NULL);
    }
    rlDrawRenderBatchActive();
    if (IsShaderValid(unit_shader)) EndShaderMode();
    rlDrawRenderBatchActive();
    if (fx_ready) {
        EndMode3D();
        EndTextureMode();
        fx_cloud_render(g_cam);
        BeginTextureMode(scene_rt);
        BeginBlendMode(BLEND_ALPHA_PREMULTIPLY);
        DrawTexturePro(cloud_rt.texture,
            (Rectangle){0,0,(float)cloud_rt.texture.width,-(float)cloud_rt.texture.height},
            (Rectangle){0,0,(float)fx_w,(float)fx_h}, (Vector2){0}, 0, WHITE);
        EndBlendMode();
        BeginMode3D(g_cam);
        fx_draw(g_cam);
    } else {
        rlDisableDepthMask();
        draw_blasts(g_cam, GetFrameTime());
        rlDrawRenderBatchActive();
        rlEnableDepthMask();
    }
    rlEnableBackfaceCulling();
    EndMode3D();
    if (fx_ready) { EndTextureMode(); BeginDrawing(); ClearBackground(BLACK); fx_bloom_composite(); }

    int W = GetScreenWidth(), H = GetScreenHeight();
    int red = opponent_of(0);
    if (g_state == ST_MENU) {
        g_display_face = 1;
        menu_screen();
        g_display_face = 0;
    } else if (g_state == ST_DEBRIEF) {
        debrief_screen();
    } else if (g_state == ST_KILLCAM) {
        DrawText("REPLAY  /  0.25x", 32, 32, 16, HY);
    } else {
        int jet = g_spectate ? follow_jet() : 0;
        if (g_inside_jet == 2) {
            Color frame = { 23, 31, 37, 255 };
            float w = (float)W, h = (float)H;
            DrawLineEx((Vector2){ w * .22f, h }, (Vector2){ w * .31f, h * .12f }, 13, frame);
            DrawLineEx((Vector2){ w * .78f, h }, (Vector2){ w * .69f, h * .12f }, 13, frame);
            DrawLineEx((Vector2){ w * .31f, h * .12f }, (Vector2){ w * .69f, h * .12f }, 10, frame);
        }
        if (env.jets[jet].alive) { hud_world(g_cam, jet, !g_spectate); hud_panel(jet, !g_spectate); }
        if (g_radio_enabled && radio_line && g_match_t < radio_until && g_state == ST_PLAYING) {
            const char* call = TextFormat("AWACS  /  %s", radio_line);
            DrawText(call, (W - MeasureText(call, 16)) / 2, H - 38, 16, (Color){ 159, 223, 241, 255 });
        }
        if (g_spectate) {
            if (g_tele) graph_panel(0, W - 348, 47);
            if (g_tele && red >= 0) graph_panel(red, W - 348, 295);
            DrawText(TextFormat("SPECTATE  %s  |  camera: %s", MODE_NAMES[g_mode], g_spec_cam == 0 ? "BLUE" : g_spec_cam == 1 ? "RED" : "ORBIT"), 20, 16, 18, RAYWHITE);
        } else if (g_tele && red >= 0) graph_panel(red, W - 348, 47);
        else if (!g_spectate) DrawText("[G] NEURAL GRAPH", W - MeasureText("[G] NEURAL GRAPH", 11) - 18, 14, 11, (Color){ 150, 205, 215, 120 });
        if (g_state == ST_COUNTDOWN) {
            const char* t = g_count > 2 ? "3" : g_count > 1 ? "2" : "1";
            DrawText(t, W / 2 - MeasureText(t, 110) / 2, H / 2 - 160, 110, HY);
            DrawText("WEAPONS HOLD", W / 2 - MeasureText("WEAPONS HOLD", 24) / 2, H / 2 - 40, 24, HY);
        } else if (g_state == ST_PLAYING && g_match_t < 1.2f) {
            float life=vclampf(g_match_t/1.2f,0,1),wipe=vclampf(life/.28f,0,1),fade=vclampf((1.f-life)/.28f,0,1);
            wipe=wipe*wipe*(3.f-2.f*wipe); fade=fade*fade*(3.f-2.f*fade);
            int ey=72, half=(int)(150*wipe); Color ac=(Color){125,226,242,(unsigned char)(220*fade)};
            DrawLine(W/2-half-92,ey+10,W/2-92,ey+10,ac); DrawLine(W/2+92,ey+10,W/2+half+92,ey+10,ac);
            DrawText("// WEAPONS FREE //",W/2-MeasureText("// WEAPONS FREE //",15)/2,ey,15,ac);
        }
        if (g_state == ST_PLAYING || g_state == ST_COUNTDOWN) {
            heading_tape(jet);
            const char* clock = TextFormat("%d:%02d", (int)g_match_t / 60, (int)g_match_t % 60);
            DrawText(clock, (W-MeasureText(clock,22))/2, 40, 22, RAYWHITE);
        }
        if (g_result && g_state == ST_PLAYING) DrawText(g_result, W / 2 - MeasureText(g_result, 64) / 2, H / 3, 64, !strcmp(g_result, "VICTORY") ? HY : HR);
        if (g_state == ST_PAUSED) pause_screen();
    }
    EndDrawing();
}

#include "viewer_test.inc"

int main(int argc, char** argv) {
    const char* weights = "train/checkpoints/c99/brain.bin"; int smoke = 0;
    const char* shot = NULL; const char* shot_state = "menu"; float shot_s = 8.0f;
    int mode = MODE_WVR, diff = DIFF_ACE, test_tr = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights = argv[++i];
        else if (!strcmp(argv[i], "--smoke") && i + 1 < argc) smoke = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shot") && i + 1 < argc) shot = argv[++i];
        else if (!strcmp(argv[i], "--test-transitions")) test_tr = 1;
        else if (!strcmp(argv[i], "--state") && i + 1 < argc) shot_state = argv[++i];
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) shot_s = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) preset_i = atoi(argv[++i]) % 3;
        else if (!strcmp(argv[i], "--diff") && i + 1 < argc) diff = atoi(argv[++i]) % 3;
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) { const char* m = argv[++i]; mode = !strcmp(m, "bvr") ? MODE_BVR : !strcmp(m, "gauntlet") ? MODE_GAUNTLET : MODE_WVR; }
    }
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { fprintf(stderr, "core/data/dlz_lut.bin not found: run from the repository root\n"); return 2; }
    nn = viper_nn_load(weights);
    if (nn && !smoke) viper_nn_trace_weights(nn, &graph_weights);
    if (!nn) fprintf(stderr, "no brain weights at '%s': every pilot is the scripted tactician\n", weights);
    if (smoke) { sim_reset(); int bad = smoke_test(smoke); viper_nn_free(nn); return bad ? 1 : 0; }

    unsigned int window_flags = FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE;
    if (shot || test_tr) window_flags |= FLAG_WINDOW_HIDDEN | FLAG_WINDOW_UNFOCUSED;
    if (!getenv("VIPER_NOVSYNC") && !shot && !test_tr) window_flags |= FLAG_VSYNC_HINT;
    SetConfigFlags(window_flags);
    InitWindow(1440, 810, "VIPER - Neural Dogfight");
    SetExitKey(KEY_NULL);
    renderer_init();
    fx_init();
    ui_init();
    if (!shot && !test_tr) audio_init();
    SetTargetFPS(shot ? 0 : 144);
    g_cam.up = (Vector3){ 0, 1, 0 }; g_cam.fovy = g_fov; g_cam.projection = CAMERA_PERSPECTIVE;

    /* the menu's background: a live neural vs neural duel */
    g_mode = mode;
    viper_showcase_flares = 1;                                       /* showcase-only flare model (core default off) */
    if (test_tr) return run_transition_test();
    viewer_reset_match(mode, DIFF_ACE, 1, ST_MENU);
    if (shot) {
        if (!strcmp(shot_state, "briefing")) g_menu_page = 1;
        Vector3 low_camera = {0};
        if (!strcmp(shot_state, "cloud-low")) {
            float nearest = 1e30f;
            for (int a = -28; a <= 28; ++a) for (int b = -28; b <= 28; ++b) {
                float x = a * 500.0f, y = b * 500.0f;
                float dist = x*x + y*y;
                if (dist < nearest && viper_ground_height(&env.world,x,y) < -40.0f) {
                    nearest = dist;
                    low_camera = ned2r(v3(x,y,-850.0f));
                }
            }
        }
        if (!strcmp(shot_state, "duel") || !strcmp(shot_state, "pause") || !strcmp(shot_state, "debrief")) viewer_reset_match(mode, diff, 0, ST_COUNTDOWN);
        else if (!strcmp(shot_state, "spectate") || !strcmp(shot_state, "scripted") || !strcmp(shot_state, "replay")) {
            g_spec_red_script = !strcmp(shot_state, "scripted");
            viewer_reset_match(mode, diff, 1, ST_COUNTDOWN);
        }
        for (float t = 0; t < shot_s; t += 1.0f / 60.0f) { step_state(1.0f / 60.0f); update_viewer_effects(1.0f / 60.0f); update_camera(1.0f / 60.0f); }
        if (!strcmp(shot_state, "replay")) {
            if (!replay.count) { fprintf(stderr,"Replay capture requires recorded live frames\n"); return 2; }
            replay_open(1);
        }
        if (!strcmp(shot_state, "pause")) g_state = ST_PAUSED;
        if (!strcmp(shot_state, "debrief")) { if (!g_result) { g_result = "VICTORY"; snprintf(g_cause, sizeof g_cause, "AIM-9X SPLASH"); g_end_t = g_match_t; } g_state = ST_DEBRIEF; }
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (env.missiles[m].active) printf("missile %d type %d team %d target %d owner %d\n", m, env.missiles[m].type, env.missiles[m].team, env.missiles[m].target, env.missiles[m].owner);
        printf("spectate duels finished %d, time limits %d, mean length %.0f s, breaks used %s\n", g_duels, g_timeouts, g_duels ? g_duel_time / g_duels : 0.0f, getenv("VIPER_NO_BREAK") ? "OFF" : "ON");
        printf("state %d  t %.1f s  result %s  jets alive %d/%d  dist %.0f m\n", g_state, g_match_t, g_result ? g_result : "-", env.jets[0].alive,
               opponent_of(0) >= 0, opponent_of(0) >= 0 ? v3len(v3sub(env.jets[0].rb.pos, env.jets[opponent_of(0)].rb.pos)) : -1.0f);
        double t0 = GetTime(); int frames = getenv("VIPER_FRAMES") ? atoi(getenv("VIPER_FRAMES")) : 4;
        for (int k = 0; k < frames; k++) {
            if (k > 3 && g_state != ST_PAUSED && g_state != ST_REPLAY) {
                step_state(1.0f / 60.0f);
                update_viewer_effects(1.0f / 60.0f);
            }
            if (g_state != ST_REPLAY) update_camera(1.0f / 60.0f);
            if (!strcmp(shot_state, "cloud-low")) {
                g_cam.position = low_camera;
                g_cam.target = Vector3Add(low_camera, (Vector3){1200, 1650, -2000});
                g_cam.up = (Vector3){0,1,0};
            }
            render();
        }
        printf("rendered %d frames, %.2f ms per frame (simulation included)\n", frames, (GetTime() - t0) * 1000.0 / frames);
        if (fx_ready && !strcmp(shot_state, "cloud-low") && getenv("VIPER_CLOUD_COVERAGE")) {
            Image cloud = LoadImageFromTexture(cloud_rt.texture);
            if (cloud.data && cloud.format == PIXELFORMAT_UNCOMPRESSED_R16G16B16A16) {
                const unsigned short* pixels = cloud.data;
                int covered = 0, count = cloud.width * cloud.height;
                /* Cloud alpha is nonnegative. Binary16 values in this range sort
                 * by their bit patterns, and 0x3400 represents 0.25. */
                for (int i = 0; i < count; ++i) covered += pixels[4*i+3] >= 0x3400;
                printf("below-deck viewport cloud coverage (opacity >= 25%%): %.1f%%\n",
                       100.0 * covered / count);
            }
            if (cloud.data) UnloadImage(cloud);
        }
        TakeScreenshot(shot);
        ui_unload(); fx_unload(); renderer_unload(); CloseWindow(); viper_nn_free(nn);
        return 0;
    }
    while (!WindowShouldClose() && !g_quit) {
        float dt = fminf(GetFrameTime(), 0.05f);
        if (IsKeyPressed(KEY_F9)) g_debug ^= 1;
        if (IsKeyPressed(KEY_ESCAPE)) {
            if (g_state == ST_PLAYING || g_state == ST_COUNTDOWN) { g_state = ST_PAUSED; viewer_cursor(1); }
            else if (g_state == ST_PAUSED) { g_state = g_count > 0 ? ST_COUNTDOWN : ST_PLAYING; if (!g_spectate) viewer_cursor(0); }
            else if (g_state == ST_MENU && g_menu_page) g_menu_page = 0;
        }
        if (g_state != ST_MENU && (IsKeyPressed(KEY_G) || IsKeyPressed(KEY_T))) { g_tele ^= 1; g_tele_user_override = 1; }
        if (g_spectate && g_state != ST_MENU && IsKeyPressed(KEY_TAB)) g_spec_cam = (g_spec_cam + 1) % 3;
        if (!g_spectate && (g_state == ST_PLAYING || g_state == ST_COUNTDOWN)) player_input(&g_cam, dt);
        step_state(dt);
        if (g_state != ST_PAUSED) update_viewer_effects(dt);
        if (g_state != ST_REPLAY) update_camera(dt);
        g_listener = g_cam.position;
        audio_update(dt, g_cam, (g_spectate || g_state == ST_MENU) ? follow_jet() : 0, g_state == ST_PLAYING || g_state == ST_COUNTDOWN || g_state == ST_MENU);
        render();
    }
    audio_unload(); ui_unload(); fx_unload(); renderer_unload(); CloseWindow();
    viper_nn_free(nn);
    return 0;
}

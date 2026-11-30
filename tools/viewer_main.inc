/* viewer_main.inc - the showcase's main loop (state machine in viewer_game.inc, visuals in viewer_fx.inc).
 *   viper_viewer.exe [--weights brain.bin] [--smoke TICKS] [--test-transitions] [--stress SECONDS] [--selftest report.txt]
 *                    [--shot out.png --state menu|briefing|settings|duel|spectate|pause|debrief|replay|replay3d|kill|mslcam|wave
 *                     --mode wvr|bvr|gauntlet|2v2 --diff 0-2 --seconds S --preset 0-2 --view 1-4 --seed N]
 * --shot runs the simulation S seconds headless-fast, renders a few frames and saves a screenshot (verification).
 * --stress plays the furball and the gauntlet headless for SECONDS of match time each, AI-only and with a scripted
 * stand-in for the player, and fails on a friendly collision, a broken position or a ladder that does not advance. */
static Camera3D g_cam;
static int g_duels, g_timeouts; static float g_duel_time;
static float menu_cine_t;
static int g_inside_jet, g_lingering;   /* spectator camera staying with a falling wreck */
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
    if (g_boom_age < .1f)                                                    /* a nearby kill thumps the camera */
        camera_shake_level=fmaxf(camera_shake_level,1.8f*vclampf(1.0f-Vector3Distance(g_cam.position,g_boom_pos)/900.0f,0,1));
    camera_shake_level=fmaxf(camera_shake_level,.55f*g_cloud_density);       /* turbulence inside the deck */
    camera_shake_level=fmaxf(camera_shake_level,2.4f*g_impact*g_impact);     /* the jolt of being hit */
    camera_shake_level*=expf(-dt*3.7f);
    camera_shake_phase+=dt*75.0f;
    Vector3 offset={camera_shake_level*(.11f*sinf(camera_shake_phase)+.045f*sinf(camera_shake_phase*2.31f)),
                    camera_shake_level*(.08f*sinf(camera_shake_phase*1.37f)),
                    camera_shake_level*(.10f*cosf(camera_shake_phase*.91f))};
    g_cam.position=Vector3Add(g_cam.position,offset);
    g_cam.target=Vector3Add(g_cam.target,Vector3Scale(offset,.45f));
    if (g_cloud_density > .01f) {
        float roll=g_cloud_density*(.011f*sinf(camera_shake_phase*.23f)+.006f*sinf(camera_shake_phase*.61f));
        g_cam.up=Vector3RotateByAxisAngle(g_cam.up,norm3(Vector3Subtract(g_cam.target,g_cam.position)),roll);
    }
}

/* the kill camera follows the wreck recorded for this result */
static Vector3 wreck_position(void) {
    return aftermath_wreck >= 0 ? ned2r(wrecks[aftermath_wreck].pos) : ned2r(env.jets[0].rb.pos);
}

static void update_aftermath(float dt, float time_scale) {
    if (!aftermath_valid || (g_state != ST_KILLCAM && g_state != ST_DEBRIEF)) return;
    aftermath_t += dt * time_scale;
}

/* the jet the spectator camera is on: the chosen one while it lives, else a surviving blue jet, else any survivor */
static int follow_jet(void) {
    if (g_spec_cam >= 0 && g_spec_cam < env.n_jets && env.jets[g_spec_cam].alive) return g_spec_cam;
    for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive && env.jets[i].team == 0) return i;
    for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive) return i;
    return 0;
}
static void spectate_cycle(void) {
    for (int step = 0; step <= env.n_jets; step++) {
        g_spec_cam = (g_spec_cam + 1) % (env.n_jets + 1);             /* n_jets = the orbit camera */
        if (g_spec_cam == env.n_jets || env.jets[g_spec_cam].alive) return;
    }
}

static void orbit_wreck(Vector3 at, float age, float dt) {
    float angle = .8f + age * .34f, radius = 118.0f + 70.0f * (1.0f - expf(-age * 1.3f));
    Vector3 eye = Vector3Add(at, (Vector3){ radius * cosf(angle), 26.0f + 10.0f * age, radius * sinf(angle) });
    kill_frame_wreck(&at, &eye);
    float settle = 1.0f - expf(-7.0f * dt);
    g_cam.position = Vector3Lerp(g_cam.position, eye, settle);
    g_cam.target = Vector3Lerp(g_cam.target, at, settle);
    g_cam.up = (Vector3){ 0, 1, 0 };
    g_cam.fovy += (54.0f - g_cam.fovy) * settle;
}

static void update_camera(float dt) {
    g_inside_jet = 0; g_lingering = 0;
    if (aftermath_valid && (g_state == ST_KILLCAM || g_state == ST_DEBRIEF)) {
        orbit_wreck(wreck_position(), aftermath_t, dt);
        camera_shake(dt);
        return;
    }
    int player = !g_spectate && g_state != ST_MENU;
    if (player) {
        const JetState* j = &env.jets[0];
        int orbit = IsKeyDown(KEY_C) && g_state != ST_PAUSED && !mc_flying();
        int padlock = IsMouseButtonDown(MOUSE_BUTTON_RIGHT) && g_state != ST_PAUSED && !mc_flying();
        int o = padlock ? target_of(0) : -1;
        if (orbit) rig_orbit(&g_cam, 0, dt);
        else if (o >= 0) rig_chase(&g_cam, 0, norm3(Vector3Subtract(ned2r(env.jets[o].rb.pos), ned2r(j->rb.pos))), dt, 0);
        else {
            rig_chase(&g_cam, 0, ned2r(env.player_aim.aim), dt, 1);
            if (g_player_cam && j->alive) {
                Pose pose = { j->rb.pos, j->rb.q };
                g_cam.position = body2r(&pose, g_player_cam == 1 ? 6.0f : 2.1f, 0, -1.1f, 1);
                g_cam.target = body2r(&pose, 1000.0f, 0, -1.1f, 1);
                g_cam.up = ned2r(qrot(j->rb.q, v3(0, 0, -1)));
                g_inside_jet = g_player_cam;
            }
        }
        mc_apply(&g_cam);
        if (mc.blend > .25f) g_inside_jet = 0;
        camera_shake(dt);
        return;
    }
    if (g_state == ST_MENU) {                                                          /* cinematic: cut every 8 s */
        menu_cine_t += dt;
        int shot = ((int)(menu_cine_t / 8.0f)) % 3;
        g_spec_cam = shot == 0 ? 0 : shot == 1 ? env.n_jets / 2 : env.n_jets;
    }
    /* stay with a jet that has just been hit while it goes down */
    if (g_spec_cam < env.n_jets && !env.jets[g_spec_cam].alive) {
        for (int n = 0; n < NWRECK; n++) if (wrecks[n].used && wrecks[n].victim == g_spec_cam && wrecks[n].age < WRECK_LIFE && (wrecks[n].flying || wrecks[n].column > 6.0f)) {
            orbit_wreck(ned2r(wrecks[n].pos), wrecks[n].age, dt);
            g_lingering = 1;
            camera_shake(dt);
            return;
        }
    }
    int jet = follow_jet();
    if (g_spec_cam >= env.n_jets) rig_orbit(&g_cam, jet, dt);
    else rig_chase(&g_cam, jet, norm3(ned2r(env.jets[jet].rb.vel)), dt, 1);
    camera_shake(dt);
}

#define KILLCAM_SIM_S 1.5f
static void step_state(float dt) {
    if (g_state == ST_REPLAY) { replay_update(dt); return; }
    if (g_state == ST_PAUSED || g_state == ST_DEBRIEF) return;
    if (g_state == ST_KILLCAM) {
        g_banner_t += dt;
        radio_tick(dt);
        if (aftermath_t >= KILLCAM_SIM_S || viewer_enter_pressed() || IsKeyPressed(KEY_SPACE)) { g_state = ST_DEBRIEF; viewer_cursor(1); }
        else {
            viper_step_live(&env, dt * .4f);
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
        if (g_state == ST_PLAYING) { g_banner_t += dt; tactical_radio_update(dt); }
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
    float time_scale = g_state == ST_KILLCAM ? .4f : 1.0f;
    update_aftermath(dt, time_scale);
    missile_interp_frame(dt * time_scale);
    fx_update(dt * time_scale);
}

/* sky, terrain, aircraft, clouds, particles and the HDR composite; leaves the frame open for the 2D layer */
static void render_world(Camera3D cam, Vec3 focus, int hidden_jet) {
    const Preset* P = &PRESETS[preset_i];
    g_sun = P->sun; g_fog[0] = P->fog.x; g_fog[1] = P->fog.y; g_fog[2] = P->fog.z;
    g_terrain_sun_color = P->sun_col; g_terrain_sky = P->zenith;
    g_terrain_horizon = P->horizon;
    fx_active = fx_ready;
    g_view_pos = cam.position;
    if (fx_ready) { fx_targets(); BeginTextureMode(scene_rt); } else BeginDrawing();
    ClearBackground((Color){ (unsigned char)(255 * P->horizon.x), (unsigned char)(255 * P->horizon.y), (unsigned char)(255 * P->horizon.z), 255 });
    if (fx_ready) fx_sky(cam);
    rlSetClipPlanes(2.0, 120000.0);
    BeginMode3D(cam);
    rlDisableBackfaceCulling();
    draw_terrain(focus, cam);
    Vector3 sun = viewer_sun_dir(); float cpos[3] = { cam.position.x, cam.position.y, cam.position.z }, sdir[3] = { sun.x, sun.y, sun.z };
    SetShaderValue(unit_shader, unit_camera_loc, cpos, SHADER_UNIFORM_VEC3);
    SetShaderValue(unit_shader, unit_sun_loc, sdir, SHADER_UNIFORM_VEC3);
    rlDrawRenderBatchActive();
    if (IsShaderValid(unit_shader)) BeginShaderMode(unit_shader);
    rlDrawRenderBatchActive();
    draw_world(1.0f, g_debug, 1.0f, cam.position, hidden_jet);
    kill_draw_wrecks(cam.position);
    rlDrawRenderBatchActive();
    if (IsShaderValid(unit_shader)) EndShaderMode();
    rlDrawRenderBatchActive();
    if (fx_ready) {
        EndMode3D();
        EndTextureMode();
        if (g_cloud_base > 0.0f) { fx_cloud_render(cam); fx_cloud_composite(); }
        BeginTextureMode(scene_rt);
        BeginMode3D(cam);
        fx_draw(cam);
    } else {
        rlDisableDepthMask();
        draw_blasts(cam, GetFrameTime());
        rlDrawRenderBatchActive();
        rlEnableDepthMask();
    }
    rlEnableBackfaceCulling();
    EndMode3D();
    if (fx_ready) { EndTextureMode(); BeginDrawing(); ClearBackground(BLACK); fx_bloom_composite(); }
}

/* the controls sheet sits over whatever the frame holds */
static void viewer_end_frame(void) {
    if (g_controls) controls_screen();
    EndDrawing();
}

static void impact_vignette(void) {
    if (g_impact < 0.02f) return;
    int W = GetScreenWidth(), H = GetScreenHeight();
    Color red = { 190, 8, 0, (unsigned char)(210 * g_impact) }, clear = { 190, 8, 0, 0 };
    DrawRectangleGradientH(0, 0, W / 4, H, red, clear); DrawRectangleGradientH(W - W / 4, 0, W / 4, H, clear, red);
    DrawRectangleGradientV(0, 0, W, H / 4, red, clear); DrawRectangleGradientV(0, H - H / 4, W, H / 4, clear, red);
    DrawRectangle(0, 0, W, H, (Color){ 150, 0, 0, (unsigned char)(46 * g_impact) });
}

#ifdef VIPER_DEBUG
static void dbg_frame_begin(void);
#else
#define dbg_frame_begin() ((void)0)
#endif
static void render(void) {
    dbg_frame_begin();
    if (g_state == ST_REPLAY) { replay_render(); return; }
    int aftermath = aftermath_valid && (g_state == ST_KILLCAM || g_state == ST_DEBRIEF);
    Vector3 wreck = aftermath ? wreck_position() : (Vector3){0};
    Vec3 focus = aftermath ? v3(-wreck.z, wreck.x, -wreck.y) : env.jets[follow_jet()].rb.pos;
    render_world(g_cam, focus, g_inside_jet ? 0 : -1);
    cloud_overlay();
    if (!g_spectate && g_state != ST_MENU) impact_vignette();

    int W = GetScreenWidth(), H = GetScreenHeight();
    if (g_controls) {
        /* the sheet replaces the menu underneath, so nothing behind it takes the click */
    } else if (g_state == ST_MENU) {
        g_display_face = 1;
        menu_screen();
        g_display_face = 0;
    } else if (g_state == ST_DEBRIEF) {
        debrief_screen();
    } else if (g_state == ST_KILLCAM) {
        DrawRectangle(0, 0, W, 42, (Color){ 0, 0, 0, 200 }); DrawRectangle(0, H - 62, W, 62, (Color){ 0, 0, 0, 200 });
        DrawText("KILL CAM  /  0.4x", 32, 13, 16, HY);
        DrawText("[SPACE] SKIP", W - 32 - MeasureText("[SPACE] SKIP", 13), 15, 13, Fade(RAYWHITE, .7f));
        if (g_cause[0]) DrawText(g_cause, (W - MeasureText(g_cause, 22)) / 2, 72, 22, RAYWHITE);
        radio_draw();
    } else {
        int jet = g_spectate ? follow_jet() : 0;
        int riding = !g_spectate && mc.blend > .5f;
        if (g_inside_jet == 2) {
            Color frame = { 23, 31, 37, 255 };
            float w = (float)W, h = (float)H;
            DrawLineEx((Vector2){ w * .22f, h }, (Vector2){ w * .31f, h * .12f }, 13, frame);
            DrawLineEx((Vector2){ w * .78f, h }, (Vector2){ w * .69f, h * .12f }, 13, frame);
            DrawLineEx((Vector2){ w * .31f, h * .12f }, (Vector2){ w * .69f, h * .12f }, 10, frame);
        }
        if (!g_spectate) mc_overlay();
        if (riding) {
            int t = mc.engaged && env.missiles[mc.slot].active ? env.missiles[mc.slot].target : -1;
            Vector2 s;
            if (t >= 0 && t < env.n_jets && env.jets[t].alive && hud_target_visible(g_cam, env.jets[t].rb.pos, &s)) {
                diamond(s, 14, HR, 0);
                DrawText(g_callsign[t], (int)s.x - MeasureText(g_callsign[t], 12) / 2, (int)s.y - 32, 12, HR);
            }
            for (int m = 0; m < VIPER_MAX_MISSILES; m++)
                if (env.missiles[m].active && env.missiles[m].team != env.jets[0].team && env.missiles[m].target == 0 && ((int)(GetTime() * 4) & 1)) {
                    DrawText("MISSILE ALERT", W / 2 - MeasureText("MISSILE ALERT", 30) / 2, 80, 30, HR);
                    break;
                }
        } else if (env.jets[jet].alive && !g_lingering) { hud_world(g_cam, jet, !g_spectate); hud_panel(jet, !g_spectate); }
        int bandit = target_of(jet);
        if (g_spectate) {
            if (g_tele) graph_panel(jet, W - 348, 47);
            if (g_tele && bandit >= 0) graph_panel(bandit, W - 348, 295);
            DrawText(TextFormat("SPECTATE  %s  |  [TAB] camera: %s", MODE_NAMES[g_mode], g_spec_cam >= env.n_jets ? "ORBIT" : g_callsign[g_lingering ? g_spec_cam : jet]), 20, 16, 18, RAYWHITE);
        } else if (g_tele && bandit >= 0 && !riding) graph_panel(bandit, W - 348, 47);
        else if (!riding) DrawText("[G] NEURAL GRAPH", W - MeasureText("[G] NEURAL GRAPH", 11) - 18, 14, 11, (Color){ 150, 205, 215, 120 });
        if (g_state == ST_COUNTDOWN) {
            const char* t = g_count > 2 ? "3" : g_count > 1 ? "2" : "1";
            DrawText(t, W / 2 - MeasureText(t, 110) / 2, H / 2 - 160, 110, HY);
            DrawText("WEAPONS HOLD", W / 2 - MeasureText("WEAPONS HOLD", 24) / 2, H / 2 - 40, 24, HY);
        } else if (g_state == ST_PLAYING && g_match_t < 1.2f) {
            float life=vclampf(g_match_t/1.2f,0,1),wipe=vclampf(life/.28f,0,1),fade=vclampf((1.f-life)/.28f,0,1);
            wipe=wipe*wipe*(3.f-2.f*wipe); fade=fade*fade*(3.f-2.f*fade);
            int ey=96, half=(int)(150*wipe); Color ac=(Color){125,226,242,(unsigned char)(220*fade)};
            DrawLine(W/2-half-92,ey+10,W/2-92,ey+10,ac); DrawLine(W/2+92,ey+10,W/2+half+92,ey+10,ac);
            DrawText("// WEAPONS FREE //",W/2-MeasureText("// WEAPONS FREE //",15)/2,ey,15,ac);
        }
        if (g_state == ST_PLAYING || g_state == ST_COUNTDOWN) {
            heading_tape(jet);
            const char* clock = TextFormat("%d:%02d", (int)g_match_t / 60, (int)g_match_t % 60);
            DrawText(clock, (W-MeasureText(clock,22))/2, 40, 22, RAYWHITE);
            const char* tally = g_mode == MODE_GAUNTLET ? TextFormat("WAVE %d/3  %s", g_wave, ACES[g_wave - 1].name)
                                : g_mode == MODE_FURBALL ? TextFormat("VIPERS %d  |  BANDITS %d", jets_alive(0), jets_alive(1)) : NULL;
            if (tally) DrawText(tally, (W - MeasureText(tally, 13)) / 2, 66, 13, Fade(RAYWHITE, .85f));
        }
        if (g_state == ST_PLAYING) { banner_draw(); radio_draw(); }
        if (g_result && g_state == ST_PLAYING) DrawText(g_result, W / 2 - MeasureText(g_result, 64) / 2, H / 3, 64, !strcmp(g_result, "VICTORY") ? HY : HR);
        if (g_state == ST_PAUSED) pause_screen();
    }
    viewer_end_frame();
}

/* the keys handled outside any screen, then the player's flight controls: one frame of input */
static void viewer_frame_input(float dt) {
    if (IsKeyPressed(KEY_F9)) g_debug ^= 1;
    if (IsKeyPressed(KEY_F11) || (viewer_alt_down() && IsKeyPressed(KEY_ENTER))) viewer_toggle_fullscreen();
    if (IsKeyPressed(KEY_F1)) { if (g_controls) controls_close(); else controls_open(CONTROLS_REFERENCE); }
    g_esc_used = IsKeyPressed(KEY_ESCAPE) && g_controls;
    if (g_esc_used) controls_close();
    else if (IsKeyPressed(KEY_ESCAPE)) {
        if (g_state == ST_PLAYING || g_state == ST_COUNTDOWN) { g_state = ST_PAUSED; viewer_cursor(1); }
        else if (g_state == ST_PAUSED) { g_state = g_count > 0 ? ST_COUNTDOWN : ST_PLAYING; if (!g_spectate) viewer_cursor(0); }
        else if (g_state == ST_MENU && g_menu_page) g_menu_page = 0;
    }
    if (g_state != ST_MENU && g_state != ST_REPLAY && (IsKeyPressed(KEY_G) || IsKeyPressed(KEY_T))) { g_tele ^= 1; g_tele_user_override = 1; }
    if (g_spectate && g_state != ST_MENU && g_state != ST_REPLAY && IsKeyPressed(KEY_TAB)) spectate_cycle();
    if (!g_spectate && !g_controls && (g_state == ST_PLAYING || g_state == ST_COUNTDOWN)) player_input(&g_cam, dt);
}

/* one frame of everything that advances with time outside the simulation itself */
static void frame_advance(float dt) {
    if (g_state != ST_PAUSED) { update_viewer_effects(dt); g_impact *= expf(-dt * 3.2f); }
    mc_update(g_state == ST_PAUSED ? 0.0f : dt);
    if (g_state != ST_REPLAY) update_camera(dt);
    Camera3D view = g_state == ST_REPLAY ? replay.cam : g_cam;
    if (g_state == ST_REPLAY && replay.view == RV_HOLOGRAM) g_cloud_density = 0;
    else if (g_state != ST_PAUSED) cloud_update(dt, view);
}

#include "viewer_assets.inc"
#include "viewer_test.inc"
#include "viewer_verify.inc"
#ifdef VIPER_DEBUG
#include "viewer_debug.inc"
#endif

int main(int argc, char** argv) {
    const char* weights = NULL; const char* selftest = NULL; int smoke = 0;
    const char* shot = NULL; const char* shot_state = "menu"; float shot_s = 8.0f;
    int mode = MODE_WVR, diff = DIFF_ACE, test_tr = 0, shot_view = RV_DIRECTOR, shot_w = 0, shot_h = 0; float stress_s = 0;
    int ctl = 0, ctl_visible = 0, procedural = 0; const char* ctl_script = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights = argv[++i];
        else if (!strcmp(argv[i], "--procedural")) procedural = 1;        /* the generated mountains instead of the Isle of Man */
        else if (!strcmp(argv[i], "--cloud-base") && i + 1 < argc) g_cloud_base = (float)atof(argv[++i]);   /* m; 0 = no deck */
        else if (!strcmp(argv[i], "--cloud-thick") && i + 1 < argc) g_cloud_thick = fmaxf(100.0f, (float)atof(argv[++i]));
        else if (!strcmp(argv[i], "--smoke") && i + 1 < argc) smoke = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shot") && i + 1 < argc) shot = argv[++i];
        else if (!strcmp(argv[i], "--test-transitions")) test_tr = 1;
        else if (!strcmp(argv[i], "--selftest") && i + 1 < argc) selftest = argv[++i];
        else if (!strcmp(argv[i], "--stress") && i + 1 < argc) stress_s = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--state") && i + 1 < argc) shot_state = argv[++i];
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) shot_s = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) preset_i = atoi(argv[++i]) % 3;
        else if (!strcmp(argv[i], "--diff") && i + 1 < argc) diff = atoi(argv[++i]) % 3;
        else if (!strcmp(argv[i], "--view") && i + 1 < argc) shot_view = atoi(argv[++i]) % RV_COUNT;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--size") && i + 1 < argc) sscanf(argv[++i], "%dx%d", &shot_w, &shot_h);
#ifdef VIPER_DEBUG
        else if (!strcmp(argv[i], "--ctl")) ctl = 1;
        else if (!strcmp(argv[i], "--ctl-script") && i + 1 < argc) { ctl = 1; ctl_script = argv[++i]; }
        else if (!strcmp(argv[i], "--visible")) ctl_visible = 1;
#endif
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            const char* m = argv[++i];
            mode = !strcmp(m, "bvr") ? MODE_BVR : !strcmp(m, "gauntlet") ? MODE_GAUNTLET : !strcmp(m, "2v2") ? MODE_FURBALL : MODE_WVR;
        }
    }
    if (!viewer_load_dlz()) { fprintf(stderr, "launch-zone table could not be loaded\n"); return 2; }
    g_island = !procedural && viewer_load_island();
    if (!procedural && !g_island) fprintf(stderr, "Isle of Man terrain could not be loaded: procedural terrain\n");
    nn = viewer_load_pilot(weights);
    if (nn && !smoke) viper_nn_trace_weights(nn, &graph_weights);
    if (!nn) fprintf(stderr, "no brain weights at '%s': every pilot is the scripted tactician\n", g_pilot_source);
    else printf("pilot weights: %s | launch zones: %s\n", g_pilot_source, g_dlz_source);
    if (smoke) { sim_reset(); int bad = smoke_test(smoke); viper_nn_free(nn); return bad ? 1 : 0; }
#ifdef VIPER_DEBUG
    if (ctl) dbg_ctl_prepare();                                      /* protocol lines own stdout: raylib logs go to stderr */
#endif
    int automated = shot || test_tr || stress_s > 0 || selftest || ctl;
    g_profile_writable = !automated;
    profile_load();

    unsigned int window_flags = FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE;
    if (automated && !ctl_visible) window_flags |= FLAG_WINDOW_HIDDEN | FLAG_WINDOW_UNFOCUSED;
    if (!getenv("VIPER_NOVSYNC") && !automated) window_flags |= FLAG_VSYNC_HINT;
    SetConfigFlags(window_flags);
    InitWindow(1440, 810, "VIPER - Neural Dogfight");
    SetExitKey(KEY_NULL);
    SetWindowMinSize(1024, 640);
    if (!automated) {                                                 /* fit smaller screens: nothing hangs below the taskbar */
        int mon = GetCurrentMonitor(), mw = GetMonitorWidth(mon), mh = GetMonitorHeight(mon);
        if (mw > 0 && mh > 0 && (mw < 1480 || mh < 900)) {
            int w = mw - 80 < 1440 ? mw - 80 : 1440, h = mh - 120 < 810 ? mh - 120 : 810;
            Vector2 origin = GetMonitorPosition(mon);
            SetWindowSize(w, h); SetWindowPosition((int)origin.x + (mw - w) / 2, (int)origin.y + (mh - h) / 2);
        }
        if (g_fullscreen) ToggleBorderlessWindowed();
    }
    renderer_init();
    fx_init();
    ui_init();
    if ((shot || ctl) && shot_w >= 1024 && shot_h >= 640) { SetWindowSize(shot_w, shot_h); BeginDrawing(); EndDrawing(); }
    if (!automated || selftest) audio_init();
    SetTargetFPS(selftest ? 60 : automated ? 0 : 144);
    g_cam.up = (Vector3){ 0, 1, 0 }; g_cam.fovy = g_fov; g_cam.projection = CAMERA_PERSPECTIVE;

    /* the menu's background: a live neural vs neural duel */
    g_mode = mode;
    viper_showcase_flares = 1;                                       /* showcase-only flare model (core default off) */
    viper_showcase_envelope = 1;                                     /* one launch envelope for the player and the AI */
    int status = 0;
#ifdef VIPER_DEBUG
    if (ctl) status = dbg_ctl_run(ctl_script);
    else
#endif
    if (selftest) status = run_selftest(selftest);
    else if (test_tr) status = run_transition_test();
    else if (stress_s > 0) status = run_stress_test(stress_s);
    else if (shot) status = run_shot(shot, shot_state, mode, diff, shot_s, shot_view);
    else {
        viewer_reset_match(mode, DIFF_ACE, 1, ST_MENU);
        while (!WindowShouldClose() && !g_quit) {
            float dt = fminf(GetFrameTime(), 0.05f);
            viewer_frame_input(dt);
            step_state(dt);
            frame_advance(dt);
            Camera3D view = g_state == ST_REPLAY ? replay.cam : g_cam;
            g_listener = view.position;
            int replay_live = g_state == ST_REPLAY && replay.view != RV_HOLOGRAM && replay.playing;
            int me = g_state == ST_REPLAY ? replay.shot_jet : (g_spectate || g_state == ST_MENU) ? follow_jet() : 0;
            audio_update(dt, view, me, g_state == ST_PLAYING || g_state == ST_COUNTDOWN || g_state == ST_MENU || replay_live);
            render();
        }
    }
    audio_unload(); ui_unload(); fx_unload(); renderer_unload(); CloseWindow();
    viper_nn_free(nn);
    return status;
}

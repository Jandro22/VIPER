/* viewer_test.inc - included by viewer_main.inc: --test-transitions.
 * Cycles Menu -> Duel -> Pause -> Spectate -> Menu -> Duel -> Furball -> Gauntlet through the same calls the UI buttons make (viewer_reset_match)
 * and checks after each one: both jets spawned above terrain + margin with full ammo and weapons held, the rendered terrain
 * mesh agrees with the simulator's terrain under the jets, missile/ribbon/particle tables are empty, and nobody dies or wins
 * in the first 5 seconds.  Exit 0 = pass. */
static int tt_fail;
static void tt_check(int ok, const char* what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what); tt_fail += !ok; }

static float tt_mesh_height_near(Vec3 p) {
    float best = 1e30f, h = 0.0f;
    for (int v = 0; v < TERRAIN_VERTS; v++) {
        float x = -terrain_mesh.vertices[v * 3 + 2], y = terrain_mesh.vertices[v * 3 + 0];
        float d = (x - p.x) * (x - p.x) + (y - p.y) * (y - p.y);
        if (d < best) { best = d; h = terrain_mesh.vertices[v * 3 + 1]; }
    }
    return h;
}

static void tt_step(const char* name) {
    char line[220];
    int red = opponent_of(0);
    const JetState* b = &env.jets[0];
    const JetState* r = red >= 0 ? &env.jets[red] : NULL;
    float gb = viper_ground_height(&env.world, b->rb.pos.x, b->rb.pos.y);
    float gr = r ? viper_ground_height(&env.world, r->rb.pos.x, r->rb.pos.y) : 0;
    int fresh = 1;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) fresh &= !env.missiles[m].active;
    int ribs_n = 0, bills_n = 0;
    for (int i = 0; i < NRIB; i++) ribs_n += ribs[i].n > 0;
    for (int i = 0; i < NBB; i++) bills_n += bills[i].alive;
    snprintf(line, sizeof line, "%-9s spawn: blue %.0f m / red %.0f m above ground, AIM-9 %d/%d, guns %d, missiles in flight %d, ribbons %d, particles %d",
             name, -b->rb.pos.z - gb, r ? -r->rb.pos.z - gr : -1.0f, b->n_aim9, r ? r->n_aim9 : -1, b->gun_rounds, !fresh, ribs_n, bills_n);
    tt_check(r && -b->rb.pos.z - gb > 1200.0f && -r->rb.pos.z - gr > 1200.0f && b->n_aim9 > 0 && r->n_aim9 > 0 && fresh && ribs_n == 0 && bills_n == 0, line);
    /* render a frame so the terrain mesh is rebuilt for this world, then compare it with the simulator */
    update_camera(1.0f / 60.0f); render();
    float mh = tt_mesh_height_near(b->rb.pos), sh = viper_ground_height(&env.world, b->rb.pos.x, b->rb.pos.y);
    snprintf(line, sizeof line, "%-9s terrain: mesh %.0f m vs simulator %.0f m under the blue jet (cell 200 m), world id %d", name, mh, sh, env.world.terrain_id);
    tt_check(fabsf(mh - sh) < 250.0f, line);
    for (float t = 0; t < 5.0f; t += 1.0f / 60.0f) { step_state(1.0f / 60.0f); fx_update(1.0f / 60.0f); update_camera(1.0f / 60.0f); }
    red = opponent_of(0);
    snprintf(line, sizeof line, "%-9s after 5 s: blue %s, red %s, result %s", name, env.jets[0].alive ? "alive" : "DEAD", red >= 0 ? "alive" : "DEAD", g_result ? g_result : "none");
    tt_check(env.jets[0].alive && red >= 0 && !g_result, line);
}

static void tt_click(Vector2 at) {
    g_test_mouse = 1; g_test_point = at; g_test_button = 1;
}
static Vector2 tt_mid(Rectangle r) { return (Vector2){ r.x + r.width * .5f, r.y + r.height * .5f }; }
/* let the briefing panel finish sliding in before aiming at its button */
static void tt_settle(void) {
    g_test_mouse = 1; g_test_button = 0; g_test_point = (Vector2){ 0, 0 };
    float last = -1; int still = 0;
    for (int k = 0; k < 3000 && still < 5; k++) { render(); still = fabsf(g_launch_rect.y - last) < .5f ? still + 1 : 0; last = g_launch_rect.y; }
}

/* fire one missile of `wpn` from jet 0 at a target placed `ahead` metres up the nose, flying away or head on */
static int tt_shot(int wpn, float ahead, float off_deg, int head_on, int afterburner) {
    JetState* a = &env.jets[0]; int t = opponent_of(0); if (t < 0) t = 1;
    JetState* b = &env.jets[t];
    a->rb.pos = v3(0, 0, -6000); a->rb.vel = v3(250, 0, 0); a->rb.q = qmake(1, 0, 0, 0);
    a->n_aim9 = 4; a->n_amraam = 4; a->wpn_cd = 0; a->alive = 1;
    b->alive = 1; b->ab = afterburner ? 1.0f : 0.0f;
    b->rb.pos = v3(ahead * cosf(off_deg * DEG2RAD), ahead * sinf(off_deg * DEG2RAD), -6000);
    b->rb.vel = v3(head_on ? -250.0f : 250.0f, 0, 0);
    a->target = (int8_t)t; env.trk_own[0] |= 1ull << t;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) env.missiles[m].active = 0;
    return viper_weapon_fire(&env, 0, wpn);
}

static void tt_envelope(void) {
    viewer_reset_match(MODE_WVR, DIFF_ACE, 0, ST_COUNTDOWN);
    int ok = tt_shot(VWPN_IR, 5900, 0, 0, 0) && !tt_shot(VWPN_IR, 6100, 0, 0, 0)            /* tail 6.0 km */
             && tt_shot(VWPN_IR, 4100, 0, 1, 0) && !tt_shot(VWPN_IR, 4300, 0, 1, 0)         /* head on 4.2 km */
             && tt_shot(VWPN_IR, 6800, 0, 0, 1) && !tt_shot(VWPN_IR, 7000, 0, 0, 1)         /* +15 % on an afterburning target */
             && tt_shot(VWPN_IR, 3000, 29, 0, 0) && !tt_shot(VWPN_IR, 3000, 31, 0, 0)       /* 30 deg cone */
             && !tt_shot(VWPN_IR, 11500, 0, 0, 1)
             && tt_shot(VWPN_AAM, 25800, 34, 0, 0) && !tt_shot(VWPN_AAM, 26300, 0, 0, 0) && !tt_shot(VWPN_AAM, 9000, 37, 0, 0);
    tt_check(ok, "envelope  AIM-9X 6.0 / 4.2 km, +15 % vs afterburner, 30 deg; AMRAAM 26 km, 35 deg");
    viper_showcase_envelope = 0;
    ok = tt_shot(VWPN_IR, 11500, 0, 1, 0) && tt_shot(VWPN_AAM, 9000, 43, 0, 0);
    viper_showcase_envelope = 1;
    tt_check(ok, "envelope  flag off: the simulator's own limits are unchanged");
}

static void tt_pass10(void) {
    tt_envelope();
    viewer_reset_match(MODE_FURBALL, DIFF_ACE, 0, ST_COUNTDOWN);
    tt_check(env.jets[0].gun_rounds == PLAYER_GUN_ROUNDS && g_rack_gun == PLAYER_GUN_ROUNDS && env.jets[1].gun_rounds == 510 && env.jets[2].gun_rounds == 510,
             "ammo      player 2400, every AI jet 510");
    int cold = 1;
    for (int k = 0; k < 150; k++) {          /* 2.5 s of the countdown */
        player_input(&g_cam, 1.0f / 60.0f); step_state(1.0f / 60.0f); frame_advance(1.0f / 60.0f); render();
        cold &= g_state == ST_COUNTDOWN && g_seeker_state == 0 && g_seeker_target == -1 && g_seeker_dwell == 0.0f;
    }
    tt_check(cold, "countdown seeker stays cold and unset for the whole hold");
    for (int k = 0; k < 60; k++) { step_state(1.0f / 60.0f); frame_advance(1.0f / 60.0f); }
    float before = g_impact; g_force_kill = 0; step_state(1.0f / 60.0f);
    tt_check(before == 0.0f && g_impact > 0.9f, "impact    losing the jet raises the hit vignette and jolt at once");

    /* controls brief: first launch of a session shows it; the box is remembered; Launch starts the sortie */
    viewer_reset_match(MODE_WVR, DIFF_ACE, 1, ST_MENU);
    int keep_skip = g_skip_brief; g_skip_brief = 0; g_brief_seen = 0; g_menu_page = 1; g_test_mouse = 1; g_test_button = 0;
    tt_settle(); tt_click(tt_mid(g_launch_rect)); render(); g_test_button = 0;
    tt_check(g_controls == CONTROLS_PREFLIGHT && g_state == ST_MENU, "controls  first launch opens the pre-flight brief");
    render(); render(); tt_click(tt_mid(g_controls_box)); render(); g_test_button = 0;
    tt_check(g_skip_brief == 1 && g_controls == CONTROLS_PREFLIGHT, "controls  skip-on-next-launch box toggles");
    tt_click(tt_mid(g_controls_go)); render(); g_test_button = 0;
    tt_check(!g_controls && g_state == ST_COUNTDOWN && !g_spectate && g_brief_seen, "controls  Launch Sortie starts the duel");
    controls_open(CONTROLS_REFERENCE);
    int paused = g_state == ST_PAUSED; controls_close();
    tt_check(paused && g_state == ST_COUNTDOWN && !g_controls, "controls  F1 pauses the fight and resumes it on close");
    viewer_reset_match(MODE_WVR, DIFF_ACE, 1, ST_MENU); g_menu_page = 1;
    tt_settle(); tt_click(tt_mid(g_launch_rect)); render(); g_test_button = 0;
    tt_check(!g_controls && g_state == ST_COUNTDOWN, "controls  later launches go straight to the sortie");
    g_skip_brief = keep_skip;

    /* replay: everything reachable with the mouse, at three window sizes */
    for (float t = 0; t < 25.0f; t += 1.0f / 60.0f) { env.jets[0].health = 1.0f; step_state(1.0f / 60.0f); frame_advance(1.0f / 60.0f); }
    replay_open(0); g_test_mouse = 1; g_test_button = 0;
    int w0 = GetScreenWidth(), h0 = GetScreenHeight(), fits = 1, clicks = 1;
    const int sizes[3][2] = { { 1280, 720 }, { 1920, 1080 }, { 1440, 810 } };
    for (int n = 0; n < 3; n++) {
        SetWindowSize(sizes[n][0], sizes[n][1]);
        for (int k = 0; k < 3; k++) render();
        ReplayUI u = replay_ui(); int W = GetScreenWidth(), H = GetScreenHeight();
        Rectangle all[] = { u.tab[0], u.tab[RV_COUNT - 1], u.bar, u.track, u.play, u.speed[2], u.hud, u.rematch, u.back };
        for (int i = 0; i < 9; i++) fits &= all[i].x >= 0 && all[i].y >= 0 && all[i].x + all[i].width <= W && all[i].y + all[i].height <= H - 20;
        fits &= u.speed[2].x + u.speed[2].width < u.hud.x;
        #define RC(cond, bit) do { if (!(cond)) { clicks &= 0; printf("    replay click check %d failed at %dx%d\n", bit, W, H); } } while (0)
        for (int v = RV_COUNT - 1; v >= 0; v--) { tt_click(tt_mid(u.tab[v])); replay_update(1.0f / 60.0f); render(); g_test_button = 0; RC(replay.view == v, 1); }
        for (int k = 0; k < 3; k++) { tt_click(tt_mid(u.speed[2 - k])); replay_update(0); g_test_button = 0; RC(replay.speed == (float)(4 >> k), 2); }
        int was = replay.playing; tt_click(tt_mid(u.play)); replay_update(0); g_test_button = 0; RC(replay.playing != was, 3);
        tt_click((Vector2){ u.track.x + u.track.width * .75f, u.track.y + 10 }); replay_update(0); g_test_button = 0;
        RC(fabsf(replay.cursor - .75f * replay_end()) < 2.0f && !replay.playing, 4);
        g_test_button = 3; replay_update(0); g_test_button = 0;
        tt_click(tt_mid(u.hud)); replay_update(0); g_test_button = 0; RC(replay.hud_off, 5);
        render();
        tt_click((Vector2){ W * .5f, H * .5f }); replay_update(0); g_test_button = 3; replay_update(0); g_test_button = 0; RC(!replay.hud_off, 6);
        #undef RC
    }
    tt_check(fits, "replay    tabs and bottom bar stay on screen at 1280x720, 1920x1080 and 1440x810");
    tt_check(clicks, "replay    mouse alone drives view tabs, speeds, play, scrubber and HUD");
    ReplayUI u = replay_ui(); tt_click(tt_mid(u.back)); replay_update(0); g_test_button = 0;
    tt_check(g_state == ST_DEBRIEF && !replay_env_saved, "replay    the Back button returns to the debrief");
    SetWindowSize(w0, h0); g_test_mouse = 0; g_test_button = 0;
}

static int run_transition_test(void) {
    printf("[viewer transitions]\n");
    viewer_reset_match(MODE_WVR, DIFF_ACE, 1, ST_MENU);            tt_step("menu");
    viewer_reset_match(MODE_WVR, DIFF_ACE, 0, ST_COUNTDOWN);       tt_step("duel");
    g_state = ST_PAUSED;
    viewer_reset_match(g_mode, g_diff, 1, ST_COUNTDOWN);           tt_step("spectate");
    viewer_reset_match(g_mode, DIFF_ACE, 1, ST_MENU);              tt_step("menu");
    viewer_reset_match(MODE_BVR, DIFF_VETERAN, 0, ST_COUNTDOWN);   tt_step("duel bvr");
    viewer_reset_match(MODE_WVR, DIFF_ROOKIE, 0, ST_COUNTDOWN);    tt_step("duel wvr");
    viewer_reset_match(MODE_FURBALL, DIFF_ACE, 0, ST_COUNTDOWN);   tt_step("furball");
    tt_check(env.n_jets == 4 && jets_alive(0) == 2 && jets_alive(1) == 2 && !strcmp(g_callsign[1], "VIPER-2") && (!nn || gp.brainy[1]) &&
             v3len(v3sub(env.jets[0].rb.pos, env.jets[1].rb.pos)) > 400.0f, "furball   two a side, neural VIPER-2 in formation");
    replay_open(1);
    for (int v = RV_DIRECTOR; v < RV_COUNT; v++) { replay_set_view(v); replay.playing = 1; for (int k = 0; k < 30; k++) { replay_update(1.0f / 60.0f); render(); } }
    float before = env.jets[0].rb.pos.x;
    replay_close();
    tt_check(!replay_env_saved && !g_fx_replay && g_state == ST_DEBRIEF && jets_alive(0) == 2, "replay    live state restored after all 3D views");
    (void)before;
    viewer_reset_match(MODE_GAUNTLET, DIFF_ACE, 0, ST_COUNTDOWN);  tt_step("gauntlet");
    tt_check(g_wave == 1 && !strcmp(g_callsign[1], "KESTREL-1") && !gp.brainy[1], "gauntlet  wave 1 is the scripted KESTREL-1");
    for (int wave = 2; wave <= 3; wave++) {
        g_force_kill = opponent_of(0);
        for (float s = 0; s < WAVE_CLEAR_S + 1.0f; s += 1.0f / 60.0f) { env.jets[0].health = 1.0f; step_state(1.0f / 60.0f); }
        char what[120];
        snprintf(what, sizeof what, "gauntlet  wave %d: %s in, latency %d, player repaired, no result yet", wave, g_callsign[1], gp.latency[1]);
        tt_check(g_wave == wave && env.jets[1].alive && !g_result && !strcmp(g_callsign[1], ACES[wave - 1].name) &&
                 gp.latency[1] == ACES[wave - 1].latency && env.jets[0].n_aim9 == WVR_AIM9, what);
    }
    g_force_kill = opponent_of(0);
    for (float s = 0; s < 1.0f; s += 1.0f / 60.0f) { env.jets[0].health = 1.0f; step_state(1.0f / 60.0f); }
    tt_check(g_result && !strcmp(g_result, "VICTORY") && g_rank >= RANK_B, "gauntlet  third kill wins the ladder and is ranked");
    {
        int w0 = GetScreenWidth(), h0 = GetScreenHeight();
        SetWindowSize(1100, 700);
        for (int k = 0; k < 4; k++) { update_camera(1.0f / 60.0f); render(); }
        int resized = GetScreenWidth() != w0 && fx_w == GetScreenWidth() && fx_h == GetScreenHeight() && fx_ready;
        SetWindowSize(w0, h0);
        for (int k = 0; k < 4; k++) render();
        tt_check(resized && fx_w == w0 && fx_h == h0, "resize    render targets follow the window both ways");
    }
    {
        ModeRecord keep = g_profile[MODE_WVR]; int was = g_profile_writable; char path[512];
        snprintf(path, sizeof path, "%s", "build/viewer/profile_test.cfg");
        _putenv_s("VIPER_PROFILE", path);
        g_profile_writable = 1; profile_clear();
        profile_record(MODE_WVR, RANK_A, 1, 70.0f); profile_record(MODE_WVR, RANK_S, 1, 55.0f); profile_record(MODE_WVR, RANK_C, 0, 20.0f);
        profile_record(MODE_FURBALL, RANK_B, 1, 99.0f);
        profile_clear(); profile_load();
        tt_check(g_profile[MODE_WVR].rank == RANK_S && g_profile[MODE_WVR].streak == 0 && g_profile[MODE_WVR].best_streak == 2 &&
                 fabsf(g_profile[MODE_WVR].best_time - 55.0f) < .01f && g_profile[MODE_FURBALL].streak == 1 && g_profile[MODE_BVR].rank == RANK_NONE,
                 "profile   best rank, fastest win and streak survive a save and reload");
        remove(path); _putenv_s("VIPER_PROFILE", ""); g_profile_writable = was; g_profile[MODE_WVR] = keep;
    }
    tt_pass10();
    printf("VIEWER TRANSITIONS: %s (%d failures)\n", tt_fail ? "FAIL" : "PASS", tt_fail);
    return tt_fail ? 1 : 0;
}

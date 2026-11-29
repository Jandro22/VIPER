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
    printf("VIEWER TRANSITIONS: %s (%d failures)\n", tt_fail ? "FAIL" : "PASS", tt_fail);
    return tt_fail ? 1 : 0;
}

/* viewer_test.inc - included by viewer_main.inc: --test-transitions.
 * Cycles Menu -> Duel -> Pause -> Spectate -> Menu -> Duel through the same calls the UI buttons make (viewer_reset_match)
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
    snprintf(line, sizeof line, "%-9s terrain: mesh %.0f m vs simulator %.0f m under the blue jet (cell 400 m), world id %d", name, mh, sh, env.world.terrain_id);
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
    printf("VIEWER TRANSITIONS: %s (%d failures)\n", tt_fail ? "FAIL" : "PASS", tt_fail);
    return tt_fail ? 1 : 0;
}

/* viewer_controls.inc - included by viewer_game.inc: the Flight Controls brief (three columns), shown before the first
 * sortie of a session unless switched off, and any time from the main menu, the pause menu or F1.  Also fullscreen. */
enum { CONTROLS_CLOSED = 0, CONTROLS_PREFLIGHT, CONTROLS_REFERENCE };
static int g_controls, g_controls_fresh, g_controls_resume, g_brief_seen;
static int g_esc_used;                                 /* this frame's Esc already closed the sheet */
static Rectangle g_controls_go, g_controls_box;        /* where the last frame drew them (read by the tests) */

static void viewer_toggle_fullscreen(void) {
    g_fullscreen ^= 1;
    if (!IsWindowHidden()) ToggleBorderlessWindowed();
    profile_save();
}

static void controls_open(int how) {
    g_controls = how; g_controls_fresh = 1; g_controls_resume = 0;
    if (g_state == ST_PLAYING || g_state == ST_COUNTDOWN) { g_state = ST_PAUSED; g_controls_resume = 1; viewer_cursor(1); }
}

static void controls_close(void) {
    g_controls = CONTROLS_CLOSED;
    if (g_controls_resume && g_state == ST_PAUSED) { g_state = g_count > 0 ? ST_COUNTDOWN : ST_PLAYING; if (!g_spectate) viewer_cursor(0); }
    g_controls_resume = 0;
}

static void controls_launch(void) {
    g_controls = CONTROLS_CLOSED; g_brief_seen = 1;
    audio_ui_confirm();
    viewer_reset_match(g_mode, g_diff, 0, ST_COUNTDOWN);
}

typedef struct { const char* key; const char* action; } ControlRow;
static const ControlRow CONTROL_COLUMNS[3][10] = {
    { { "MOUSE", "Aim (the jet follows)" }, { "W / S", "Pitch" }, { "A / D", "Roll" }, { "Q / E", "Rudder" }, { "WHEEL", "Throttle (Shift / Ctrl)" },
      { "B", "Airbrake  (G gear)" }, { "C", "Free look" }, { "RMB", "Padlock the bandit" }, { "Z", "Zoom" }, { "V", "Camera view" } },
    { { "LMB", "Vulcan cannon" }, { "SPACE (TAP)", "Fire missile" }, { "SPACE (HOLD)", "Missile cam" }, { "1 / 2", "AIM-9X / AMRAAM" }, { "X / MMB", "Target" },
      { "F", "Flare salvo" } },
    { { "G / T", "Neural brain graph" }, { "ESC", "Pause" }, { "R", "Rematch" }, { "F11 / ALT+ENTER", "Fullscreen" }, { "F1", "Controls" }, { "TAB", "Spectate: next jet" },
      { "V", "Debrief: replay theater" }, { "C", "Replay: next view" }, { "H", "Replay: hide HUD" }, { "1 2 3", "Replay: speed" } },
};
static const char* CONTROL_TITLES[3] = { "FLIGHT & CAMERA", "WEAPONS & DEFENCE", "MODES & REPLAY" };

static void controls_screen(void) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    int fresh = g_controls_fresh; g_controls_fresh = 0;
    DrawRectangle(0, 0, W, H, (Color){ 6, 10, 18, 228 });
    int width = W - 96 > 1320 ? 1320 : W - 96, x0 = (W - width) / 2;
    int row = H < 760 ? 30 : 34, block = 128 + 10 * row + 118, y0 = (H - block) / 2;
    if (y0 < 20) y0 = 20;
    g_display_face = 1;
    DrawText("FLIGHT CONTROLS", x0, y0, 34, RAYWHITE);
    g_display_face = 0;
    DrawLine(x0, y0 + 54, x0 + width, y0 + 54, (Color){ 255, 255, 255, 130 });
    DrawText(g_controls == CONTROLS_PREFLIGHT ? "PRE-FLIGHT BRIEF  /  FLY WITH THE MOUSE, THE INSTRUCTOR DOES THE REST" : "REFERENCE", x0, y0 + 64, 13, (Color){ 170, 196, 220, 255 });
    int gap = 18, cw = (width - 2 * gap) / 3, top = y0 + 96;
    for (int c = 0; c < 3; c++) {
        int x = x0 + c * (cw + gap);
        DrawRectangle(x, top, cw, 40 + 10 * row + 8, (Color){ 24, 28, 38, 225 });
        DrawRectangle(x, top, cw, 3, c == 1 ? (Color){ 255, 108, 84, 255 } : (Color){ 150, 212, 255, 255 });
        DrawText(CONTROL_TITLES[c], x + 14, top + 15, 15, RAYWHITE);
        int key_w = cw * 42 / 100;
        for (int r = 0; r < 10 && CONTROL_COLUMNS[c][r].key; r++) {
            int y = top + 42 + r * row, size = 13;
            const char* key = CONTROL_COLUMNS[c][r].key;
            while (size > 9 && MeasureText(key, size) > key_w - 20) size--;
            DrawRectangle(x + 12, y + 3, MeasureText(key, size) + 14, row - 8, (Color){ 232, 237, 244, 235 });
            DrawText(key, x + 19, y + (row - 2 - size) / 2, size, (Color){ 16, 20, 28, 255 });
            int asize = 14;
            while (asize > 10 && MeasureText(CONTROL_COLUMNS[c][r].action, asize) > cw - key_w - 22) asize--;
            DrawText(CONTROL_COLUMNS[c][r].action, x + key_w + 12, y + (row - 2 - asize) / 2, asize, (Color){ 208, 220, 232, 255 });
        }
    }
    int by = top + 48 + 10 * row + 24;
    if (g_controls == CONTROLS_PREFLIGHT) {
        Rectangle go = { (float)(W / 2 - 220), (float)by, 440, 50 };
        g_controls_go = go;
        int confirm = !fresh && (IsKeyPressed(KEY_SPACE) || viewer_enter_pressed());
        if (editorial_button(go, "LAUNCH SORTIE  [SPACE / ENTER]", 1, 20) || confirm) { controls_launch(); return; }
        Rectangle box = { (float)(W / 2 - 112), (float)(by + 62), 224, 24 };
        g_controls_box = box;
        dbg_ui("SKIP ON NEXT LAUNCH", DBG_CHECKBOX, box, 13, 28, (int)box.width - 28);
        int hover = CheckCollisionPointRec(viewer_mouse(), box);
        DrawRectangleLines((int)box.x + 2, (int)box.y + 4, 15, 15, hover ? RAYWHITE : (Color){ 190, 205, 220, 255 });
        if (g_skip_brief) DrawRectangle((int)box.x + 5, (int)box.y + 7, 9, 9, RAYWHITE);
        DrawText("SKIP ON NEXT LAUNCH", (int)box.x + 28, (int)box.y + 6, 13, hover ? RAYWHITE : (Color){ 170, 190, 210, 255 });
        if (hover && viewer_mouse_pressed()) { g_skip_brief ^= 1; audio_ui_click(); profile_save(); }
        if (editorial_button((Rectangle){ (float)x0, (float)by + 10, 140, 32 }, "BACK  [ESC]", 0, 14)) controls_close();
    } else {
        Rectangle done = { (float)(W / 2 - 150), (float)by, 300, 46 };
        if (editorial_button(done, "CLOSE  [ESC / F1]", 1, 18)) controls_close();
    }
}

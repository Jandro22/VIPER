/* viewer_debug.inc - development builds only (VIPER_DEBUG, set by build_viewer.ps1; build_release.ps1 leaves it out).
 *
 * A text control protocol that lets a script or a coding agent drive the game without looking at it:
 *   viper_viewer.exe --ctl [--visible] [--size WxH]     one command per line on stdin, one JSON line per reply on stdout
 *   viper_viewer.exe --ctl-script file.viper            run a script (a repro or a regression case); exit 1 on any failure
 * Every reply line starts with "VIPERCTL " (raylib's own log goes to stderr).  tools/viperctl.py keeps one process alive
 * between shell commands, and tools/viper_mcp.py offers the same commands as MCP tools.  "help" lists the commands.
 *
 * What it adds to the game:
 *   - a semantic UI tree: every widget the menus draw is recorded with a stable id (screen.label), its text, bounds and
 *     whether the text fits; every string drawn is recorded too.  Overlaps, off-screen widgets and overflowing labels are
 *     found from data, not pixels.
 *   - inspectors for the camera, physics, neural pilots, audio, input, animation timers, match state, renderer, timing;
 *   - render diagnostics from a read-back frame: luminance, clipping, NaN/Inf in the HDR buffer, which jets and missiles
 *     are on screen, in front of the camera and not behind terrain;
 *   - deterministic time travel: inputs are recorded per tick, the simulation is snapshotted every second, any recorded
 *     tick can be restored and replayed, and a replay is checked tick by tick against the original run;
 *   - repro files: the commands of a session plus a fingerprint of every tick; replaying one later reports the first
 *     tick where the simulation diverges and the fields that changed;
 *   - a coverage-guided fuzzer over menu clicks, keys and flight inputs that saves each failure it finds, minimised, to a
 *     corpus that `corpus` replays as a regression suite. */
#include <signal.h>
#include <stdarg.h>
#include <direct.h>
#include <process.h>

#define DBG_PREFIX "VIPERCTL "
static int dbg_ctl, dbg_quiet, dbg_quit_requested;
static float dbg_dt = 1.0f / 60.0f;

/* ================================================================ JSON writer */
static char* dbg_jbuf; static size_t dbg_jlen, dbg_jcap;
static int jdepth, jfirst[64], jkeyed;
static void jraw(const char* t) {
    size_t l = strlen(t);
    if (dbg_jlen + l + 1 > dbg_jcap) { dbg_jcap = (dbg_jlen + l + 1) * 2 + 65536; dbg_jbuf = realloc(dbg_jbuf, dbg_jcap); }
    memcpy(dbg_jbuf + dbg_jlen, t, l + 1); dbg_jlen += l;
}
static void jreset(void) { dbg_jlen = 0; jdepth = 0; jkeyed = 0; jraw(""); }
static void jsep(void) {
    if (jkeyed) { jkeyed = 0; return; }
    if (jdepth > 0) { if (!jfirst[jdepth]) jraw(","); jfirst[jdepth] = 0; }
}
static void jquoted(const char* s) {
    char buf[8]; jraw("\"");
    for (const unsigned char* p = (const unsigned char*)(s ? s : ""); *p; p++) {
        if (*p == '"' || *p == '\\') { buf[0] = '\\'; buf[1] = (char)*p; buf[2] = 0; jraw(buf); }
        else if (*p < 0x20) { snprintf(buf, sizeof buf, "\\u%04x", *p); jraw(buf); }
        else { buf[0] = (char)*p; buf[1] = 0; jraw(buf); }
    }
    jraw("\"");
}
static void jkey(const char* k) { jsep(); jquoted(k); jraw(":"); jkeyed = 1; }
static void jobj(void) { jsep(); jraw("{"); jfirst[++jdepth] = 1; }
static void jobj_end(void) { jraw("}"); jdepth--; }
static void jarr(void) { jsep(); jraw("["); jfirst[++jdepth] = 1; }
static void jarr_end(void) { jraw("]"); jdepth--; }
static void jstr(const char* s) { jsep(); jquoted(s); }
static void jint(long long v) { char b[32]; jsep(); snprintf(b, sizeof b, "%lld", v); jraw(b); }
static void jbool(int v) { jsep(); jraw(v ? "true" : "false"); }
static void jnull(void) { jsep(); jraw("null"); }
static void jnum(double v) {                       /* NaN and Inf are reported as strings: the point is to see them */
    char b[40]; jsep();
    if (isnan(v)) jraw("\"NaN\""); else if (isinf(v)) jraw(v > 0 ? "\"Inf\"" : "\"-Inf\"");
    else { snprintf(b, sizeof b, "%.6g", v); jraw(b); }
}
static void jfmt(const char* fmt, ...) { char b[512]; va_list a; va_start(a, fmt); vsnprintf(b, sizeof b, fmt, a); va_end(a); jstr(b); }
#define JK_STR(k, v) do { jkey(k); jstr(v); } while (0)
#define JK_INT(k, v) do { jkey(k); jint(v); } while (0)
#define JK_NUM(k, v) do { jkey(k); jnum(v); } while (0)
#define JK_BOOL(k, v) do { jkey(k); jbool(v); } while (0)
static void jvec3(const char* k, double x, double y, double z) { jkey(k); jarr(); jnum(x); jnum(y); jnum(z); jarr_end(); }
static void jrect(const char* k, Rectangle r) { jkey(k); jarr(); jnum(r.x); jnum(r.y); jnum(r.width); jnum(r.height); jarr_end(); }

/* ================================================================ input virtualisation */
#define DBG_KEYS 512
static int dbg_key_ticks[DBG_KEYS], dbg_btn_ticks[3], dbg_delta_ticks;
static unsigned char dbg_key_now[DBG_KEYS], dbg_key_was[DBG_KEYS], dbg_btn_now[3], dbg_btn_was[3];
static Vector2 dbg_delta, dbg_delta_now; static float dbg_wheel, dbg_wheel_now;
static int dbg_click_phase; static Vector2 dbg_click_at;

static bool dbg_key_down(int k) { return (IsKeyDown)(k) || (k >= 0 && k < DBG_KEYS && dbg_key_now[k]); }
static bool dbg_key_pressed(int k) { return (IsKeyPressed)(k) || (k >= 0 && k < DBG_KEYS && dbg_key_now[k] && !dbg_key_was[k]); }
static bool dbg_mouse_button_down(int b) { return (IsMouseButtonDown)(b) || (b >= 0 && b < 3 && dbg_btn_now[b]); }
static bool dbg_mouse_button_pressed(int b) { return (IsMouseButtonPressed)(b) || (b >= 0 && b < 3 && dbg_btn_now[b] && !dbg_btn_was[b]); }
static Vector2 dbg_mouse_delta(void) { Vector2 d = (GetMouseDelta)(); d.x += dbg_delta_now.x; d.y += dbg_delta_now.y; return d; }
static float dbg_wheel_move(void) { return (GetMouseWheelMove)() + dbg_wheel_now; }
static bool dbg_window_focused(void) { return dbg_ctl || (IsWindowFocused)(); }
static float dbg_frame_time(void) { return dbg_ctl ? dbg_dt : (GetFrameTime)(); }

static const struct { const char* name; int key; } DBG_KEY_NAMES[] = {
    {"SPACE",KEY_SPACE},{"ENTER",KEY_ENTER},{"ESCAPE",KEY_ESCAPE},{"ESC",KEY_ESCAPE},{"TAB",KEY_TAB},{"BACKSPACE",KEY_BACKSPACE},
    {"UP",KEY_UP},{"DOWN",KEY_DOWN},{"LEFT",KEY_LEFT},{"RIGHT",KEY_RIGHT},{"SHIFT",KEY_LEFT_SHIFT},{"LEFT_SHIFT",KEY_LEFT_SHIFT},
    {"CTRL",KEY_LEFT_CONTROL},{"LEFT_CONTROL",KEY_LEFT_CONTROL},{"ALT",KEY_LEFT_ALT},{"LEFT_ALT",KEY_LEFT_ALT},
    {"F1",KEY_F1},{"F2",KEY_F2},{"F3",KEY_F3},{"F4",KEY_F4},{"F5",KEY_F5},{"F6",KEY_F6},{"F7",KEY_F7},{"F8",KEY_F8},
    {"F9",KEY_F9},{"F10",KEY_F10},{"F11",KEY_F11},{"F12",KEY_F12},
    {"0",KEY_ZERO},{"1",KEY_ONE},{"2",KEY_TWO},{"3",KEY_THREE},{"4",KEY_FOUR},{"5",KEY_FIVE},{"6",KEY_SIX},{"7",KEY_SEVEN},{"8",KEY_EIGHT},{"9",KEY_NINE},
};
static int dbg_key_code(const char* name) {
    char up[24]; int n = 0;
    for (; name[n] && n < 23; n++) up[n] = (char)((name[n] >= 'a' && name[n] <= 'z') ? name[n] - 32 : name[n]);
    up[n] = 0;
    if (n == 1 && up[0] >= 'A' && up[0] <= 'Z') return KEY_A + (up[0] - 'A');
    for (size_t k = 0; k < sizeof DBG_KEY_NAMES / sizeof DBG_KEY_NAMES[0]; k++) if (!strcmp(up, DBG_KEY_NAMES[k].name)) return DBG_KEY_NAMES[k].key;
    return -1;
}
static const char* dbg_key_name(int code) {
    static char one[2];
    if (code >= KEY_A && code <= KEY_Z) { one[0] = (char)('A' + code - KEY_A); one[1] = 0; return one; }
    for (size_t k = 0; k < sizeof DBG_KEY_NAMES / sizeof DBG_KEY_NAMES[0]; k++) if (DBG_KEY_NAMES[k].key == code) return DBG_KEY_NAMES[k].name;
    return "?";
}

/* ================================================================ semantic UI tree */
typedef struct { char id[80], text[96]; int type, size, text_w, text_room; Rectangle r; } DbgEl;
typedef struct { char text[80]; Rectangle r; int size; } DbgTx;
#define DBG_EL_MAX 256
#define DBG_TX_MAX 2048
static DbgEl dbg_el[DBG_EL_MAX]; static int dbg_el_n;
static DbgTx dbg_tx[DBG_TX_MAX]; static int dbg_tx_n, dbg_tx_dropped;
static char dbg_screen_now[32];
static const char* DBG_TYPE_NAMES[] = { "button", "row", "toggle", "slider", "tab", "checkbox", "track" };
static const char* DBG_STATE_NAMES[] = { "menu", "countdown", "playing", "paused", "debrief", "killcam", "replay" };

static const char* dbg_screen(void) {
    if (g_controls) return g_controls == CONTROLS_PREFLIGHT ? "preflight" : "controls";
    switch (g_state) {
    case ST_MENU: return g_menu_page == 1 ? "briefing" : g_menu_page == 2 ? "settings" : g_menu_page == 3 ? "spectate_briefing" : "main_menu";
    case ST_COUNTDOWN: case ST_PLAYING: return g_spectate ? "spectate" : "cockpit";
    case ST_PAUSED: return "pause";
    case ST_DEBRIEF: return "debrief";
    case ST_KILLCAM: return "killcam";
    case ST_REPLAY: return "replay";
    }
    return "unknown";
}

/* "TACTICAL RADIO ON" -> tactical_radio, "LAUNCH SORTIE  [SPACE / ENTER]" -> launch_sortie, "MASTER  70%" -> master */
static void dbg_slug(const char* label, char* out, size_t cap) {
    char cut[96]; snprintf(cut, sizeof cut, "%s", label ? label : "");
    char* p = strstr(cut, "  "); if (p) *p = 0;
    p = strchr(cut, '['); if (p) *p = 0;
    size_t n = 0; int gap = 0;
    for (const char* c = cut; *c && n + 2 < cap; c++) {
        char ch = *c;
        if (ch >= 'A' && ch <= 'Z') ch = (char)(ch + 32);
        if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) { if (gap && n) out[n++] = '_'; out[n++] = ch; gap = 0; }
        else gap = 1;
    }
    out[n] = 0;
    for (;;) {                                         /* a toggle's state is not part of its name */
        size_t l = strlen(out);
        if (l > 3 && !strcmp(out + l - 3, "_on")) out[l - 3] = 0;
        else if (l > 4 && !strcmp(out + l - 4, "_off")) out[l - 4] = 0;
        else break;
    }
    if (!out[0]) snprintf(out, cap, "unnamed");
}

static void dbg_ui_add(const char* id_tail, const char* text, int type, Rectangle r, int size, int text_room) {
    if (dbg_el_n >= DBG_EL_MAX) return;
    DbgEl* e = &dbg_el[dbg_el_n];
    char id[80]; snprintf(id, sizeof id, "%s.%s", dbg_screen_now, id_tail);
    int dup = 1; size_t l = strlen(id);
    for (int k = 0; k < dbg_el_n; k++) {                /* a repeated label gets _2, _3 ... */
        const char* other = dbg_el[k].id;
        if (strncmp(other, id, l)) continue;
        if (!other[l]) dup++;
        else if (other[l] == '_' && other[l + 1] >= '0' && other[l + 1] <= '9' && strspn(other + l + 1, "0123456789") == strlen(other + l + 1)) dup++;
    }
    if (dup > 1) snprintf(e->id, sizeof e->id, "%s_%d", id, dup); else snprintf(e->id, sizeof e->id, "%s", id);
    snprintf(e->text, sizeof e->text, "%s", text ? text : "");
    e->type = type; e->r = r; e->size = size; e->text_room = text_room;
    e->text_w = text && text[0] && size > 0 ? MeasureText(text, size) : 0;
    dbg_el_n++;
}
static void dbg_ui(const char* label, int type, Rectangle r, int size, int text_x, int text_room) {
    (void)text_x;
    if (!dbg_ctl) return;                              /* recorded only under the control protocol */
    char slug[64]; dbg_slug(label, slug, sizeof slug);
    dbg_ui_add(slug, label, type, r, size, text_room);
}
static void dbg_text(const char* t, int x, int y, int size) {
    if (!dbg_ctl || !t || !t[0]) return;
    if (dbg_tx_n >= DBG_TX_MAX) { dbg_tx_dropped++; return; }
    DbgTx* d = &dbg_tx[dbg_tx_n++];
    snprintf(d->text, sizeof d->text, "%s", t);
    d->r = (Rectangle){ (float)x, (float)y, (float)MeasureText(t, size), (float)size }; d->size = size;
}
static void dbg_frame_begin(void) {
    if (!dbg_ctl) return;
    dbg_el_n = 0; dbg_tx_n = 0; dbg_tx_dropped = 0;
    snprintf(dbg_screen_now, sizeof dbg_screen_now, "%s", dbg_screen());
    if (g_state == ST_REPLAY && !g_controls) {         /* the replay bar is laid out by replay_ui(), not by the helpers */
        ReplayUI u = replay_ui();
        for (int v = 0; v < RV_COUNT; v++) { char t[40]; dbg_slug(REPLAY_VIEWS[v], t, sizeof t); char id[48]; snprintf(id, sizeof id, "tab.%s", t); dbg_ui_add(id, REPLAY_VIEWS[v], DBG_TAB, u.tab[v], 0, -1); }
        dbg_ui_add("play", "PLAY / PAUSE", DBG_BUTTON, u.play, 0, -1);
        for (int k = 0; k < 3; k++) { char id[24]; snprintf(id, sizeof id, "speed_%dx", 1 << k); dbg_ui_add(id, id + 6, DBG_BUTTON, u.speed[k], 0, -1); }
        dbg_ui_add("hide_hud", "HIDE HUD", DBG_BUTTON, u.hud, 0, -1);
        dbg_ui_add("rematch", "REMATCH", DBG_BUTTON, u.rematch, 0, -1);
        dbg_ui_add("back", "BACK", DBG_BUTTON, u.back, 0, -1);
        dbg_ui_add("track", "SCRUBBER", DBG_TRACK, u.track, 0, -1);
    }
}
static const DbgEl* dbg_find_el(const char* id) {
    for (int k = 0; k < dbg_el_n; k++) if (!strcmp(dbg_el[k].id, id)) return &dbg_el[k];
    for (int k = 0; k < dbg_el_n; k++) { const char* dot = strchr(dbg_el[k].id, '.'); if (dot && !strcmp(dot + 1, id)) return &dbg_el[k]; }
    return NULL;
}

typedef struct { char kind[24], element[80], detail[200]; double px; int severe; } DbgIssue;
#define DBG_ISSUE_MAX 64
static DbgIssue dbg_issue[DBG_ISSUE_MAX]; static int dbg_issue_n;
static void dbg_issue_add(int severe, const char* kind, const char* element, double px, const char* fmt, ...) {
    if (dbg_issue_n >= DBG_ISSUE_MAX) return;
    DbgIssue* i = &dbg_issue[dbg_issue_n++];
    snprintf(i->kind, sizeof i->kind, "%s", kind); snprintf(i->element, sizeof i->element, "%s", element ? element : "");
    va_list a; va_start(a, fmt); vsnprintf(i->detail, sizeof i->detail, fmt, a); va_end(a);
    i->px = px; i->severe = severe;
}
static float dbg_overlap_area(Rectangle a, Rectangle b) {
    float w = fminf(a.x + a.width, b.x + b.width) - fmaxf(a.x, b.x), h = fminf(a.y + a.height, b.y + b.height) - fmaxf(a.y, b.y);
    return w > 0 && h > 0 ? w * h : 0;
}
/* widget problems are errors; text problems are warnings (HUD labels may sit near an edge on purpose) */
static void dbg_check_ui(int with_warnings) {
    int W = GetScreenWidth(), H = GetScreenHeight();
    for (int k = 0; k < dbg_el_n; k++) {
        const DbgEl* e = &dbg_el[k];
        float out = fmaxf(fmaxf(-e->r.x, -e->r.y), fmaxf(e->r.x + e->r.width - W, e->r.y + e->r.height - H));
        if (out > 0.5f) dbg_issue_add(1, "offscreen", e->id, out, "%.0f px outside the %dx%d window", out, W, H);
        if (e->text_room > 0 && e->text_w > e->text_room) dbg_issue_add(1, "text_overflow", e->id, e->text_w - e->text_room, "label \"%s\" is %d px wide, room for %d", e->text, e->text_w, e->text_room);
        for (int m = k + 1; m < dbg_el_n; m++) {
            float a = dbg_overlap_area(e->r, dbg_el[m].r);
            if (a > 4.0f) dbg_issue_add(1, "overlap", e->id, a, "overlaps %s by %.0f px^2", dbg_el[m].id, a);
        }
    }
    if (!with_warnings) return;
    for (int k = 0; k < dbg_tx_n; k++) {
        const DbgTx* t = &dbg_tx[k];
        float out = fmaxf(fmaxf(-t->r.x, -t->r.y), fmaxf(t->r.x + t->r.width - W, t->r.y + t->r.height - H));
        if (out > 0.5f) dbg_issue_add(0, "text_clipped", t->text, out, "\"%s\" runs %.0f px off screen", t->text, out);
        for (int m = k + 1; m < dbg_tx_n; m++) {
            const DbgTx* u = &dbg_tx[m];
            if (!strcmp(t->text, u->text)) continue;
            float a = dbg_overlap_area(t->r, u->r), small = fminf(t->r.width * t->r.height, u->r.width * u->r.height);
            if (small > 0 && a > 0.35f * small) dbg_issue_add(0, "text_overlap", t->text, a, "\"%s\" overlaps \"%s\" (%.0f%% of the smaller)", t->text, u->text, 100.0f * a / small);
        }
    }
}

/* ================================================================ state checks */
static int dbg_finite3(Vec3 v) { return isfinite(v.x) && isfinite(v.y) && isfinite(v.z); }
static void dbg_check_state(void) {
    if (g_state < ST_MENU || g_state > ST_REPLAY) dbg_issue_add(1, "state", "g_state", 0, "state %d out of range", g_state);
    if (g_mode < 0 || g_mode >= MODE_COUNT) dbg_issue_add(1, "state", "g_mode", 0, "mode %d out of range", g_mode);
    if (!isfinite(g_match_t) || g_match_t < 0) dbg_issue_add(1, "state", "g_match_t", 0, "match clock %g", g_match_t);
    if (g_state == ST_PLAYING && g_count > 0) dbg_issue_add(1, "state", "g_count", g_count, "playing with %.2f s of countdown left", g_count);
    if (g_state == ST_REPLAY && (replay.count <= 0 || replay.cursor < 0 || replay.cursor > replay_end() + 1)) dbg_issue_add(1, "state", "replay.cursor", replay.cursor, "replay cursor %.1f outside 0..%.1f", replay.cursor, replay_end());
    if (g_state == ST_DEBRIEF && !g_result) dbg_issue_add(1, "state", "g_result", 0, "debrief without a result");
    if (env.n_jets < 2 || env.n_jets > VIPER_MAX_JETS) dbg_issue_add(1, "state", "env.n_jets", env.n_jets, "%d jets", env.n_jets);
}
static void dbg_check_physics(void) {
    for (int i = 0; i < env.n_jets; i++) {
        const JetState* j = &env.jets[i];
        char who[24]; snprintf(who, sizeof who, "jets[%d]", i);
        if (!dbg_finite3(j->rb.pos) || !dbg_finite3(j->rb.vel) || !isfinite(j->rb.q.w) || !isfinite(j->health))
            dbg_issue_add(1, "non_finite", who, 0, "%s pos (%g %g %g) vel (%g %g %g) health %g", g_callsign[i], j->rb.pos.x, j->rb.pos.y, j->rb.pos.z, j->rb.vel.x, j->rb.vel.y, j->rb.vel.z, j->health);
    }
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (env.missiles[m].active && (!dbg_finite3(env.missiles[m].pos) || !dbg_finite3(env.missiles[m].vel))) {
        char who[24]; snprintf(who, sizeof who, "missiles[%d]", m);
        dbg_issue_add(1, "non_finite", who, 0, "missile position or velocity is not finite");
    }
    if (g_state == ST_REPLAY && replay.view == RV_HOLOGRAM) return;   /* the hologram projects itself; replay.cam is unused */
    Camera3D c = g_state == ST_REPLAY ? replay.cam : g_cam;
    if (!isfinite(c.position.x) || !isfinite(c.position.y) || !isfinite(c.position.z) || !isfinite(c.target.x) || !isfinite(c.target.y) || !isfinite(c.target.z))
        dbg_issue_add(1, "non_finite", "camera", 0, "camera position (%g %g %g) target (%g %g %g)", c.position.x, c.position.y, c.position.z, c.target.x, c.target.y, c.target.z);
    if (!(c.fovy > 1.0f && c.fovy < 179.0f)) dbg_issue_add(1, "camera", "camera.fovy", c.fovy, "field of view %g", c.fovy);
}

/* ================================================================ fingerprints of the simulation */
#define DBG_PROBE_MAX 400
#define DBG_JET_FIELDS 16
#define DBG_MSL_FIELDS 7
#define DBG_GLOBAL_FIELDS 9
typedef struct { int n; float v[DBG_PROBE_MAX]; } DbgProbe;
static const char* DBG_JET_FIELD_NAMES[DBG_JET_FIELDS] = { "pos.x","pos.y","pos.z","vel.x","vel.y","vel.z","q.w","q.x","q.y","q.z","health","nz","alive","gun_rounds","n_aim9","brain_memory" };
static const char* DBG_MSL_FIELD_NAMES[DBG_MSL_FIELDS] = { "active","pos.x","pos.y","pos.z","vel.x","vel.y","vel.z" };
static const char* DBG_GLOBAL_FIELD_NAMES[DBG_GLOBAL_FIELDS] = { "state","match_t","countdown","wave","result","throttle","aim.x","aim.y","aim.z" };
static void dbg_probe(DbgProbe* p) {
    int n = 0;
    for (int i = 0; i < env.n_jets && i < VIPER_MAX_JETS; i++) {
        const JetState* j = &env.jets[i];
        float memory = 0;                              /* the recurrent state: a different model shows here even when it flies the same */
        for (int k = 0; k < VNN_MAX_H; k++) memory += gp.brain.h[i][k] * gp.brain.h[i][k];
        float f[DBG_JET_FIELDS] = { j->rb.pos.x, j->rb.pos.y, j->rb.pos.z, j->rb.vel.x, j->rb.vel.y, j->rb.vel.z, j->rb.q.w, j->rb.q.x, j->rb.q.y, j->rb.q.z,
                                    j->health, j->nz, (float)j->alive, (float)j->gun_rounds, (float)j->n_aim9, memory };
        memcpy(p->v + n, f, sizeof f); n += DBG_JET_FIELDS;
    }
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* s = &env.missiles[m];
        float f[DBG_MSL_FIELDS] = { 0 };
        if (s->active) { f[0] = 1; f[1] = s->pos.x; f[2] = s->pos.y; f[3] = s->pos.z; f[4] = s->vel.x; f[5] = s->vel.y; f[6] = s->vel.z; }
        memcpy(p->v + n, f, sizeof f); n += DBG_MSL_FIELDS;
    }
    float g[DBG_GLOBAL_FIELDS] = { (float)g_state, g_match_t, g_count, (float)g_wave, g_result ? 1.0f : 0.0f, env.player_aim.throttle,
                                   env.player_aim.aim.x, env.player_aim.aim.y, env.player_aim.aim.z };
    memcpy(p->v + n, g, sizeof g); n += DBG_GLOBAL_FIELDS;
    p->n = n;
}
static uint32_t dbg_hash_probe(const DbgProbe* p) {
    uint32_t h = 2166136261u;
    const unsigned char* b = (const unsigned char*)p->v;
    for (size_t k = 0; k < (size_t)p->n * sizeof(float); k++) { h ^= b[k]; h *= 16777619u; }
    return h;
}
static void dbg_probe_field(int index, int n_jets, char* out, size_t cap) {
    int jets = n_jets * DBG_JET_FIELDS, msl = VIPER_MAX_MISSILES * DBG_MSL_FIELDS;
    if (index < jets) snprintf(out, cap, "jets[%d].%s", index / DBG_JET_FIELDS, DBG_JET_FIELD_NAMES[index % DBG_JET_FIELDS]);
    else if (index < jets + msl) snprintf(out, cap, "missiles[%d].%s", (index - jets) / DBG_MSL_FIELDS, DBG_MSL_FIELD_NAMES[(index - jets) % DBG_MSL_FIELDS]);
    else if (index - jets - msl < DBG_GLOBAL_FIELDS) snprintf(out, cap, "game.%s", DBG_GLOBAL_FIELD_NAMES[index - jets - msl]);
    else snprintf(out, cap, "field[%d]", index);
}

/* ================================================================ timeline: inputs, snapshots, hashes */
typedef struct { unsigned char keys[DBG_KEYS / 8]; unsigned char btn, test_button; Vector2 delta, point; float wheel; } DbgInput;
typedef struct { long tick; char line[160]; } DbgEvent;
typedef struct { long tick; unsigned terrain_gen; unsigned char* blob; } DbgSnap;
typedef struct { unsigned gen; float* hm; } DbgTerrain;
#define DBG_SNAP_EVERY 60
#define DBG_SNAP_RING 48
#define DBG_CKPT_EVERY 30
#define DBG_EVENTS 512
static long dbg_tick;
static DbgInput* dbg_inputs; static long dbg_inputs_cap;
static uint32_t* dbg_hashes; static long dbg_hashes_cap;
static DbgProbe* dbg_ckpt; static long dbg_ckpt_cap;          /* probe every DBG_CKPT_EVERY ticks, index tick / EVERY */
static DbgEvent dbg_events[DBG_EVENTS]; static int dbg_event_n;
static DbgSnap dbg_base, dbg_ring[DBG_SNAP_RING];
static DbgTerrain dbg_terrain[6];
static char** dbg_log; static int dbg_log_n, dbg_log_cap;   /* commands since the last load: the repro */
static int dbg_n_jets_at_load;
static int dbg_replaying;                                    /* re-simulating recorded ticks after a rewind */
static long dbg_diverged_at; static char dbg_diverged_detail[600]; static int dbg_diverged_fields;

typedef struct { void* p; size_t n; } DbgRegion;
#define DR(x) { (void*)&(x), sizeof(x) }
static const DbgRegion DBG_REGIONS[] = {
    DR(env), DR(gp), DR(mc), DR(mc_serial), DR(mc_serial_next), DR(seed), DR(g_callsign), DR(g_livery), DR(wrecks), DR(wreck_next),
    DR(g_state), DR(g_mode), DR(g_diff), DR(g_spectate), DR(g_spec_red_script), DR(g_menu_page), DR(g_tele), DR(g_tele_user_override),
    DR(g_spec_cam), DR(g_zoom), DR(g_player_cam), DR(g_rack_ir), DR(g_rack_radar), DR(g_rack_gun), DR(g_seeker_state), DR(g_seeker_target),
    DR(g_seeker_weapon), DR(g_seeker_dwell), DR(g_hit_until), DR(g_hit_flash), DR(g_hit_serial), DR(g_count), DR(g_match_t), DR(g_end_t),
    DR(g_result), DR(g_cause), DR(g_shots), DR(g_hits), DR(g_msl_fired), DR(g_splashes), DR(g_rank), DR(g_new_best), DR(g_peak_g),
    DR(g_gun_fired_t), DR(g_gun_t), DR(g_closest_merge), DR(aftermath_t), DR(aftermath_valid), DR(aftermath_wreck), DR(g_wave),
    DR(g_wave_wait), DR(g_banner), DR(g_banner_sub), DR(g_banner_t), DR(g_banner_life), DR(g_force_kill), DR(g_impact),
    DR(g_weapon_sel), DR(recenter_t), DR(prev_pitch_ovr), DR(prev_free), DR(g_mouse_smooth), DR(g_sens), DR(g_invert), DR(g_fov),
    DR(g_controls), DR(g_controls_fresh), DR(g_controls_resume), DR(g_brief_seen),
    /* the camera is simulation state: player_input turns mouse motion into aim along the camera's axes */
    DR(g_cam), DR(cam_dir), DR(cam_upv), DR(cam_roll), DR(orbit_y), DR(orbit_p), DR(orbit_d), DR(g_cur_fov), DR(menu_cine_t),
    DR(camera_shake_level), DR(camera_shake_phase), DR(previous_ab), DR(previous_gun_rounds), DR(shock_was),
    DR(g_inside_jet), DR(g_lingering), DR(g_cloud_density), DR(fx_time), DR(g_boom_age), DR(g_boom_pos),
    DR(replay.count), DR(replay.missile_count), DR(replay.decision_count), DR(replay.merge_frame), DR(replay.launches), DR(replay.next),
    DR(replay.closest), DR(replay.peak_g), DR(replay.serial), DR(replay.serial_next), DR(replay.last_age), DR(replay.was_active),
    DR(replay.name), DR(replay.team), DR(replay_env_saved), DR(g_launches), DR(g_envelope_faults), DR(g_longest_ir),
};
static size_t dbg_blob_size(void) { size_t s = 0; for (size_t k = 0; k < sizeof DBG_REGIONS / sizeof DBG_REGIONS[0]; k++) s += DBG_REGIONS[k].n; return s; }

static void dbg_terrain_keep(void) {                   /* keep a copy of each generated terrain a snapshot refers to */
    for (int k = 0; k < 6; k++) if (dbg_terrain[k].hm && dbg_terrain[k].gen == g_terrain_gen) return;
    int slot = 0;
    for (int k = 0; k < 6; k++) if (!dbg_terrain[k].hm || dbg_terrain[k].gen < dbg_terrain[slot].gen) { slot = k; if (!dbg_terrain[k].hm) break; }
    if (!dbg_terrain[slot].hm) dbg_terrain[slot].hm = malloc(sizeof showcase_hm);
    memcpy(dbg_terrain[slot].hm, showcase_hm, sizeof showcase_hm); dbg_terrain[slot].gen = g_terrain_gen;
}
static void dbg_snap_take(DbgSnap* s) {
    if (!s->blob) s->blob = malloc(dbg_blob_size());
    unsigned char* b = s->blob;
    for (size_t k = 0; k < sizeof DBG_REGIONS / sizeof DBG_REGIONS[0]; k++) { memcpy(b, DBG_REGIONS[k].p, DBG_REGIONS[k].n); b += DBG_REGIONS[k].n; }
    s->tick = dbg_tick; s->terrain_gen = g_terrain_gen;
    dbg_terrain_keep();
}
static int dbg_snap_restore(const DbgSnap* s) {
    if (!s->blob || s->tick < 0) return 0;
    if (s->terrain_gen != g_terrain_gen) {
        int found = 0;
        for (int k = 0; k < 6; k++) if (dbg_terrain[k].hm && dbg_terrain[k].gen == s->terrain_gen) { memcpy(showcase_hm, dbg_terrain[k].hm, sizeof showcase_hm); found = 1; }
        if (!found) return 0;
        g_terrain_gen = s->terrain_gen;
    }
    const unsigned char* b = s->blob;
    for (size_t k = 0; k < sizeof DBG_REGIONS / sizeof DBG_REGIONS[0]; k++) { memcpy(DBG_REGIONS[k].p, b, DBG_REGIONS[k].n); b += DBG_REGIONS[k].n; }
    dbg_tick = s->tick;
    terrain_dirty = 1; fx_reset(); clear_trails(); missile_interp_reset(); memset(blasts, 0, sizeof blasts); snapshot_prev();
    return 1;
}
static void* dbg_grow(void* p, long* cap, long need, size_t elem) {
    if (need < *cap) return p;
    long c = *cap ? *cap : 4096;
    while (c <= need) c *= 2;
    p = realloc(p, (size_t)c * elem); memset((char*)p + (size_t)*cap * elem, 0, (size_t)(c - *cap) * elem);
    *cap = c; return p;
}
static void dbg_log_add(const char* line) {
    if (dbg_replaying) return;
    if (dbg_log_n == dbg_log_cap) { dbg_log_cap = dbg_log_cap ? dbg_log_cap * 2 : 256; dbg_log = realloc(dbg_log, (size_t)dbg_log_cap * sizeof *dbg_log); }
    size_t l = strlen(line); dbg_log[dbg_log_n] = malloc(l + 1); memcpy(dbg_log[dbg_log_n++], line, l + 1);
}
static void dbg_log_clear(void) { for (int k = 0; k < dbg_log_n; k++) free(dbg_log[k]); dbg_log_n = 0; }
static void dbg_timeline_reset(const char* load_line) {
    dbg_tick = 0; dbg_event_n = 0; dbg_diverged_at = -1;
    for (int k = 0; k < DBG_SNAP_RING; k++) dbg_ring[k].tick = -1;
    dbg_n_jets_at_load = env.n_jets;
    dbg_snap_take(&dbg_base);
    DbgProbe p; dbg_probe(&p);
    dbg_ckpt = dbg_grow(dbg_ckpt, &dbg_ckpt_cap, 0, sizeof *dbg_ckpt); dbg_ckpt[0] = p;
    dbg_hashes = dbg_grow(dbg_hashes, &dbg_hashes_cap, 0, sizeof *dbg_hashes); dbg_hashes[0] = dbg_hash_probe(&p);
    dbg_log_clear(); dbg_log_add(load_line);
}

/* ================================================================ performance */
#define DBG_PERF_N 240
static float dbg_sim_ms[DBG_PERF_N], dbg_render_ms[DBG_PERF_N]; static long dbg_perf_n;
static void dbg_perf_stats(const float* a, long n, double* avg, double* p95, double* worst) {
    float s[DBG_PERF_N]; double t = 0; *worst = 0;
    for (long k = 0; k < n; k++) { s[k] = a[k]; t += a[k]; if (a[k] > *worst) *worst = a[k]; }
    *avg = n ? t / n : 0;
    for (long i = 1; i < n; i++) { float v = s[i]; long j = i - 1; while (j >= 0 && s[j] > v) { s[j + 1] = s[j]; j--; } s[j + 1] = v; }
    *p95 = n ? s[(long)(0.95 * (n - 1))] : 0;
}

/* ================================================================ one tick */
/* fingerprints a script brings with it (lines "#hashes" / "#probe"), checked tick by tick while it runs */
static uint32_t* dbg_expect_hash; static long dbg_expect_n;
static DbgProbe* dbg_expect_probe; static long* dbg_expect_probe_tick; static long dbg_expect_probe_n;
static long dbg_regression_tick = -1; static char dbg_regression[700]; static int dbg_regression_fields;
static void dbg_expect_clear(void) { dbg_expect_n = 0; dbg_expect_probe_n = 0; dbg_regression_tick = -1; dbg_regression[0] = 0; dbg_regression_fields = 0; }
static void dbg_expect_check(void);

static void dbg_input_apply(const DbgInput* in, const DbgInput* prev) {
    for (int k = 0; k < DBG_KEYS; k++) { dbg_key_now[k] = (in->keys[k >> 3] >> (k & 7)) & 1; dbg_key_was[k] = prev ? (prev->keys[k >> 3] >> (k & 7)) & 1 : 0; }
    for (int b = 0; b < 3; b++) { dbg_btn_now[b] = (in->btn >> b) & 1; dbg_btn_was[b] = prev ? (prev->btn >> b) & 1 : 0; }
    dbg_delta_now = in->delta; dbg_wheel_now = in->wheel;
    g_test_mouse = 1; g_test_point = in->point; g_test_button = in->test_button;
}
static int dbg_dispatch(const char* line);
static int dbg_tick_run(int render_frame) {
    DbgInput in = { 0 };
    if (dbg_replaying) {
        for (int k = 0; k < dbg_event_n; k++) if (dbg_events[k].tick == dbg_tick) { int q = dbg_quiet; dbg_quiet = 1; dbg_dispatch(dbg_events[k].line); dbg_quiet = q; }
        in = dbg_inputs[dbg_tick];
    } else {
        for (int k = 0; k < DBG_KEYS; k++) if (dbg_key_ticks[k] > 0) in.keys[k >> 3] |= (unsigned char)(1u << (k & 7));
        for (int b = 0; b < 3; b++) if (dbg_btn_ticks[b] > 0) in.btn |= (unsigned char)(1u << b);
        if (dbg_delta_ticks > 0) in.delta = dbg_delta;
        in.wheel = dbg_wheel;
        in.point = dbg_click_phase ? dbg_click_at : g_test_point;
        in.test_button = (unsigned char)(dbg_click_phase == 1 ? 1 : dbg_click_phase == 2 ? 3 : 0);
        dbg_inputs = dbg_grow(dbg_inputs, &dbg_inputs_cap, dbg_tick + 1, sizeof *dbg_inputs);
        dbg_inputs[dbg_tick] = in;
    }
    dbg_input_apply(&in, dbg_tick > 0 ? &dbg_inputs[dbg_tick - 1] : NULL);
    double t0 = GetTime();
    viewer_frame_input(dbg_dt);
    step_state(dbg_dt);
    frame_advance(dbg_dt);
    double t1 = GetTime();
    if (render_frame) render();
    double t2 = GetTime();
    if (!dbg_replaying && render_frame) {              /* live, rendered ticks only: replays and skipped frames would skew it */
        dbg_sim_ms[dbg_perf_n % DBG_PERF_N] = (float)((t1 - t0) * 1000.0);
        dbg_render_ms[dbg_perf_n % DBG_PERF_N] = (float)((t2 - t1) * 1000.0);
        dbg_perf_n++;
    }
    if (!dbg_replaying) {
        for (int k = 0; k < DBG_KEYS; k++) if (dbg_key_ticks[k] > 0) dbg_key_ticks[k]--;
        for (int b = 0; b < 3; b++) if (dbg_btn_ticks[b] > 0) dbg_btn_ticks[b]--;
        if (dbg_delta_ticks > 0) dbg_delta_ticks--;
        dbg_wheel = 0;
        if (dbg_click_phase == 1) dbg_click_phase = 2; else if (dbg_click_phase == 2) { dbg_click_phase = 0; g_test_point = dbg_click_at; }
    }
    g_test_button = 0;
    dbg_tick++;
    DbgProbe p; dbg_probe(&p);
    uint32_t h = dbg_hash_probe(&p);
    if (dbg_replaying) {                               /* compare the re-run with what this tick did the first time */
        if (dbg_diverged_at < 0 && dbg_tick < dbg_hashes_cap && dbg_hashes[dbg_tick] != h) {
            dbg_diverged_at = dbg_tick; snprintf(dbg_diverged_detail, sizeof dbg_diverged_detail, "fingerprint %08x, first run %08x", h, dbg_hashes[dbg_tick]);
        }
        if (dbg_diverged_at >= 0 && dbg_tick % DBG_CKPT_EVERY == 0 && !dbg_diverged_fields) {
            dbg_diverged_fields = 1;
            const DbgProbe* e = &dbg_ckpt[dbg_tick / DBG_CKPT_EVERY]; size_t l = strlen(dbg_diverged_detail); int shown = 0;
            for (int k = 0; k < p.n && k < e->n && shown < 6; k++) if (memcmp(&p.v[k], &e->v[k], sizeof(float))) {
                char f[48]; dbg_probe_field(k, env.n_jets, f, sizeof f);
                l += snprintf(dbg_diverged_detail + l, sizeof dbg_diverged_detail - l, "; at tick %ld %s=%.9g (first run %.9g)", dbg_tick, f, p.v[k], e->v[k]); shown++;
                if (l >= sizeof dbg_diverged_detail) break;
            }
        }
    }
    /* a re-run keeps the first run's fingerprints: they are the reference every later check compares against */
    if (!dbg_replaying) {
        dbg_hashes = dbg_grow(dbg_hashes, &dbg_hashes_cap, dbg_tick + 1, sizeof *dbg_hashes);
        dbg_hashes[dbg_tick] = h;
    }
    if (!dbg_replaying && dbg_tick % DBG_CKPT_EVERY == 0) { dbg_ckpt = dbg_grow(dbg_ckpt, &dbg_ckpt_cap, dbg_tick / DBG_CKPT_EVERY + 1, sizeof *dbg_ckpt); dbg_ckpt[dbg_tick / DBG_CKPT_EVERY] = p; }
    if (dbg_tick % DBG_SNAP_EVERY == 0 && g_state != ST_REPLAY) dbg_snap_take(&dbg_ring[(dbg_tick / DBG_SNAP_EVERY) % DBG_SNAP_RING]);
    if (!dbg_replaying) dbg_expect_check();
    if (g_quit) { g_quit = 0; dbg_quit_requested = 1; }
    for (int k = 0; k < p.n; k++) if (!isfinite(p.v[k])) return k + 1;
    return 0;
}

/* ================================================================ repro expectations (lines "#hashes" / "#probe" in a script) */
static void dbg_expect_check(void) {
    if (!dbg_expect_n || dbg_tick >= dbg_expect_n) return;
    if (dbg_regression_tick < 0 && dbg_hashes[dbg_tick] != dbg_expect_hash[dbg_tick]) {
        dbg_regression_tick = dbg_tick;
        snprintf(dbg_regression, sizeof dbg_regression, "first divergent tick %ld (fingerprint %08x, recorded %08x)", dbg_tick, dbg_hashes[dbg_tick], dbg_expect_hash[dbg_tick]);
    }
    if (dbg_regression_tick >= 0 && !dbg_regression_fields)       /* field values from the first recorded checkpoint after it */
        for (long c = 0; c < dbg_expect_probe_n; c++) if (dbg_expect_probe_tick[c] == dbg_tick && dbg_tick % DBG_CKPT_EVERY == 0) {
            dbg_regression_fields = 1;
            const DbgProbe* e = &dbg_expect_probe[c]; const DbgProbe* a = &dbg_ckpt[dbg_tick / DBG_CKPT_EVERY];
            size_t l = strlen(dbg_regression); int shown = 0;
            for (int k = 0; k < a->n && k < e->n && shown < 8; k++) if (memcmp(&a->v[k], &e->v[k], sizeof(float))) {
                char f[48]; dbg_probe_field(k, env.n_jets, f, sizeof f);
                l += snprintf(dbg_regression + l, sizeof dbg_regression - l, "; tick %ld %s expected %.9g actual %.9g", dbg_tick, f, e->v[k], a->v[k]); shown++;
                if (l >= sizeof dbg_regression) break;
            }
        }
}

/* ================================================================ inspectors */
static const char* dbg_wpn_name(int w) { return w == VWPN_IR ? "AIM-9X" : w == VWPN_AAM ? "AIM-120" : w == VWPN_GUN ? "GUN" : "-"; }
static void dbg_inspect_ui(int with_texts) {
    jkey("ui"); jobj();
    JK_STR("screen", dbg_screen_now);
    jkey("resolution"); jarr(); jint(GetScreenWidth()); jint(GetScreenHeight()); jarr_end();
    jkey("elements"); jarr();
    int W = GetScreenWidth(), H = GetScreenHeight();
    for (int k = 0; k < dbg_el_n; k++) {
        const DbgEl* e = &dbg_el[k];
        int clipped = e->r.x < 0 || e->r.y < 0 || e->r.x + e->r.width > W || e->r.y + e->r.height > H;
        int visible = e->r.width > 0 && e->r.height > 0 && e->r.x < W && e->r.y < H && e->r.x + e->r.width > 0 && e->r.y + e->r.height > 0;
        jobj(); JK_STR("id", e->id); JK_STR("type", DBG_TYPE_NAMES[e->type]); JK_STR("text", e->text); jrect("bounds", e->r);
        JK_BOOL("visible", visible); JK_BOOL("interactive", 1); JK_BOOL("clipped", clipped);
        if (e->text_room > 0) { JK_INT("text_px", e->text_w); JK_INT("text_room_px", e->text_room); }
        jobj_end();
    }
    jarr_end();
    dbg_issue_n = 0; dbg_check_ui(1);
    jkey("errors"); jarr();
    for (int k = 0; k < dbg_issue_n; k++) if (dbg_issue[k].severe) { jobj(); JK_STR("type", dbg_issue[k].kind); JK_STR("element", dbg_issue[k].element); JK_NUM("px", dbg_issue[k].px); JK_STR("detail", dbg_issue[k].detail); jobj_end(); }
    jarr_end();
    jkey("warnings"); jarr();
    for (int k = 0; k < dbg_issue_n; k++) if (!dbg_issue[k].severe) { jobj(); JK_STR("type", dbg_issue[k].kind); JK_STR("text", dbg_issue[k].element); JK_STR("detail", dbg_issue[k].detail); jobj_end(); }
    jarr_end();
    JK_INT("text_count", dbg_tx_n);
    if (dbg_tx_dropped) JK_INT("texts_not_recorded", dbg_tx_dropped);
    if (with_texts) {
        jkey("texts"); jarr();
        for (int k = 0; k < dbg_tx_n; k++) { jobj(); JK_STR("text", dbg_tx[k].text); jrect("bounds", dbg_tx[k].r); JK_INT("size", dbg_tx[k].size); jobj_end(); }
        jarr_end();
    }
    jobj_end();
}
static const char* dbg_camera_mode(void) {
    if (g_state == ST_REPLAY) return REPLAY_VIEWS[replay.view];
    if (aftermath_valid && (g_state == ST_KILLCAM || g_state == ST_DEBRIEF)) return "wreck_orbit";
    if (g_state == ST_MENU) return "menu_cinematic";
    if (g_spectate) return g_lingering ? "spectate_wreck" : g_spec_cam >= env.n_jets ? "spectate_orbit" : "spectate_chase";
    if (mc.blend > .25f) return "missile_cam";
    if (dbg_key_down(KEY_C)) return "free_look";
    if (dbg_mouse_button_down(MOUSE_BUTTON_RIGHT)) return "padlock";
    return g_player_cam == 1 ? "cockpit_forward" : g_player_cam == 2 ? "cockpit" : "chase";
}
static void dbg_inspect_camera(void) {
    Camera3D c = g_state == ST_REPLAY ? replay.cam : g_cam;
    jkey("camera"); jobj();
    JK_STR("mode", dbg_camera_mode());
    jvec3("position", c.position.x, c.position.y, c.position.z); jvec3("target", c.target.x, c.target.y, c.target.z); jvec3("up", c.up.x, c.up.y, c.up.z);
    Vector3 f = Vector3Subtract(c.target, c.position); float len = Vector3Length(f);
    if (len > 0) jvec3("forward", f.x / len, f.y / len, f.z / len);
    JK_NUM("fov_deg", c.fovy); JK_STR("projection", c.projection == CAMERA_PERSPECTIVE ? "perspective" : "orthographic");
    jkey("clip_planes_m"); jarr(); jnum(2.0); jnum(120000.0); jarr_end();
    JK_STR("frame", "raylib Y-up; NED north=-z east=x down=-y");
    JK_NUM("shake", camera_shake_level); JK_INT("inside_jet", g_inside_jet); JK_BOOL("zoom", g_zoom); JK_NUM("cloud_density", g_cloud_density);
    jobj_end();
}
static void dbg_inspect_physics(void) {
    jkey("physics"); jobj();
    JK_NUM("dt", dbg_dt);
    jkey("jets"); jarr();
    for (int i = 0; i < env.n_jets; i++) {
        const JetState* j = &env.jets[i];
        jobj(); JK_INT("index", i); JK_STR("callsign", g_callsign[i]); JK_STR("team", j->team ? "red" : "blue"); JK_BOOL("alive", j->alive);
        JK_STR("pilot", i == 0 && !g_spectate ? "player" : gp.brainy[i] ? "neural" : "scripted");
        jvec3("pos_ned_m", j->rb.pos.x, j->rb.pos.y, j->rb.pos.z); jvec3("vel_ned_ms", j->rb.vel.x, j->rb.vel.y, j->rb.vel.z);
        jkey("q_body_to_ned"); jarr(); jnum(j->rb.q.w); jnum(j->rb.q.x); jnum(j->rb.q.y); jnum(j->rb.q.z); jarr_end();
        jvec3("omega_body_rads", j->rb.omega.x, j->rb.omega.y, j->rb.omega.z);
        JK_NUM("altitude_m", -j->rb.pos.z); JK_NUM("agl_m", j->agl); JK_NUM("speed_ms", j->V); JK_NUM("mach", j->mach);
        JK_NUM("nz_g", j->nz); JK_NUM("alpha_deg", j->alpha * RAD2DEG); JK_NUM("health", j->health); JK_NUM("afterburner", j->ab);
        jkey("stores"); jobj(); JK_INT("aim9x", j->n_aim9); JK_INT("aim120", j->n_amraam); JK_INT("gun_rounds", j->gun_rounds); JK_INT("countermeasures", j->cm_charges); jobj_end();
        JK_INT("target", j->target); JK_INT("crash_reason", j->crash_reason);
        jobj_end();
    }
    jarr_end();
    jkey("missiles"); jarr();
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* s = &env.missiles[m];
        if (!s->active) continue;
        jobj(); JK_INT("slot", m); JK_STR("type", s->type == MSL_AIM9X ? "AIM-9X" : s->type == MSL_AMRAAM ? "AIM-120" : s->type == MSL_BOMB ? "bomb" : "other");
        JK_INT("owner", s->owner); JK_INT("target", s->target); jvec3("pos_ned_m", s->pos.x, s->pos.y, s->pos.z); jvec3("vel_ned_ms", s->vel.x, s->vel.y, s->vel.z);
        JK_NUM("age_s", s->age);
        if (s->target >= 0 && s->target < env.n_jets) JK_NUM("range_to_target_m", v3len(v3sub(env.jets[s->target].rb.pos, s->pos)));
        jobj_end();
    }
    jarr_end();
    jkey("collisions"); jobj(); JK_INT("friendly_collisions", g_friendly_collisions); JK_NUM("closest_friendly_pass_m", g_min_friendly_sep < 1e29f ? g_min_friendly_sep : -1);
    JK_INT("launches", g_launches); JK_INT("launches_outside_envelope", g_envelope_faults); jobj_end();
    jobj_end();
}
static void dbg_inspect_neural(void) {
    jkey("neural"); jobj();
    JK_BOOL("loaded", nn != NULL); JK_STR("weights_source", g_pilot_source); JK_STR("decision_rate", "5 Hz");
    jkey("pilots"); jarr();
    for (int i = 0; i < env.n_jets; i++) {
        jobj(); JK_INT("jet", i); JK_STR("callsign", g_callsign[i]);
        JK_STR("pilot", i == 0 && !g_spectate ? "player" : gp.brainy[i] ? "neural" : "scripted"); JK_INT("latency_decisions", gp.latency[i]);
        if (gp.brainy[i] && nn && !gp.trace[i].hidden_count) JK_STR("trace", "not recorded behind the menu (the game traces the brain once a match starts)");
        else if (gp.brainy[i] && nn) {
            const ViperNetTrace* t = &gp.trace[i];
            double norm = 0; for (int k = 0; k < t->hidden_count; k++) norm += (double)gp.brain.h[i][k] * gp.brain.h[i][k];
            JK_INT("inferences", gp.brain.tick[i]); JK_INT("hidden_size", t->hidden_count); JK_NUM("memory_norm", sqrt(norm));
            const float* pr = t->probability + VIPER_N_TGT;
            jkey("decisions"); jobj();
            for (int k = 0; k < GRAPH_OUT; k++) { double v = 0; for (int q = GRAPH_DECISIONS[k].first; q <= GRAPH_DECISIONS[k].last; q++) v += pr[q]; if (GRAPH_DECISIONS[k].alternate >= 0) v += pr[GRAPH_DECISIONS[k].alternate]; JK_NUM(GRAPH_DECISIONS[k].label, v); }
            jobj_end();
        }
        int ref = gp.last[i][A_REF];
        JK_STR("steering_reference", ref >= 0 && ref < VIPER_N_REF ? REF_NAMES[ref] : "-");
        jkey("last_action"); jarr(); for (int b = 0; b < VIPER_ACT_BRANCHES; b++) jint(gp.last[i][b]); jarr_end();
        jobj_end();
    }
    jarr_end();
    jobj_end();
}
static void dbg_inspect_audio(void) {
    jkey("audio"); jobj();
    JK_BOOL("device_open", au_ready);
    if (!au_ready) JK_STR("note", "the control protocol runs without an audio device; the volume settings and queue are still live");
    JK_NUM("master", g_vol_master); JK_NUM("sfx", g_vol_sfx); JK_NUM("music", g_vol_music);
    jkey("loops"); jarr();
    for (int k = 0; k < SL_N; k++) { jobj(); JK_STR("name", SL_FILES[k]); JK_BOOL("loaded", au_loop_ok[k]); JK_BOOL("playing", au_ready && au_loop_ok[k] && IsMusicStreamPlaying(au_loop[k])); jobj_end(); }
    jarr_end();
    jkey("sounds_playing"); jarr();
    if (au_ready) for (int k = 0; k < SO_N; k++) { int n = 0; for (int v = 0; v < SO_VOICES; v++) n += au_ok[k] && IsSoundPlaying(au_voice[k][v]); if (n) { jobj(); JK_STR("name", SO_FILES[k]); JK_INT("voices", n); jobj_end(); } }
    jarr_end();
    JK_INT("queued_explosions", au_qn); JK_INT("seeker_tone", au_seeker_state);
    jobj_end();
}
static void dbg_inspect_input(void) {
    jkey("input"); jobj();
    jkey("keys_held"); jarr(); for (int k = 0; k < DBG_KEYS; k++) if (dbg_key_ticks[k] > 0 || dbg_key_now[k]) { jobj(); JK_STR("key", dbg_key_name(k)); JK_INT("ticks_left", dbg_key_ticks[k]); jobj_end(); } jarr_end();
    jkey("mouse"); jobj(); jkey("position"); jarr(); jnum(g_test_point.x); jnum(g_test_point.y); jarr_end();
    jkey("queued_delta"); jarr(); jnum(dbg_delta.x); jnum(dbg_delta.y); jarr_end(); JK_INT("delta_ticks", dbg_delta_ticks);
    JK_BOOL("left", dbg_btn_ticks[0] > 0); JK_BOOL("right", dbg_btn_ticks[1] > 0); JK_BOOL("middle", dbg_btn_ticks[2] > 0); jobj_end();
    jkey("flight"); jobj(); JK_NUM("throttle", env.player_aim.throttle); jvec3("aim_ned", env.player_aim.aim.x, env.player_aim.aim.y, env.player_aim.aim.z);
    JK_INT("pitch_override", env.player_aim.pitch_ovr); JK_INT("roll_override", env.player_aim.roll_ovr); JK_INT("yaw_override", env.player_aim.yaw_ovr);
    JK_BOOL("speedbrake", env.player_aim.speedbrake); JK_BOOL("gear", env.player_aim.gear); jobj_end();
    jkey("weapons"); jobj(); JK_STR("selected", dbg_wpn_name(g_weapon_sel)); JK_INT("seeker_state", g_seeker_state); JK_INT("seeker_target", g_seeker_target); JK_NUM("seeker_dwell_s", g_seeker_dwell); jobj_end();
    jobj_end();
}
static void dbg_inspect_animation(void) {
    jkey("animation"); jobj();
    JK_NUM("countdown_s", g_count);
    jkey("banner"); jobj(); JK_STR("text", g_banner); JK_STR("sub", g_banner_sub); JK_NUM("t", g_banner_t); JK_NUM("life", g_banner_life); JK_BOOL("showing", g_banner_t < g_banner_life); jobj_end();
    jkey("missile_cam"); jobj(); JK_BOOL("engaged", mc.engaged); JK_NUM("blend", mc.blend); JK_NUM("hold_s", mc.hold); JK_INT("slot", mc.slot); JK_INT("outcome", mc.outcome); jobj_end();
    jkey("kill_cam"); jobj(); JK_BOOL("active", aftermath_valid); JK_NUM("t", aftermath_t); JK_INT("wreck", aftermath_wreck); jobj_end();
    JK_NUM("impact_vignette", g_impact);
    jkey("replay"); jobj(); JK_INT("frames", replay.count); JK_NUM("cursor", replay.cursor); JK_BOOL("playing", replay.playing); JK_NUM("speed", replay.speed); JK_STR("view", REPLAY_VIEWS[replay.view]); jobj_end();
    JK_STR("note", "menu slide-ins are function-local and not exposed");
    jobj_end();
}
static void dbg_inspect_match(void) {
    jkey("match"); jobj();
    JK_STR("state", DBG_STATE_NAMES[g_state]); JK_STR("screen", dbg_screen()); JK_STR("mode", MODE_NAMES[g_mode]);
    JK_STR("difficulty", DIFF_NAMES[g_diff]); JK_BOOL("spectate", g_spectate); JK_INT("menu_page", g_menu_page); JK_INT("controls_sheet", g_controls);
    JK_INT("seed", seed); JK_NUM("match_time_s", g_match_t);
    jkey("result"); if (g_result) jstr(g_result); else jnull();
    JK_STR("cause", g_cause); JK_INT("wave", g_wave); JK_INT("splashes", g_splashes); JK_INT("shots", g_shots); JK_INT("hits", g_hits);
    JK_NUM("peak_g", g_peak_g); JK_INT("rank", g_rank);
    jkey("alive"); jobj(); JK_INT("blue", jets_alive(0)); JK_INT("red", jets_alive(1)); jobj_end();
    jkey("records"); jarr(); for (int m = 0; m < MODE_COUNT; m++) { jobj(); JK_STR("mode", MODE_NAMES[m]); JK_INT("best_rank", g_profile[m].rank); JK_NUM("best_time_s", g_profile[m].best_time); JK_INT("streak", g_profile[m].streak); JK_INT("best_streak", g_profile[m].best_streak); jobj_end(); } jarr_end();
    jobj_end();
}
static void dbg_inspect_renderer(void) {
    jkey("renderer"); jobj();
    jkey("window"); jarr(); jint(GetScreenWidth()); jint(GetScreenHeight()); jarr_end();
    jkey("hdr_targets"); jarr(); jint(fx_w); jint(fx_h); jarr_end();
    JK_BOOL("post_fx", fx_ready); JK_BOOL("bloom", bloom_on); JK_STR("lighting", PRESETS[preset_i].name);
    JK_INT("forest_instances", (int)forest_visible_count);
    JK_INT("detailed_forest_instances", (int)forest_detail_count);
    JK_INT("building_instances", (int)building_visible_count);
    JK_INT("bridge_segments", bridge_visible_count);
    JK_INT("pavement_texture_width", terrain_pavement_tex.width);
    jkey("shaders_valid"); jobj();
    JK_BOOL("terrain", IsShaderValid(terrain_shader)); JK_BOOL("unit", IsShaderValid(unit_shader)); JK_BOOL("blast", IsShaderValid(blast_shader));
    JK_BOOL("sky", IsShaderValid(sky_sh)); JK_BOOL("cloud", IsShaderValid(cloud_sh)); JK_BOOL("cloud_upsample", IsShaderValid(cloud_up_sh)); JK_BOOL("cloud_denoise", IsShaderValid(cloud_dn_sh));
    JK_BOOL("billboard", IsShaderValid(bb_sh)); JK_BOOL("bright_pass", IsShaderValid(bright_sh)); JK_BOOL("blur", IsShaderValid(blur_sh)); JK_BOOL("composite", IsShaderValid(comp_sh)); JK_BOOL("ribbon", IsShaderValid(ribbon_sh));
    jobj_end();
    JK_STR("draw_calls", "not measured: raylib does not expose a draw-call counter");
    JK_STR("note", "use render-report for a read-back of the last frame");
    jobj_end();
}
static void dbg_inspect_perf(void) {
    double a, p, w;
    long n = dbg_perf_n < DBG_PERF_N ? dbg_perf_n : DBG_PERF_N;
    jkey("performance"); jobj();
    JK_INT("ticks_measured", dbg_perf_n < DBG_PERF_N ? dbg_perf_n : DBG_PERF_N);
    dbg_perf_stats(dbg_sim_ms, n, &a, &p, &w); jkey("simulation_ms"); jobj(); JK_NUM("avg", a); JK_NUM("p95", p); JK_NUM("worst", w); jobj_end();
    dbg_perf_stats(dbg_render_ms, n, &a, &p, &w); jkey("render_cpu_ms"); jobj(); JK_NUM("avg", a); JK_NUM("p95", p); JK_NUM("worst", w); jobj_end();
    JK_STR("gpu", "not measured separately: render_cpu_ms includes the buffer swap, so it bounds GPU time from above");
    JK_INT("snapshot_bytes", (long long)dbg_blob_size());
    jobj_end();
}
static void dbg_inspect_timeline(void) {
    jkey("timeline"); jobj();
    JK_INT("tick", dbg_tick); JK_NUM("dt", dbg_dt); JK_INT("base_snapshot", dbg_base.tick);
    jkey("snapshots"); jarr(); jint(0); for (int k = 0; k < DBG_SNAP_RING; k++) if (dbg_ring[k].tick > 0) jint(dbg_ring[k].tick); jarr_end();
    JK_INT("snapshot_every_ticks", DBG_SNAP_EVERY); JK_INT("recorded_commands", dbg_log_n); JK_INT("setting_events", dbg_event_n);
    JK_INT("snapshot_bytes", (long long)dbg_blob_size());
    jobj_end();
}

/* ================================================================ render diagnostics */
static float dbg_half(unsigned short h) {
    unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023; float v;
    if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexpf((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
static Vec3 dbg_r2ned(Vector3 r) { return v3(-r.z, r.x, -r.y); }
static int dbg_terrain_blocks(Vector3 from, Vector3 to) {
    Vec3 a = dbg_r2ned(from), b = dbg_r2ned(to);
    for (int k = 1; k < 64; k++) {
        float t = k / 64.0f; Vec3 p = v3add(a, v3scale(v3sub(b, a), t));
        if (-p.z < viper_ground_height(&env.world, p.x, p.y) - 5.0f) return 1;
    }
    return 0;
}
static void dbg_render_report(int report_objects) {
    double t0 = GetTime(); render(); double ms = (GetTime() - t0) * 1000.0;
    int W = GetScreenWidth(), H = GetScreenHeight();
    jkey("render"); jobj();
    JK_NUM("frame_cpu_ms", ms);
    Image img = LoadImageFromScreen();
    if (img.data && img.format == PIXELFORMAT_UNCOMPRESSED_R8G8B8A8) {
        const unsigned char* px = img.data; long n = (long)img.width * img.height, hist[256] = { 0 }, over = 0, black = 0, top = 0, top_bright = 0;
        double sum = 0;
        for (long k = 0; k < n; k++) {
            int r = px[4 * k], g = px[4 * k + 1], b = px[4 * k + 2];
            int y = (int)(0.2126f * r + 0.7152f * g + 0.0722f * b + 0.5f); if (y > 255) y = 255;
            hist[y]++; sum += y;
            over += r >= 250 && g >= 250 && b >= 250; black += r <= 3 && g <= 3 && b <= 3;
            if (k / img.width < img.height / 3) { top++; top_bright += y > 235; }
        }
        long acc = 0; int p1 = -1, p50 = -1, p99 = -1;
        for (int y = 0; y < 256; y++) { acc += hist[y]; if (p1 < 0 && acc >= n / 100) p1 = y; if (p50 < 0 && acc >= n / 2) p50 = y; if (p99 < 0 && acc >= n - n / 100) p99 = y; }
        jkey("frame"); jobj();
        jkey("size"); jarr(); jint(img.width); jint(img.height); jarr_end();
        JK_NUM("mean_luminance", sum / n); JK_INT("luminance_p1", p1); JK_INT("luminance_p50", p50); JK_INT("luminance_p99", p99);
        JK_NUM("overexposed_pct", 100.0 * over / n); JK_NUM("black_pct", 100.0 * black / n); JK_NUM("top_third_above_235_pct", top ? 100.0 * top_bright / top : 0);
        jobj_end();
        if (sum / n < 2.0) dbg_issue_add(1, "black_frame", "frame", sum / n, "mean luminance %.2f", sum / n);
    } else { jkey("frame"); jnull(); }
    if (img.data) UnloadImage(img);
    if (fx_ready) {
        Image h = LoadImageFromTexture(scene_rt.texture);
        if (h.data && h.format == PIXELFORMAT_UNCOMPRESSED_R16G16B16A16) {
            const unsigned short* p = h.data; long n = (long)h.width * h.height, bad = 0, neg = 0; float peak = 0;
            for (long k = 0; k < n; k++) for (int c = 0; c < 3; c++) {
                unsigned short v = p[4 * k + c];
                if ((v & 0x7C00) == 0x7C00) { bad++; continue; }
                float f = dbg_half(v); if (f < -1e-4f) neg++; if (f > peak) peak = f;
            }
            jkey("hdr_scene"); jobj(); JK_INT("nan_or_inf_values", bad); JK_INT("negative_values", neg); JK_NUM("peak_value", peak); jobj_end();
            if (bad) dbg_issue_add(1, "hdr_nan", "scene_rt", (double)bad, "%ld NaN or Inf channel values in the HDR scene buffer", bad);
        }
        if (h.data) UnloadImage(h);
    }
    if (report_objects && g_state != ST_REPLAY) {
        Camera3D c = g_cam; Vector3 fwd = Vector3Normalize(Vector3Subtract(c.target, c.position));
        int listed = 0, on = 0, hidden = 0;
        jkey("objects"); jarr();
        for (int k = 0; k < env.n_jets + VIPER_MAX_MISSILES; k++) {
            int jet = k < env.n_jets; int m = k - env.n_jets;
            if (jet ? !env.jets[k].alive : !env.missiles[m].active) continue;
            Vector3 p = ned2r(jet ? env.jets[k].rb.pos : env.missiles[m].pos);
            Vector3 d = Vector3Subtract(p, c.position);
            int front = Vector3DotProduct(d, fwd) > 0.0f;
            Vector2 s = GetWorldToScreenEx(p, c, W, H);
            int inside = front && s.x >= 0 && s.y >= 0 && s.x < W && s.y < H;
            int blocked = inside && dbg_terrain_blocks(c.position, p);
            on += inside && !blocked; hidden += blocked;
            if (listed++ < 40) {
                jobj(); JK_STR("kind", jet ? "jet" : "missile"); JK_STR("name", jet ? g_callsign[k] : TextFormat("missile %d", m));
                JK_NUM("distance_m", Vector3Length(d)); JK_BOOL("in_front", front); JK_BOOL("on_screen", inside); JK_BOOL("behind_terrain", blocked);
                if (inside) { jkey("screen"); jarr(); jnum(s.x); jnum(s.y); jarr_end(); }
                jobj_end();
            }
        }
        jarr_end();
        JK_INT("objects_visible", on); JK_INT("objects_behind_terrain", hidden);
        JK_STR("object_method", "projection of each jet and missile plus a terrain ray test (no object-ID buffer)");
    }
    dbg_check_ui(0);
    int off = 0; for (int k = 0; k < dbg_issue_n; k++) off += !strcmp(dbg_issue[k].kind, "offscreen");
    JK_INT("ui_elements_offscreen", off);
    JK_STR("not_measured", "depth buffer, normal buffer, object-ID buffer, draw calls, GPU timer queries");
    jobj_end();
}

/* ================================================================ describe: the screen as text */
/* What an agent would otherwise take a screenshot for: where we are, what can be clicked, the readable text (largest
 * first), the aircraft and missiles in view and where, the camera, and any layout problem.  Screenshots stay for pixels. */
static void dbg_describe(int with_frame) {
    jkey("describe"); jobj();
    JK_STR("screen", dbg_screen_now); JK_STR("state", DBG_STATE_NAMES[g_state]); JK_STR("mode", MODE_NAMES[g_mode]);
    JK_BOOL("spectate", g_spectate); JK_NUM("match_time_s", g_match_t);
    jkey("result"); if (g_result) jstr(g_result); else jnull();
    JK_STR("camera", dbg_camera_mode());
    jkey("actions"); jarr(); for (int k = 0; k < dbg_el_n; k++) jstr(dbg_el[k].id); jarr_end();
    int order[DBG_TX_MAX], n = 0;                       /* headline text first: biggest size, then top to bottom */
    for (int k = 0; k < dbg_tx_n; k++) {
        int dup = 0; for (int m = 0; m < n; m++) if (!strcmp(dbg_tx[order[m]].text, dbg_tx[k].text)) dup = 1;
        if (!dup) order[n++] = k;
    }
    for (int i = 1; i < n; i++) { int v = order[i], j = i - 1;
        while (j >= 0 && (dbg_tx[order[j]].size < dbg_tx[v].size || (dbg_tx[order[j]].size == dbg_tx[v].size && dbg_tx[order[j]].r.y > dbg_tx[v].r.y))) { order[j + 1] = order[j]; j--; }
        order[j + 1] = v; }
    jkey("text"); jarr(); for (int k = 0; k < n && k < 40; k++) jstr(dbg_tx[order[k]].text); jarr_end();
    if (n > 40) JK_INT("more_text", n - 40);
    if (g_state != ST_REPLAY) {
        Camera3D c = g_cam; Vector3 fwd = Vector3Normalize(Vector3Subtract(c.target, c.position));
        int W = GetScreenWidth(), H = GetScreenHeight();
        jkey("in_view"); jarr();
        for (int k = 0; k < env.n_jets + VIPER_MAX_MISSILES; k++) {
            int jet = k < env.n_jets, m = k - env.n_jets;
            if (jet ? !env.jets[k].alive : !env.missiles[m].active) continue;
            Vector3 p = ned2r(jet ? env.jets[k].rb.pos : env.missiles[m].pos), d = Vector3Subtract(p, c.position);
            if (Vector3DotProduct(d, fwd) <= 0) continue;
            Vector2 sp = GetWorldToScreenEx(p, c, W, H);
            if (sp.x < 0 || sp.y < 0 || sp.x >= W || sp.y >= H) continue;
            const char* where = sp.y < H / 3.0f ? (sp.x < W / 3.0f ? "upper left" : sp.x < 2 * W / 3.0f ? "upper centre" : "upper right")
                              : sp.y < 2 * H / 3.0f ? (sp.x < W / 3.0f ? "left" : sp.x < 2 * W / 3.0f ? "centre" : "right")
                              : (sp.x < W / 3.0f ? "lower left" : sp.x < 2 * W / 3.0f ? "lower centre" : "lower right");
            jfmt("%s %s, %.0f m, %s%s", jet ? (env.jets[k].team ? "red" : "blue") : "missile", jet ? g_callsign[k] : "", Vector3Length(d), where,
                 dbg_terrain_blocks(c.position, p) ? ", behind terrain" : "");
        }
        jarr_end();
    }
    dbg_issue_n = 0; dbg_check_ui(0);
    jkey("layout_problems"); jarr(); for (int k = 0; k < dbg_issue_n; k++) jfmt("%s %s: %s", dbg_issue[k].kind, dbg_issue[k].element, dbg_issue[k].detail); jarr_end();
    if (with_frame) {                                  /* one read-back: is the frame plausibly exposed */
        Image img = LoadImageFromScreen();
        if (img.data && img.format == PIXELFORMAT_UNCOMPRESSED_R8G8B8A8) {
            const unsigned char* px = img.data; long cnt = (long)img.width * img.height, over = 0; double sum = 0;
            for (long k = 0; k < cnt; k++) { int y = (int)(0.2126f * px[4*k] + 0.7152f * px[4*k+1] + 0.0722f * px[4*k+2]); sum += y; over += y > 250; }
            jkey("frame"); jfmt("mean luminance %.0f/255, %.1f%% blown out", sum / cnt, 100.0 * over / cnt);
        }
        if (img.data) UnloadImage(img);
    }
    jobj_end();
}

/* ================================================================ fuzzer */
typedef struct { char start[96]; int n; char act[160][96]; } DbgRun;
#define DBG_FEAT 8192
static uint64_t dbg_feat[DBG_FEAT]; static int dbg_feat_n;
static uint64_t dbg_hash_str(const char* s) { uint64_t h = 1469598103934665603ull; for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ull; } return h ? h : 1; }
static int dbg_feat_add(const char* s) {
    uint64_t h = dbg_hash_str(s); unsigned i = (unsigned)(h % DBG_FEAT);
    for (int probe = 0; probe < DBG_FEAT; probe++, i = (i + 1) % DBG_FEAT) {
        if (dbg_feat[i] == h) return 0;
        if (!dbg_feat[i]) { dbg_feat[i] = h; dbg_feat_n++; return 1; }
    }
    return 0;
}
static uint32_t dbg_rng;
static uint32_t dbg_rand(void) { dbg_rng ^= dbg_rng << 13; dbg_rng ^= dbg_rng >> 17; dbg_rng ^= dbg_rng << 5; return dbg_rng; }
static int dbg_randi(int n) { return n > 0 ? (int)(dbg_rand() % (uint32_t)n) : 0; }
static void dbg_fuzz_action(char* out, size_t cap) {
    static const char* KEYS[] = { "ESCAPE", "ENTER", "SPACE", "TAB", "G", "V", "Z", "X", "F", "B", "1", "2", "UP", "DOWN", "F1", "M", "R", "C", "H", "3" };
    static const char* FLY[] = { "W", "S", "A", "D", "Q", "E", "SHIFT", "CTRL" };
    int roll = dbg_randi(100), clickable = 0;
    for (int k = 0; k < dbg_el_n; k++) clickable += !strstr(dbg_el[k].id, "quit") && !strstr(dbg_el[k].id, "fullscreen");
    if (roll < 36 && clickable) {
        int pick = dbg_randi(clickable);
        for (int k = 0; k < dbg_el_n; k++) if (!strstr(dbg_el[k].id, "quit") && !strstr(dbg_el[k].id, "fullscreen") && pick-- == 0) { snprintf(out, cap, "click %s", dbg_el[k].id); return; }
    }
    if (roll < 60) snprintf(out, cap, "key %s", KEYS[dbg_randi(sizeof KEYS / sizeof KEYS[0])]);
    else if (roll < 70) snprintf(out, cap, "hold %s %d", FLY[dbg_randi(8)], 5 + dbg_randi(60));
    else if (roll < 77) snprintf(out, cap, "mouse %d %d %d", dbg_randi(161) - 80, dbg_randi(121) - 60, 1 + dbg_randi(20));
    else if (roll < 80) snprintf(out, cap, "mb left %d", 1 + dbg_randi(40));
    else if (roll < 84) snprintf(out, cap, "step 30000 render none until %s", dbg_randi(2) ? "debrief" : "killcam");   /* reach the end screens */
    else snprintf(out, cap, "step %d", 1 + dbg_randi(120));
}
/* one fuzz action: run it, check every invariant, record coverage; 1 = it broke something */
static char dbg_fz_screen[32]; static int dbg_fz_state;
static int dbg_fuzz_apply(const char* act, char* kind, char* detail, int collect) {
    int q = dbg_quiet; dbg_quiet = 1;
    int ok = dbg_dispatch(act);
    dbg_quiet = q;
    dbg_issue_n = 0; dbg_check_state(); dbg_check_physics(); dbg_check_ui(0);
    if (!ok && !strncmp(act, "step", 4) && !strstr(act, " until ") && !dbg_issue_n) dbg_issue_add(1, "non_finite", "simulation", 0, "a step stopped on a non-finite value");
    if (collect) {
        char f[160];
        snprintf(f, sizeof f, "screen:%s", dbg_screen()); dbg_feat_add(f);
        snprintf(f, sizeof f, "move:%s>%s", dbg_fz_screen, dbg_screen()); dbg_feat_add(f);
        snprintf(f, sizeof f, "state:%d>%d", dbg_fz_state, g_state); dbg_feat_add(f);
        if (!strncmp(act, "click ", 6)) { snprintf(f, sizeof f, "%s", act); dbg_feat_add(f); }
    }
    snprintf(dbg_fz_screen, sizeof dbg_fz_screen, "%s", dbg_screen()); dbg_fz_state = g_state;
    if (!dbg_issue_n) return 0;
    snprintf(kind, 48, "%s", dbg_issue[0].kind); snprintf(detail, 240, "%s: %s", dbg_issue[0].element, dbg_issue[0].detail);
    return 1;
}
static void dbg_fuzz_start(const char* start) {
    int q = dbg_quiet; dbg_quiet = 1; dbg_dispatch(start); dbg_quiet = q;
    snprintf(dbg_fz_screen, sizeof dbg_fz_screen, "%s", dbg_screen()); dbg_fz_state = g_state;
}
/* replays start + the first `count` actions; returns the index of the failing action (or -1) */
static int dbg_fuzz_exec(const DbgRun* r, int count, char* kind, char* detail) {
    dbg_fuzz_start(r->start);
    for (int k = 0; k < count && k < r->n; k++) if (dbg_fuzz_apply(r->act[k], kind, detail, 0)) return k;
    return -1;
}
static void dbg_save_corpus(const char* dir, const DbgRun* r, int n, const char* kind, const char* detail, uint32_t fuzz_seed, char* path, size_t cap) {
    _mkdir(dir);
    uint64_t h = dbg_hash_str(r->start); for (int k = 0; k < n; k++) h ^= dbg_hash_str(r->act[k]) * (k + 1);
    snprintf(path, cap, "%s/%s-%08x.viper", dir, kind, (unsigned)(h & 0xffffffffu));
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "# found by: fuzz seed %u\n# failure: %s - %s\n# replay: viper_viewer.exe --ctl-script %s (passes once the bug is fixed)\nwindow %dx%d\n%s\n", fuzz_seed, kind, detail, path,
            GetScreenWidth(), GetScreenHeight(), r->start);
    for (int k = 0; k < n; k++) fprintf(f, "%s\n", r->act[k]);
    fprintf(f, "assert all\n");
    fclose(f);
}
static void dbg_fuzz(int iterations, uint32_t fuzz_seed, int actions, const char* dir) {
    static DbgRun corpus[48]; static DbgRun run, trial;
    int corpus_n = 0, failures = 0, runs = 0; long total_actions = 0; double t0 = GetTime();
    char saved[16][260]; int saved_n = 0;
    dbg_rng = fuzz_seed ? fuzz_seed : 1; memset(dbg_feat, 0, sizeof dbg_feat); dbg_feat_n = 0;
    if (actions > 160) actions = 160;
    static const char* MODES[] = { "wvr", "bvr", "gauntlet", "2v2" };
    for (int it = 0; it < iterations; it++, runs++) {
        int base = corpus_n && dbg_randi(10) < 7 ? dbg_randi(corpus_n) : -1;
        if (base >= 0) { run = corpus[base]; run.n = dbg_randi(run.n + 1); }
        else {
            memset(&run, 0, sizeof run);
            int how = dbg_randi(3);
            snprintf(run.start, sizeof run.start, "load %s seed %u %s", MODES[dbg_randi(4)], 1 + dbg_randi(9999), how == 0 ? "menu" : how == 1 ? "player countdown" : "spectate countdown");
        }
        int before = dbg_feat_n, fail = -1; char kind[48] = "", detail[240] = "";
        dbg_fuzz_start(run.start);
        for (int k = 0; k < run.n && fail < 0; k++) if (dbg_fuzz_apply(run.act[k], kind, detail, 1)) fail = k;
        while (fail < 0 && run.n < actions) {          /* new actions, each chosen from the screen the last one left */
            dbg_fuzz_action(run.act[run.n], sizeof run.act[0]);
            if (dbg_fuzz_apply(run.act[run.n], kind, detail, 1)) fail = run.n;
            run.n++;
        }
        total_actions += fail >= 0 ? fail + 1 : run.n;
        if (fail >= 0) {
            failures++;
            /* minimise: keep only the actions needed to reproduce the same kind of failure */
            trial = run; trial.n = fail + 1; int tries = 0;
            for (int chunk = trial.n / 2; chunk >= 1 && tries < 80; chunk /= 2)
                for (int at = 0; at + chunk <= trial.n && tries < 80;) {
                    DbgRun cut = trial; cut.n = 0;
                    for (int k = 0; k < trial.n; k++) if (k < at || k >= at + chunk) memcpy(cut.act[cut.n++], trial.act[k], sizeof cut.act[0]);
                    char k2[48] = "", d2[240] = ""; tries++;
                    int f2 = dbg_fuzz_exec(&cut, cut.n, k2, d2);
                    if (f2 >= 0 && !strcmp(k2, kind)) { cut.n = f2 + 1; trial = cut; snprintf(detail, sizeof detail, "%s", d2); }
                    else at += chunk;
                }
            if (saved_n < 16) { dbg_save_corpus(dir, &trial, trial.n, kind, detail, fuzz_seed, saved[saved_n], sizeof saved[0]); saved_n++; }
        } else if (dbg_feat_n > before) {
            if (corpus_n < 48) corpus[corpus_n++] = run; else corpus[dbg_randi(48)] = run;
        }
    }
    JK_INT("runs", runs); JK_INT("actions", total_actions); JK_INT("coverage_features", dbg_feat_n); JK_INT("corpus_inputs", corpus_n);
    JK_INT("failures", failures); JK_NUM("seconds", GetTime() - t0);
    jkey("saved"); jarr(); for (int k = 0; k < saved_n; k++) jstr(saved[k]); jarr_end();
}

/* ================================================================ commands */
static int dbg_argc; static char dbg_argv[24][260];
static void dbg_tokenize(const char* line) {
    dbg_argc = 0;
    for (const char* p = line; *p && dbg_argc < 24;) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char* o = dbg_argv[dbg_argc]; size_t n = 0;
        if (*p == '"') { p++; while (*p && *p != '"' && n < 259) o[n++] = *p++; if (*p == '"') p++; }
        else while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n' && n < 259) o[n++] = *p++;
        o[n] = 0; dbg_argc++;
    }
}
static const char* dbg_arg(int k, const char* def) { return k < dbg_argc ? dbg_argv[k] : def; }
static int dbg_has(const char* word) { for (int k = 1; k < dbg_argc; k++) if (!strcmp(dbg_argv[k], word)) return 1; return 0; }
static const char* dbg_after(const char* word) { for (int k = 1; k + 1 < dbg_argc; k++) if (!strcmp(dbg_argv[k], word)) return dbg_argv[k + 1]; return NULL; }

static const char* DBG_HELP[] = {
    "load [wvr|bvr|gauntlet|2v2] [seed N] [diff rookie|veteran|ace] [player|spectate] [menu|countdown]",
    "step N [render every|end|none] [until STATE|SCREEN]   advance up to N ticks of 1/60 s (default: render every tick)",
    "click <id> | click-at X Y        press and release on a widget from `inspect ui` (2 ticks)",
    "key NAME [ticks] | hold NAME ticks | release NAME   queue a key for the next ticks",
    "mouse DX DY [ticks] | wheel V | mb left|right|middle [ticks]",
    "set <path> <value> | get          settings: graphics.bloom graphics.preset graphics.fov hud.telemetry input.sensitivity input.invert audio.master audio.sfx audio.music radio.enabled",
    "window WxH",
    "inspect ui [texts]|camera|physics|neural|audio|input|animation|match|renderer|performance|timeline|all",
    "assert [all|ui|state|physics|render]",
    "describe [frame]                  the current screen as text: screen, clickable ids, visible text, aircraft in view, problems",
    "render-report | screenshot PATH | compare GOLDEN.png [max_mean_diff]   (screenshots only for questions about pixels)",
    "map-shot PATH E UP S TARGET_E TARGET_UP TARGET_S [base] [frames N]   render a fixed island camera and optionally time it",
    "snapshot | rewind N | goto TICK | replay-check",
    "repro save PATH | repro run PATH | corpus [DIR] | fuzz ITERATIONS [seed S] [actions N] [out DIR]",
    "quit",
};

static int dbg_cmd_load(const char* line) {
    int mode = MODE_WVR, diff = DIFF_ACE, spectate = 0, state = ST_COUNTDOWN;
    for (int k = 1; k < dbg_argc; k++) {
        const char* a = dbg_argv[k];
        if (!strcmp(a, "wvr")) mode = MODE_WVR; else if (!strcmp(a, "bvr")) mode = MODE_BVR;
        else if (!strcmp(a, "gauntlet")) mode = MODE_GAUNTLET; else if (!strcmp(a, "2v2") || !strcmp(a, "furball")) mode = MODE_FURBALL;
        else if (!strcmp(a, "spectate")) spectate = 1; else if (!strcmp(a, "player")) spectate = 0;
        else if (!strcmp(a, "menu")) { state = ST_MENU; spectate = 1; } else if (!strcmp(a, "countdown")) state = ST_COUNTDOWN;
        else if (!strcmp(a, "seed") && k + 1 < dbg_argc) seed = (unsigned)strtoul(dbg_argv[++k], NULL, 10);
        else if (!strcmp(a, "diff") && k + 1 < dbg_argc) { const char* d = dbg_argv[++k]; diff = !strcmp(d, "rookie") || !strcmp(d, "0") ? DIFF_ROOKIE : !strcmp(d, "veteran") || !strcmp(d, "1") ? DIFF_VETERAN : DIFF_ACE; }
    }
    memset(dbg_key_ticks, 0, sizeof dbg_key_ticks); memset(dbg_btn_ticks, 0, sizeof dbg_btn_ticks); dbg_delta_ticks = 0; dbg_wheel = 0; dbg_click_phase = 0;
    g_test_point = (Vector2){ -10, -10 };
    srand(seed);
    g_controls = CONTROLS_CLOSED; g_force_kill = -1;
    viewer_reset_match(mode, diff, spectate, state);
    update_camera(dbg_dt); render();
    dbg_timeline_reset(line);
    JK_STR("mode", MODE_NAMES[g_mode]); JK_INT("seed", seed); JK_STR("difficulty", DIFF_NAMES[g_diff]); JK_BOOL("spectate", g_spectate);
    JK_INT("jets", env.n_jets);
    return 1;
}
static int dbg_at(const char* where) { return !strcmp(where, DBG_STATE_NAMES[g_state]) || !strcmp(where, dbg_screen()); }
static int dbg_cmd_step(long n, const char* render_mode, const char* until) {
    int every = !render_mode || !strcmp(render_mode, "every"), none = render_mode && !strcmp(render_mode, "none");
    long done = 0; int bad = 0, reached = 0;
    for (; done < n; done++) {
        bad = dbg_tick_run(every || (!none && done == n - 1));
        if (until && dbg_at(until)) { reached = 1; done++; if (!every) render(); break; }
        if (bad || dbg_quit_requested) { done++; break; }
    }
    JK_INT("ticks", done);
    if (until) { JK_STR("until", until); JK_BOOL("reached", reached); }
    if (dbg_quit_requested) { JK_BOOL("quit_requested", 1); dbg_quit_requested = 0; }
    if (dbg_regression_tick >= 0) { jkey("regression"); jobj(); JK_INT("first_divergent_tick", dbg_regression_tick); JK_STR("detail", dbg_regression); jobj_end(); }
    if (bad) {
        char f[48]; dbg_probe_field(bad - 1, env.n_jets, f, sizeof f);
        long snap = 0; for (int k = 0; k < DBG_SNAP_RING; k++) if (dbg_ring[k].tick > snap && dbg_ring[k].tick < dbg_tick) snap = dbg_ring[k].tick;
        char path[260]; _mkdir("build"); _mkdir("build/repro"); snprintf(path, sizeof path, "build/repro/nonfinite-%ld.viper", dbg_tick);
        FILE* o = fopen(path, "w");
        if (o) { fprintf(o, "# non-finite %s at tick %ld\n", f, dbg_tick); for (int k = 0; k < dbg_log_n; k++) fprintf(o, "%s\n", dbg_log[k]); fprintf(o, "assert physics\n"); fclose(o); }
        jkey("failure"); jobj(); JK_STR("type", "non_finite_state"); JK_INT("tick", dbg_tick); JK_STR("field", f);
        JK_INT("previous_snapshot", snap); JK_INT("seed", seed); JK_STR("repro", path); jobj_end();
        return 0;
    }
    return dbg_regression_tick < 0 && (!until || reached);
}
static int dbg_set(const char* path, const char* value) {
    float v = (float)atof(value); int on = !strcmp(value, "on") || !strcmp(value, "true") || !strcmp(value, "1");
    if (!strcmp(path, "graphics.bloom")) bloom_on = on;
    else if (!strcmp(path, "graphics.preset")) preset_i = ((int)v % 3 + 3) % 3;
    else if (!strcmp(path, "graphics.fov")) g_fov = vclampf(v, 30, 110);
    else if (!strcmp(path, "hud.telemetry")) { g_tele = on; g_tele_user_override = 1; }
    else if (!strcmp(path, "input.sensitivity")) g_sens = vclampf(v, 0.1f, 5.0f);
    else if (!strcmp(path, "input.invert")) g_invert = on;
    else if (!strcmp(path, "audio.master")) g_vol_master = vclampf(v, 0, 1);
    else if (!strcmp(path, "audio.sfx")) g_vol_sfx = vclampf(v, 0, 1);
    else if (!strcmp(path, "audio.music")) g_vol_music = vclampf(v, 0, 1);
    else if (!strcmp(path, "radio.enabled")) g_radio_enabled = on;
    else return 0;
    return 1;
}
static void dbg_settings_json(void) {
    jkey("settings"); jobj();
    JK_BOOL("graphics.bloom", bloom_on); JK_INT("graphics.preset", preset_i); JK_NUM("graphics.fov", g_fov); JK_BOOL("hud.telemetry", g_tele);
    JK_NUM("input.sensitivity", g_sens); JK_BOOL("input.invert", g_invert); JK_NUM("audio.master", g_vol_master); JK_NUM("audio.sfx", g_vol_sfx);
    JK_NUM("audio.music", g_vol_music); JK_BOOL("radio.enabled", g_radio_enabled);
    jobj_end();
}
static int dbg_rewind_to(long target, int from_base) {
    if (target < 0) target = 0;
    if (target > dbg_tick) { jkey("error"); jfmt("tick %ld is in the future (now %ld)", target, dbg_tick); return 0; }
    const DbgSnap* best = &dbg_base;
    if (!from_base) for (int k = 0; k < DBG_SNAP_RING; k++) if (dbg_ring[k].tick >= 0 && dbg_ring[k].tick <= target && dbg_ring[k].tick > best->tick) best = &dbg_ring[k];
    long from = best->tick;
    if (!dbg_snap_restore(best)) return 0;
    dbg_replaying = 1; dbg_diverged_at = -1; dbg_diverged_detail[0] = 0; dbg_diverged_fields = 0;
    while (dbg_tick < target) dbg_tick_run(dbg_tick == target - 1);
    dbg_replaying = 0;
    if (dbg_tick == from) { update_camera(dbg_dt); render(); }
    for (int k = 0; k < DBG_SNAP_RING; k++) if (dbg_ring[k].tick > target) dbg_ring[k].tick = -1;
    int keep = 0; for (int k = 0; k < dbg_event_n; k++) if (dbg_events[k].tick < target) dbg_events[keep++] = dbg_events[k];
    dbg_event_n = keep;
    memset(dbg_key_ticks, 0, sizeof dbg_key_ticks); memset(dbg_btn_ticks, 0, sizeof dbg_btn_ticks); dbg_delta_ticks = 0; dbg_click_phase = 0;
    char note[64]; snprintf(note, sizeof note, "goto %ld", target); dbg_log_add(note);
    JK_INT("restored_snapshot", from); JK_INT("replayed_ticks", target - from);
    JK_BOOL("deterministic", dbg_diverged_at < 0);
    if (dbg_diverged_at >= 0) { jkey("divergence"); jobj(); JK_INT("first_divergent_tick", dbg_diverged_at); JK_STR("detail", dbg_diverged_detail); jobj_end(); }
    return 1;
}
static int dbg_repro_save(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) return 0;
    fprintf(f, "# VIPER repro: run with  viper_viewer.exe --ctl-script %s\n# recorded %ld ticks at %.4f s; #hashes/#probe lines are the first run's fingerprints\n", path, dbg_tick, dbg_dt);
    for (int k = 0; k < dbg_log_n; k++) fprintf(f, "%s\n", dbg_log[k]);
    fprintf(f, "assert all\n");
    for (long t = 0; t <= dbg_tick; t += 16) {
        fprintf(f, "#hashes %ld", t);
        for (long k = t; k <= dbg_tick && k < t + 16; k++) fprintf(f, " %08x", dbg_hashes[k]);
        fputc('\n', f);
    }
    for (long t = DBG_CKPT_EVERY; t <= dbg_tick; t += DBG_CKPT_EVERY) {
        const DbgProbe* p = &dbg_ckpt[t / DBG_CKPT_EVERY];
        fprintf(f, "#probe %ld %d", t, p->n);
        for (int k = 0; k < p->n; k++) { uint32_t u; memcpy(&u, &p->v[k], 4); fprintf(f, " %08x", u); }
        fputc('\n', f);
    }
    fclose(f);
    JK_STR("path", path); JK_INT("commands", dbg_log_n); JK_INT("ticks", dbg_tick);
    return 1;
}
static int dbg_run_script(const char* path, int* commands, int* failed, char* first_failure, size_t cap);
static int dbg_cmd_corpus(const char* dir) {
    FilePathList files = LoadDirectoryFiles(dir);
    int pass = 0, fail = 0;
    jkey("cases"); jarr();
    for (unsigned k = 0; k < files.count; k++) {
        if (!IsFileExtension(files.paths[k], ".viper")) continue;
        int n = 0, bad = 0; char why[400] = "";
        dbg_run_script(files.paths[k], &n, &bad, why, sizeof why);
        jobj(); JK_STR("file", GetFileName(files.paths[k])); JK_BOOL("pass", !bad); JK_INT("commands", n); if (bad) JK_STR("failure", why); jobj_end();
        pass += !bad; fail += !!bad;
    }
    jarr_end();
    UnloadDirectoryFiles(files);
    JK_INT("passed", pass); JK_INT("failed", fail);
    return fail == 0;
}
static int dbg_assert(const char* what) {
    int all = !strcmp(what, "all");
    dbg_issue_n = 0;
    if (all || !strcmp(what, "state")) dbg_check_state();
    if (all || !strcmp(what, "physics")) dbg_check_physics();
    if (all || !strcmp(what, "ui")) dbg_check_ui(0);
    if (!strcmp(what, "render")) dbg_render_report(0);
    jkey("failures"); jarr();
    for (int k = 0; k < dbg_issue_n; k++) { jobj(); JK_STR("type", dbg_issue[k].kind); JK_STR("where", dbg_issue[k].element); JK_STR("detail", dbg_issue[k].detail); jobj_end(); }
    jarr_end();
    return dbg_issue_n == 0;
}

/* commands run other commands (fuzz, corpus, repro run, replayed settings): each nested reply gets its own buffer */
static int dbg_dispatch_one(const char* line);
static char dbg_last_reply[1600];                     /* the reply of the command that just finished, nested or not */
static int dbg_dispatch(const char* line) {
    static int nesting;
    char* saved = NULL; size_t saved_len = 0; int saved_depth = jdepth, saved_keyed = jkeyed, saved_first[64];
    if (nesting++ > 0 && dbg_jbuf) { saved_len = dbg_jlen; saved = malloc(saved_len + 1); memcpy(saved, dbg_jbuf, saved_len + 1); memcpy(saved_first, jfirst, sizeof saved_first); }
    int argc = dbg_argc; static char argv_saved[8][24][260]; int level = nesting - 1;
    if (level > 0 && level < 8) memcpy(argv_saved[level], dbg_argv, sizeof dbg_argv);
    int ok = dbg_dispatch_one(line);
    snprintf(dbg_last_reply, sizeof dbg_last_reply, "%s", dbg_jbuf ? dbg_jbuf : "");
    if (level > 0 && level < 8) { memcpy(dbg_argv, argv_saved[level], sizeof dbg_argv); dbg_argc = argc; }
    if (saved) { dbg_jlen = 0; jraw(""); jraw(saved); free(saved); jdepth = saved_depth; jkeyed = saved_keyed; memcpy(jfirst, saved_first, sizeof saved_first); }
    nesting--;
    return ok;
}
static int dbg_dispatch_one(const char* line) {
    if ((unsigned char)line[0] == 0xEF && (unsigned char)line[1] == 0xBB && (unsigned char)line[2] == 0xBF) line += 3;   /* UTF-8 BOM from a pipe */
    dbg_tokenize(line);
    if (!dbg_argc || dbg_argv[0][0] == '#') return 1;
    const char* c = dbg_argv[0];
    jreset(); jobj(); JK_STR("cmd", c);
    int ok = 1;
    if (!strcmp(c, "help")) { jkey("commands"); jarr(); for (size_t k = 0; k < sizeof DBG_HELP / sizeof DBG_HELP[0]; k++) jstr(DBG_HELP[k]); jarr_end(); }
    else if (!strcmp(c, "load")) ok = dbg_cmd_load(line);
    else if (!strcmp(c, "step")) { long n = atol(dbg_arg(1, "1")); if (n < 1) n = 1; dbg_log_add(line); ok = dbg_cmd_step(n, dbg_after("render"), dbg_after("until")); }
    else if (!strcmp(c, "click") || !strcmp(c, "click-at")) {
        Vector2 at; const DbgEl* e = NULL;
        if (!strcmp(c, "click-at")) at = (Vector2){ (float)atof(dbg_arg(1, "0")), (float)atof(dbg_arg(2, "0")) };
        else {
            e = dbg_find_el(dbg_arg(1, ""));
            if (!e) { ok = 0; jkey("error"); jfmt("no widget '%s' on screen %s", dbg_arg(1, ""), dbg_screen_now); jkey("available"); jarr(); for (int k = 0; k < dbg_el_n; k++) jstr(dbg_el[k].id); jarr_end(); }
            else at = (Vector2){ e->r.x + e->r.width * 0.5f, e->r.y + e->r.height * 0.5f };
        }
        if (ok) {
            char before[32], id[80] = ""; snprintf(before, sizeof before, "%s", dbg_screen_now);
            if (e) snprintf(id, sizeof id, "%s", e->id);        /* the registry is rebuilt by the next frame */
            dbg_log_add(line);
            dbg_click_at = at; dbg_click_phase = 1;
            dbg_tick_run(1); dbg_tick_run(1);
            if (id[0]) JK_STR("clicked", id);
            jkey("at"); jarr(); jnum(at.x); jnum(at.y); jarr_end();
            JK_STR("screen_before", before); JK_STR("screen_after", dbg_screen_now);
            if (dbg_quit_requested) { JK_BOOL("quit_requested", 1); dbg_quit_requested = 0; }
        }
    }
    else if (!strcmp(c, "key") || !strcmp(c, "hold")) {
        int k = dbg_key_code(dbg_arg(1, "")), ticks = atoi(dbg_arg(2, !strcmp(c, "hold") ? "30" : "1"));
        if (k < 0) { ok = 0; jkey("error"); jfmt("unknown key '%s'", dbg_arg(1, "")); }
        else { dbg_key_ticks[k] = ticks > 0 ? ticks : 1; dbg_log_add(line); JK_STR("key", dbg_key_name(k)); JK_INT("ticks", dbg_key_ticks[k]); JK_STR("note", "applies from the next step"); }
    }
    else if (!strcmp(c, "release")) { int k = dbg_key_code(dbg_arg(1, "")); if (k >= 0) dbg_key_ticks[k] = 0; dbg_log_add(line); }
    else if (!strcmp(c, "mouse")) { dbg_delta = (Vector2){ (float)atof(dbg_arg(1, "0")), (float)atof(dbg_arg(2, "0")) }; dbg_delta_ticks = atoi(dbg_arg(3, "1")); dbg_log_add(line); }
    else if (!strcmp(c, "wheel")) { dbg_wheel = (float)atof(dbg_arg(1, "1")); dbg_log_add(line); }
    else if (!strcmp(c, "mb")) { const char* b = dbg_arg(1, "left"); int i = !strcmp(b, "right") ? 1 : !strcmp(b, "middle") ? 2 : 0; dbg_btn_ticks[i] = atoi(dbg_arg(2, "1")); dbg_log_add(line); }
    else if (!strcmp(c, "set")) {
        if (!dbg_set(dbg_arg(1, ""), dbg_arg(2, ""))) { ok = 0; jkey("error"); jfmt("unknown setting '%s'", dbg_arg(1, "")); }
        else { if (!dbg_replaying && dbg_event_n < DBG_EVENTS) { dbg_events[dbg_event_n].tick = dbg_tick; snprintf(dbg_events[dbg_event_n++].line, sizeof dbg_events[0].line, "%s", line); } dbg_log_add(line); dbg_settings_json(); }
    }
    else if (!strcmp(c, "get")) dbg_settings_json();
    else if (!strcmp(c, "window")) { int w = 0, h = 0; sscanf(dbg_arg(1, ""), "%dx%d", &w, &h); if (w < 640 || h < 400) { ok = 0; jkey("error"); jstr("window WxH, at least 640x400"); } else { SetWindowMinSize(640, 400); SetWindowSize(w, h); render(); render(); jkey("size"); jarr(); jint(GetScreenWidth()); jint(GetScreenHeight()); jarr_end(); } }
    else if (!strcmp(c, "inspect")) {
        const char* w = dbg_arg(1, "all"); int all = !strcmp(w, "all"), known = all;
        if (all || !strcmp(w, "ui")) { dbg_inspect_ui(dbg_has("texts")); known = 1; }
        if (all || !strcmp(w, "camera")) { dbg_inspect_camera(); known = 1; }
        if (all || !strcmp(w, "physics")) { dbg_inspect_physics(); known = 1; }
        if (all || !strcmp(w, "neural")) { dbg_inspect_neural(); known = 1; }
        if (all || !strcmp(w, "audio")) { dbg_inspect_audio(); known = 1; }
        if (all || !strcmp(w, "input")) { dbg_inspect_input(); known = 1; }
        if (all || !strcmp(w, "animation")) { dbg_inspect_animation(); known = 1; }
        if (all || !strcmp(w, "match") || !strcmp(w, "campaign") || !strcmp(w, "state")) { dbg_inspect_match(); known = 1; }
        if (all || !strcmp(w, "renderer")) { dbg_inspect_renderer(); known = 1; }
        if (all || !strcmp(w, "performance") || !strcmp(w, "perf")) { dbg_inspect_perf(); known = 1; }
        if (all || !strcmp(w, "timeline")) { dbg_inspect_timeline(); known = 1; }
        if (!known) { ok = 0; jkey("error"); jfmt("unknown subsystem '%s'", w); }
    }
    else if (!strcmp(c, "assert")) ok = dbg_assert(dbg_arg(1, "all"));
    else if (!strcmp(c, "render-report")) { dbg_issue_n = 0; dbg_render_report(1); }
    else if (!strcmp(c, "describe")) { render(); dbg_describe(dbg_has("frame")); }
    else if (!strcmp(c, "screenshot")) { const char* p = dbg_arg(1, "build/viperctl.png"); render(); TakeScreenshot(p); JK_STR("path", p); }
    else if (!strcmp(c, "map-shot")) {
        if (dbg_argc < 8 || !g_island) {
            ok = 0; JK_STR("error", "map-shot requires an island map and six camera coordinates");
        } else {
            float points[6];
            for (int i = 0; i < 6; i++) {
                char* end;
                points[i] = strtof(dbg_argv[i + 2], &end);
                if (end == dbg_argv[i + 2] || *end || !isfinite(points[i])) ok = 0;
            }
            if (!ok) { JK_STR("error", "invalid camera coordinates"); }
            else {
                ViperWorld original = env.world;
                viper_world_use_vmap(&env.world);
                dbg_base_terrain = dbg_has("base");
                Camera3D camera = {
                    { points[0], points[1], points[2] },
                    { points[3], points[4], points[5] },
                    { 0, 1, 0 }, 55.0f, CAMERA_PERSPECTIVE
                };
                Vec3 focus = v3(-points[5], points[3], 0);
                const char* frames_arg = dbg_after("frames");
                if (frames_arg) {
                    int n = atoi(frames_arg);
                    if (n < 1) n = 1;
                    if (n > DBG_PERF_N) n = DBG_PERF_N;
                    float elapsed[DBG_PERF_N];
                    for (int i = -8; i < n; i++) {
                        double start = GetTime();
                        render_world(camera, focus, -1);
                        EndDrawing();
                        if (i >= 0) elapsed[i] = (float)((GetTime() - start) * 1000.0);
                    }
                    double avg, p95, worst;
                    dbg_perf_stats(elapsed, n, &avg, &p95, &worst);
                    JK_INT("frames", n); JK_NUM("average_ms", avg);
                    JK_NUM("p95_ms", p95); JK_NUM("worst_ms", worst);
                }
                render_world(camera, focus, -1);
                rlDrawRenderBatchActive();
                Image image = LoadImageFromScreen();
                EndDrawing();
                ok = image.data && ExportImage(image, dbg_argv[1]);
                if (image.data) UnloadImage(image);
                dbg_base_terrain = 0;
                env.world = original;
                terrain_dirty = 1;
                JK_STR("path", dbg_argv[1]);
            }
        }
    }
    else if (!strcmp(c, "compare")) {
        render();
        Image now = LoadImageFromScreen(), gold = LoadImage(dbg_arg(1, ""));
        if (!gold.data) { ok = 0; jkey("error"); jfmt("cannot read %s", dbg_arg(1, "")); }
        else if (gold.width != now.width || gold.height != now.height) { ok = 0; jkey("error"); jfmt("size %dx%d, golden %dx%d", now.width, now.height, gold.width, gold.height); }
        else {
            ImageFormat(&gold, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
            const unsigned char *a = now.data, *b = gold.data; long n = (long)now.width * now.height, differ = 0; double sum = 0;
            for (long k = 0; k < n; k++) { int d = abs(a[4*k] - b[4*k]) + abs(a[4*k+1] - b[4*k+1]) + abs(a[4*k+2] - b[4*k+2]); sum += d / 3.0; differ += d > 48; }
            double limit = atof(dbg_arg(2, "4"));
            JK_NUM("mean_abs_diff", sum / n); JK_NUM("pixels_differing_pct", 100.0 * differ / n); JK_NUM("limit", limit);
            ok = sum / n <= limit;
        }
        if (now.data) UnloadImage(now); if (gold.data) UnloadImage(gold);
    }
    else if (!strcmp(c, "snapshot")) { if (g_state == ST_REPLAY) { ok = 0; jkey("error"); jstr("no snapshots inside the replay theater"); } else { dbg_snap_take(&dbg_ring[(dbg_tick / DBG_SNAP_EVERY) % DBG_SNAP_RING]); JK_INT("snapshot_tick", dbg_tick); } }
    else if (!strcmp(c, "rewind")) ok = dbg_rewind_to(dbg_tick - atol(dbg_arg(1, "60")), 0);
    else if (!strcmp(c, "goto")) ok = dbg_rewind_to(atol(dbg_arg(1, "0")), 0);
    else if (!strcmp(c, "replay-check")) {
        long end = dbg_tick;
        int keep_log = dbg_log_n; ok = dbg_rewind_to(end, 1);
        if (dbg_log_n > keep_log) { free(dbg_log[--dbg_log_n]); }
        if (ok) { JK_STR("note", "restored tick 0 and replayed every recorded tick; deterministic=false names the first tick that came out different"); }
        if (ok) ok = dbg_diverged_at < 0;
    }
    else if (!strcmp(c, "repro")) {
        const char* sub = dbg_arg(1, ""); const char* p = dbg_arg(2, "");
        if (!strcmp(sub, "save")) ok = dbg_repro_save(p);
        else if (!strcmp(sub, "run")) { int n = 0, bad = 0; char why[400] = ""; dbg_run_script(p, &n, &bad, why, sizeof why); JK_INT("commands", n); JK_BOOL("pass", !bad); if (bad) JK_STR("failure", why); ok = !bad; }
        else { ok = 0; jkey("error"); jstr("repro save PATH | repro run PATH"); }
    }
    else if (!strcmp(c, "corpus")) ok = dbg_cmd_corpus(dbg_arg(1, "tests/corpus"));
    else if (!strcmp(c, "fuzz")) {
        const char* s = dbg_after("seed"); const char* a = dbg_after("actions"); const char* o = dbg_after("out");
        dbg_fuzz(atoi(dbg_arg(1, "20")), s ? (uint32_t)strtoul(s, NULL, 10) : 1u, a ? atoi(a) : 40, o ? o : "tests/corpus");
    }
    else if (!strcmp(c, "quit")) { JK_BOOL("bye", 1); }
    else { ok = 0; jkey("error"); jfmt("unknown command '%s' (try help)", c); }
    JK_INT("tick", dbg_tick); JK_STR("state", DBG_STATE_NAMES[g_state]); JK_STR("screen", dbg_screen());
    JK_BOOL("ok", ok); jobj_end();
    if (!dbg_quiet) { fputs(DBG_PREFIX, stdout); fputs(dbg_jbuf, stdout); fputc('\n', stdout); fflush(stdout); }
    return ok;
}

static int dbg_run_script(const char* path, int* commands, int* failed, char* first_failure, size_t cap) {
    FILE* f = fopen(path, "r");
    *commands = 0; *failed = 0;
    if (!f) { *failed = 1; snprintf(first_failure, cap, "cannot open %s", path); return 0; }
    static char line[16384];
    dbg_expect_clear();
    long hash_cap = 0, probe_cap = 0;
    while (fgets(line, sizeof line, f)) {                 /* first pass: the recorded fingerprints */
        if (!strncmp(line, "#hashes ", 8)) {
            char* p = line + 8; long t = strtol(p, &p, 10);
            for (;;) { while (*p == ' ') p++; if (!*p || *p == '\n' || *p == '\r') break; uint32_t h = (uint32_t)strtoul(p, &p, 16);
                dbg_expect_hash = dbg_grow(dbg_expect_hash, &hash_cap, t + 1, sizeof *dbg_expect_hash); dbg_expect_hash[t++] = h; if (t > dbg_expect_n) dbg_expect_n = t; }
        } else if (!strncmp(line, "#probe ", 7)) {
            char* p = line + 7; long t = strtol(p, &p, 10); int n = (int)strtol(p, &p, 10);
            long c = dbg_expect_probe_n;
            dbg_expect_probe = dbg_grow(dbg_expect_probe, &probe_cap, c + 1, sizeof *dbg_expect_probe);
            long tc = probe_cap; dbg_expect_probe_tick = realloc(dbg_expect_probe_tick, (size_t)tc * sizeof *dbg_expect_probe_tick);
            dbg_expect_probe[c].n = n < DBG_PROBE_MAX ? n : DBG_PROBE_MAX;
            for (int k = 0; k < dbg_expect_probe[c].n; k++) { uint32_t u = (uint32_t)strtoul(p, &p, 16); memcpy(&dbg_expect_probe[c].v[k], &u, 4); }
            dbg_expect_probe_tick[c] = t; dbg_expect_probe_n = c + 1;
        }
    }
    rewind(f);
    while (fgets(line, sizeof line, f)) {
        char* s = line; while (*s == ' ' || *s == '\t') s++;
        if (!*s || *s == '#' || *s == '\n' || *s == '\r') continue;
        s[strcspn(s, "\r\n")] = 0;
        (*commands)++;
        if (!dbg_dispatch(s) && !*failed) { *failed = 1; snprintf(first_failure, cap, "line '%s': %.600s", s, dbg_last_reply); }
        if (!strcmp(s, "quit")) break;
    }
    fclose(f);
    dbg_expect_clear();
    return !*failed;
}

/* crashes leave the commands that led to them behind */
static void dbg_on_crash(int sig) {
    _mkdir("build"); _mkdir("build/repro");
    char path[96]; snprintf(path, sizeof path, "build/repro/crash-%ld.viper", dbg_tick);
    FILE* f = fopen(path, "w");
    if (f) { fprintf(f, "# crashed with signal %d at tick %ld\n", sig, dbg_tick); for (int k = 0; k < dbg_log_n; k++) fprintf(f, "%s\n", dbg_log[k]); fclose(f); }
    fprintf(stdout, DBG_PREFIX "{\"ok\":false,\"crash\":true,\"signal\":%d,\"tick\":%ld,\"repro\":\"%s\"}\n", sig, dbg_tick, path);
    fflush(stdout);
    _exit(3);
}
static void dbg_log_to_stderr(int level, const char* text, va_list args) { (void)level; vfprintf(stderr, text, args); fputc('\n', stderr); }
static void dbg_ctl_prepare(void) { SetTraceLogCallback(dbg_log_to_stderr); SetTraceLogLevel(LOG_WARNING); }

static int dbg_ctl_run(const char* script) {
    dbg_ctl = 1; g_test_mouse = 1; g_test_point = (Vector2){ -10, -10 }; g_profile_writable = 0;
    profile_clear(); g_skip_brief = 0; g_fullscreen = 0;        /* the same start on every machine, whatever its saved profile */
    signal(SIGSEGV, dbg_on_crash); signal(SIGABRT, dbg_on_crash); signal(SIGFPE, dbg_on_crash); signal(SIGILL, dbg_on_crash);
    dbg_tokenize("load wvr menu"); jreset(); jobj(); dbg_cmd_load("load wvr menu"); jobj_end();
    if (script) {
        int n = 0, bad = 0; char why[400] = "";
        dbg_run_script(script, &n, &bad, why, sizeof why);
        fprintf(stdout, DBG_PREFIX "{\"script\":\"%s\",\"commands\":%d,\"ok\":%s}\n", script, n, bad ? "false" : "true");
        if (bad) fprintf(stderr, "script failed: %s\n", why);
        return bad ? 1 : 0;
    }
    fprintf(stdout, DBG_PREFIX "{\"event\":\"ready\",\"protocol\":1,\"pilot\":\"%s\",\"window\":[%d,%d],\"ok\":true}\n", g_pilot_source, GetScreenWidth(), GetScreenHeight());
    fflush(stdout);
    static char line[8192];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        dbg_dispatch(line);
        dbg_tokenize(line);
        if (dbg_argc && !strcmp(dbg_argv[0], "quit")) break;
    }
    return 0;
}

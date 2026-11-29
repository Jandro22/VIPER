/* viewer_radio.inc - included by viewer_game.inc: the tactical radio strip.  Calls are tied to combat beats only (weapons
 * free, wingman launch, missile warning, merge, new ace, splash, wingman lost), each with its own cooldown, one line on
 * screen at a time and at most one waiting behind it. */
enum { RK_START = 0, RK_FOX, RK_WARN, RK_MERGE, RK_ENTRY, RK_TAUNT, RK_SPLASH, RK_DOWN, RK_N };
typedef struct { char tag[16], text[96]; Color col; float born; int priority, live; } RadioLine;
static RadioLine radio_cur, radio_pending;
static float radio_key_next[RK_N], radio_pending_t;
static int radio_started, radio_warn_mask;
static float radio_now;              /* its own clock: it keeps running through the kill camera, when match time stops */
#define RADIO_LIFE 3.4f
#define RADIO_HOLD 1.7f      /* a line stays at least this long unless something more urgent arrives */
static const Color RC_AWACS = { 159, 223, 241, 255 }, RC_WING = { 80, 236, 220, 255 }, RC_BOSS = { 255, 78, 70, 255 };
static void audio_radio_click(void);

static void radio_reset(void) {
    memset(&radio_cur, 0, sizeof radio_cur); memset(&radio_pending, 0, sizeof radio_pending);
    memset(radio_key_next, 0, sizeof radio_key_next); radio_started = 0; radio_warn_mask = 0; radio_pending_t = 0; radio_now = 0;
}

static void radio_show(RadioLine line) { line.born = radio_now; line.live = 1; radio_cur = line; audio_radio_click(); }

static void radio_say(const char* tag, Color col, int key, float cooldown, int priority, const char* text) {
    if (!g_radio_enabled || g_state == ST_MENU || radio_now < radio_key_next[key]) return;
    radio_key_next[key] = radio_now + cooldown;
    RadioLine line = { 0 };
    snprintf(line.tag, sizeof line.tag, "%s", tag); snprintf(line.text, sizeof line.text, "%s", text);
    line.col = col; line.priority = priority;
    int busy = radio_cur.live && radio_now - radio_cur.born < RADIO_HOLD;
    if (!busy || priority > radio_cur.priority) radio_show(line);
    else if (!radio_pending.live || priority >= radio_pending.priority) { radio_pending = line; radio_pending.live = 1; radio_pending_t = radio_now; }
}

static void radio_tick(float dt) {
    radio_now += dt;
    if (radio_pending.live && radio_now - radio_cur.born >= RADIO_HOLD) {
        if (radio_now - radio_pending_t < 4.0f) radio_show(radio_pending);
        radio_pending.live = 0;
    }
    if (radio_cur.live && radio_now - radio_cur.born > RADIO_LIFE) radio_cur.live = 0;
}

static void radio_draw(void) {
    if (!g_radio_enabled || !radio_cur.live) return;
    int W = GetScreenWidth(), H = GetScreenHeight();
    float age = radio_now - radio_cur.born;
    float a = vclampf(age / 0.12f, 0, 1) * vclampf((RADIO_LIFE - age) / 0.45f, 0, 1);
    int tw = MeasureText(radio_cur.tag, 14), mw = MeasureText(radio_cur.text, 17);
    int total = tw + mw + 46, x = (W - total) / 2, y = H - 52;
    DrawRectangle(x, y, total, 30, (Color){ 6, 12, 20, (unsigned char)(185 * a) });
    DrawRectangle(x, y, tw + 20, 30, Fade(radio_cur.col, .92f * a));
    DrawText(radio_cur.tag, x + 10, y + 8, 14, (Color){ 8, 14, 22, (unsigned char)(255 * a) });
    DrawText(radio_cur.text, x + tw + 32, y + 6, 17, Fade(RAYWHITE, a));
    for (int k = 0; k < 5; k++) {          /* carrier meter while the line is "being spoken" */
        float level = age < 1.4f ? 3.0f + 8.0f * fabsf(sinf(age * (17.0f + k * 5.3f) + k)) : 2.0f;
        DrawRectangle(x + total + 5 + k * 5, y + 15 - (int)(level * .5f), 3, (int)level, Fade(radio_cur.col, .85f * a));
    }
}

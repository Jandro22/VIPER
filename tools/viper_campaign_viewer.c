/* viper_campaign_viewer.c - 2D tactical war map for the Pocket BMS campaign (core/src/viper_campaign.c), raylib.
 *
 *   viper_campaign_viewer.exe [--seed N] [--side blue|red] [--shot out.png --minutes M]
 *
 * Space pause | 1-5 time 1x / 10x / 60x / 600x / 3600x | Q/A W/S E/D own PAK sliders west / centre / east
 * | left-click an objective or battalion = inspect | right-click an enemy one = frag a package on it | R new war (next seed)
 * | Tab = play the other side.  Blue holds the south, Red the north; the river runs across the middle. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "raylib.h"
#include "viper_campaign.h"

static ViperCampaign C;
static const float SPEEDS[5] = { 1, 10, 60, 600, 3600 };
static const Color BLUE_C = { 80, 160, 255, 255 }, RED_C = { 255, 90, 80, 255 };
static int MX0 = 20, MY0 = 20, MS = 760;                    /* map rectangle: 150 x 150 km */

static Vector2 W2S(float x, float y) { return (Vector2){ MX0 + x / 150.0f * MS, MY0 + (150.0f - y) / 150.0f * MS }; }
static Color side_col(int s) { return s == VC_BLUE ? BLUE_C : RED_C; }
static Color fade(Color c, float a) { c.a = (unsigned char)(255 * a); return c; }

static void draw_obj(int i, int sel) {
    const VcObjective* o = &C.obj[i];
    Vector2 p = W2S(o->x, o->y);
    Color c = side_col(o->owner);
    float k = 0.35f + 0.65f * o->status / 100.0f;
    Color f = (Color){ (unsigned char)(c.r * k), (unsigned char)(c.g * k), (unsigned char)(c.b * k), 255 };
    switch (o->type) {
    case VO_AIRBASE: DrawRectangle((int)p.x - 9, (int)p.y - 3, 18, 6, f); DrawRectangle((int)p.x - 3, (int)p.y - 9, 6, 18, f); break;
    case VO_SAM: DrawTriangle((Vector2){ p.x, p.y - 9 }, (Vector2){ p.x - 8, p.y + 6 }, (Vector2){ p.x + 8, p.y + 6 }, f);
        if (o->status > 30) DrawCircleLinesV(p, 35.0f / 150.0f * MS, fade(c, C.time < o->suppressed_until ? 0.15f : 0.45f)); break;
    case VO_FACTORY: DrawRectangle((int)p.x - 7, (int)p.y - 7, 14, 14, f); DrawRectangle((int)p.x + 3, (int)p.y - 12, 3, 6, f); break;
    case VO_POWER: DrawPoly(p, 6, 9, 0, f); DrawText("P", (int)p.x - 3, (int)p.y - 6, 12, BLACK); break;
    case VO_DEPOT: DrawRectangleLines((int)p.x - 7, (int)p.y - 7, 14, 14, f); DrawRectangle((int)p.x - 4, (int)p.y - 4, 8, 8, f); break;
    case VO_BRIDGE: DrawRectangle((int)p.x - 10, (int)p.y - 4, 20, 8, o->status < 40 ? DARKGRAY : f); if (o->status < 40) DrawText("X", (int)p.x - 4, (int)p.y - 8, 16, RED); break;
    case VO_CITY: DrawCircleV(p, o->capital ? 11.0f : 8.0f, f); if (o->capital) DrawCircleLinesV(p, 14, YELLOW); break;
    case VO_RADAR: DrawCircleLinesV(p, 7, f); DrawLineV(p, (Vector2){ p.x + 7 * cosf(C.time * 0.2f), p.y + 7 * sinf(C.time * 0.2f) }, f); break;
    default: DrawCircleV(p, 5, f);
    }
    if (o->capture > 0) DrawRing(p, 13, 16, 0, 360 * o->capture / 60.0f, 24, YELLOW);
    if (sel) DrawCircleLinesV(p, 18, WHITE);
}

static int bn_screen(int k, Vector2* out) {
    const VcBattalion* b = &C.bn[k];
    if (!b->alive) return 0;
    float x = C.obj[b->node].x, y = C.obj[b->node].y;
    if (b->progress > 0) {
        int l = viper_campaign_neighbor(&C, b->node, b->next);
        float t = l >= 0 ? fminf(1.0f, b->progress / C.link[l].km) : 0.0f;
        x += (C.obj[b->next].x - x) * t; y += (C.obj[b->next].y - y) * t;
    }
    int slot = 0;                                                    /* fan out battalions standing on one node */
    for (int j = 0; j < k; j++) if (C.bn[j].alive && C.bn[j].node == b->node && C.bn[j].progress <= 0 && b->progress <= 0) slot++;
    Vector2 p = W2S(x, y);
    p.x += 14 + slot * 16; p.y += 10;
    *out = p; return 1;
}

static void draw_bn(int k, int sel) {
    const VcBattalion* b = &C.bn[k];
    Vector2 p;
    if (!bn_screen(k, &p)) return;
    Color c = side_col(b->side);
    DrawRectangle((int)p.x - 7, (int)p.y - 5, 14, 10, fade(c, 0.35f));
    DrawRectangleLines((int)p.x - 7, (int)p.y - 5, 14, 10, c);
    DrawLine((int)p.x - 7, (int)p.y - 5, (int)p.x + 7, (int)p.y + 5, c); DrawLine((int)p.x - 7, (int)p.y + 5, (int)p.x + 7, (int)p.y - 5, c);
    DrawRectangle((int)p.x - 7, (int)p.y + 7, (int)(14 * b->strength / 100), 2, GREEN);
    DrawRectangle((int)p.x - 7, (int)p.y + 10, (int)(14 * b->supply / 100), 2, ORANGE);
    if (b->dug_in) DrawRectangleLines((int)p.x - 9, (int)p.y - 7, 18, 14, GRAY);
    if (sel) DrawCircleLinesV(p, 12, WHITE);
}

static void draw_flights(void) {
    for (int i = 0; i < VC_MAX_FLIGHT; i++) {
        const VcFlight* f = &C.flight[i];
        if (!f->active) continue;
        Vector2 p = W2S(f->x, f->y), t = W2S(f->tx, f->ty);
        Color c = side_col(f->side);
        if (f->state != VF_RTB) DrawLineEx(p, t, 1, fade(c, 0.35f));
        DrawTriangle((Vector2){ p.x, p.y - 6 }, (Vector2){ p.x - 5, p.y + 5 }, (Vector2){ p.x + 5, p.y + 5 }, c);
        DrawText(TextFormat("%s %d", viper_campaign_mission_name(f->mission), f->aircraft), (int)p.x + 7, (int)p.y - 6, 10, c);
    }
}

static int pick(Vector2 m, int* is_bn) {
    int best = -1; float bd = 14.0f;
    for (int k = 0; k < C.n_bn; k++) { Vector2 p; if (bn_screen(k, &p)) { float d = hypotf(p.x - m.x, p.y - m.y); if (d < bd) { bd = d; best = k; *is_bn = 1; } } }
    for (int i = 0; i < C.n_obj; i++) { Vector2 p = W2S(C.obj[i].x, C.obj[i].y); float d = hypotf(p.x - m.x, p.y - m.y); if (d < bd) { bd = d; best = i; *is_bn = 0; } }
    return best;
}

static void panel(int side, int sel, int sel_bn, int speed_i, int paused) {
    int x = MX0 + MS + 20, y = 20;
    #define T(col, ...) do { DrawText(TextFormat(__VA_ARGS__), x, y, 18, col); y += 22; } while (0)
    int day = (int)(C.time / 1440), hh = ((int)C.time % 1440) / 60, mm = (int)C.time % 60;
    T(RAYWHITE, "Day %d  %02d:%02d   %s%gx", day + 1, hh, mm, paused ? "PAUSED " : "", SPEEDS[speed_i]);
    T(side_col(side), "You command %s (Tab to switch)", side ? "RED" : "BLUE");
    if (C.winner >= 0) T(YELLOW, "%s WINS THE WAR", C.winner ? "RED" : "BLUE");
    y += 6;
    for (int s = 0; s < 2; s++) {
        int ac = 0, rdy = 0, bns = 0; float str = 0;
        for (int k = 0; k < C.n_sqn; k++) if (C.sqn[k].side == s) { ac += C.sqn[k].aircraft; rdy += C.sqn[k].ready; }
        for (int k = 0; k < C.n_bn; k++) if (C.bn[k].alive && C.bn[k].side == s) { bns++; str += C.bn[k].strength; }
        T(side_col(s), "%s: supply %3.0f/h  aircraft %d (%d ready)  lost %d (%d to SAMs)", s ? "Red " : "Blue", C.production[s], ac, rdy, C.aircraft_lost[s], C.lost_to_sam[s]);
        T(side_col(s), "      sorties %d  air kills %d  battalions %d (%.0f%% avg)", C.sorties[s], C.kills_air[s], bns, bns ? str / bns : 0.0f);
    }
    y += 6;
    static const char* PK[VC_PAKS] = { "West  (Q/A)", "Centre (W/S)", "East  (E/D)" };
    for (int p = 0; p < VC_PAKS; p++) {
        DrawText(PK[p], x, y, 16, LIGHTGRAY);
        DrawRectangleLines(x + 120, y + 2, 200, 12, GRAY);
        DrawRectangle(x + 120, y + 2, (int)(200 * C.pak_weight[side][p]), 12, side_col(side));
        y += 20;
    }
    y += 8;
    if (sel >= 0 && !sel_bn) {
        const VcObjective* o = &C.obj[sel];
        T(side_col(o->owner), "%s  (%s, PAK %d)", o->name, viper_campaign_type_name(o->type), o->pak);
        T(LIGHTGRAY, "status %.0f%%  supply %.0f  garrison %.0f  route %s", o->status, o->supply, o->garrison, o->hops >= 0 ? TextFormat("%d hops", o->hops) : "CUT OFF");
    } else if (sel >= 0) {
        const VcBattalion* b = &C.bn[sel];
        T(side_col(b->side), "%s at %s", b->name, C.obj[b->node].name);
        T(LIGHTGRAY, "strength %.0f%%  supply %.0f%%  %s  -> %s", b->strength, b->supply, b->dug_in ? "dug in" : "", C.obj[b->dest].name);
    }
    y += 6;
    T(LIGHTGRAY, "Air tasking order:");
    for (int p = 0; p < VC_MAX_PKG && y < 560; p++) {
        const VcPackage* k = &C.pkg[p];
        if (!k->active) continue;
        const char* tgt = k->target_bn >= 0 ? C.bn[k->target_bn].name : C.obj[k->target_obj].name;
        char fl[64] = "";
        for (int i = 0; i < 4; i++) if (k->flight[i] >= 0) { const VcFlight* f = &C.flight[(int)k->flight[i]]; strncat(fl, TextFormat(" %s%d", viper_campaign_mission_name(f->mission), f->aircraft), sizeof fl - strlen(fl) - 1); }
        DrawText(TextFormat("#%d %s -> %s TOT %02d:%02d %s", p, k->side ? "R" : "B", tgt, ((int)k->tot % 1440) / 60, (int)k->tot % 60, fl), x, y, 14, side_col(k->side)); y += 16;
    }
    y = 580;
    T(LIGHTGRAY, "Events:");
    for (int i = 0; i < 12 && i < C.n_log; i++) {
        const VcEvent* e = &C.log[(C.log_head - 1 - i + VC_LOG) % VC_LOG];
        DrawText(TextFormat("d%d %02d:%02d %s", (int)(e->t / 1440) + 1, ((int)e->t % 1440) / 60, (int)e->t % 60, e->text), x, y, 14, fade(side_col(e->side), 1.0f - i * 0.06f)); y += 16;
    }
    DrawText("Space pause | 1-5 speed | Q/A W/S E/D priorities | LMB inspect | RMB frag on enemy target | Tab side | R new war", 20, GetScreenHeight() - 22, 14, GRAY);
}

int main(int argc, char** argv) {
    unsigned seed = 1; int side = VC_BLUE; const char* shot = NULL; float shot_min = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--side") && i + 1 < argc) side = !strcmp(argv[++i], "red");
        else if (!strcmp(argv[i], "--shot") && i + 1 < argc) shot = argv[++i];
        else if (!strcmp(argv[i], "--minutes") && i + 1 < argc) shot_min = (float)atof(argv[++i]);
    }
    viper_campaign_init(&C, seed);
    if (shot) viper_campaign_step(&C, shot_min);
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE | 0);
    InitWindow(1560, 820, "VIPER - Pocket BMS war map");
    SetTargetFPS(60);
    int paused = 0, speed_i = 2, sel = -1, sel_bn = 0; float acc = 0;
    while (!WindowShouldClose()) {
        float dt = GetFrameTime();
        if (IsKeyPressed(KEY_SPACE)) paused = !paused;
        for (int k = 0; k < 5; k++) if (IsKeyPressed(KEY_ONE + k)) speed_i = k;
        if (IsKeyPressed(KEY_TAB)) side = 1 - side;
        if (IsKeyPressed(KEY_R)) { viper_campaign_init(&C, ++seed); sel = -1; }
        const int up[3] = { KEY_Q, KEY_W, KEY_E }, dn[3] = { KEY_A, KEY_S, KEY_D };
        for (int p = 0; p < VC_PAKS; p++) {
            if (IsKeyDown(up[p])) viper_campaign_set_pak(&C, side, p, C.pak_weight[side][p] + dt * 0.5f);
            if (IsKeyDown(dn[p])) viper_campaign_set_pak(&C, side, p, C.pak_weight[side][p] - dt * 0.5f);
        }
        Vector2 m = GetMousePosition();
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) { int b = 0; sel = pick(m, &b); sel_bn = b; }
        if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) {
            int b = 0, t = pick(m, &b);
            if (t >= 0) viper_campaign_frag(&C, side, b ? -1 : t, b ? t : -1);     /* refused (own target, no aircraft) = nothing happens */
        }
        if (!paused && C.winner < 0 && !shot) {
            acc += dt * SPEEDS[speed_i] / 60.0f;                                /* real seconds -> game minutes */
            int n = (int)acc; acc -= n;
            if (n > 0) viper_campaign_step(&C, (float)n);
        }
        BeginDrawing();
        ClearBackground((Color){ 14, 22, 30, 255 });
        DrawRectangle(MX0, MY0, MS, MS, (Color){ 26, 40, 32, 255 });
        for (int g = 0; g <= 150; g += 25) {                                     /* 25 km grid */
            Vector2 a = W2S((float)g, 0), b = W2S((float)g, 150); DrawLineV(a, b, (Color){ 40, 58, 48, 255 });
            a = W2S(0, (float)g); b = W2S(150, (float)g); DrawLineV(a, b, (Color){ 40, 58, 48, 255 });
        }
        DrawLineEx(W2S(0, 75), W2S(150, 75), 5, (Color){ 50, 90, 150, 255 });  /* the river */
        DrawLineV(W2S(55, 0), W2S(55, 150), (Color){ 70, 70, 70, 120 }); DrawLineV(W2S(95, 0), W2S(95, 150), (Color){ 70, 70, 70, 120 });
        for (int l = 0; l < C.n_link; l++) {
            const VcLink* L = &C.link[l];
            const VcObjective *a = &C.obj[L->a], *b = &C.obj[L->b];
            int cut = (a->type == VO_BRIDGE && a->status < 40) || (b->type == VO_BRIDGE && b->status < 40);
            Color c = cut ? (Color){ 150, 40, 40, 255 } : (a->owner == b->owner ? fade(side_col(a->owner), 0.45f) : (Color){ 200, 200, 120, 160 });
            DrawLineEx(W2S(a->x, a->y), W2S(b->x, b->y), L->rail ? 3 : 1.5f, c);
        }
        for (int i = 0; i < C.n_obj; i++) draw_obj(i, sel == i && !sel_bn);
        for (int k = 0; k < C.n_bn; k++) draw_bn(k, sel == k && sel_bn);
        draw_flights();
        for (int i = 0; i < C.n_obj; i++) { Vector2 p = W2S(C.obj[i].x, C.obj[i].y); DrawText(C.obj[i].name, (int)p.x - 20, (int)p.y - 22, 10, fade(RAYWHITE, 0.6f)); }
        panel(side, sel, sel_bn, speed_i, paused);
        EndDrawing();
        static int frames; if (shot && ++frames == 4) { TakeScreenshot(shot); break; }
    }
    CloseWindow();
    return 0;
}

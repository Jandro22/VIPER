/* test_terrain_los.c - terrain line of sight on the Isle of Man (core/data/isle_of_man.vmap).
 *
 *   1. Snaefell (617 m) masks two low aircraft either side of it, for the radar and for the IR / visual sensors, inside a
 *      real episode; the same aircraft see each other once they climb above it.
 *   2. the curved Earth: two aircraft 60 km apart over open sea are below each other's radar horizon at 50 m and in view at
 *      300 m (4/3 Earth: each 50 m aircraft sees about 29 km).
 *   3. the exact check against the original 32-sample check on long rays that graze the summit, and the cost of a check.
 * Run from the repository root: build\test_terrain_los.exe */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "viper_env.h"
#include "viper_sim.h"
#include "viper_math.h"
#include "viper_dynamics.h"
#include "viper_dlz_lut.h"
#include "viper_vmap.h"

static int fails;
#define CHECK(c, ...) do { int ok_ = (c); printf("  %s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); fails += !ok_; } while (0)

static void place(ViperEnv* e, int i, float x, float y, float alt, float hdg) {
    JetState* j = &e->jets[i];
    j->rb.pos = v3(x, y, -alt);
    j->rb.q = qfrom_euler(0.0f, 0.0f, hdg);
    j->rb.vel = v3(250.0f * cosf(hdg), 250.0f * sinf(hdg), 0.0f);
    j->yaw = hdg; j->alive = 1; j->radar_on = 1;
    j->agl = alt - viper_ground_height(&e->world, x, y);
}

int main(void) {
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { printf("DLZ table missing\n"); return 1; }
    viper_terrain_pool_init();
    if (!viper_vmap_load("core/data/isle_of_man.vmap")) { printf("core/data/isle_of_man.vmap missing\n"); return 1; }
    const ViperRealTerrain* R = viper_real_terrain();
    int pk = 0;
    for (int i = 1; i < R->n * R->n; i++) if (R->h[i] > R->h[pk]) pk = i;
    const float px = R->x0 + (pk / R->n) * R->cell, py = R->y0 + (pk % R->n) * R->cell, ph = R->h[pk];
    printf("Snaefell: %.0f m at %+.1f km N, %+.1f km E\n", ph, px / 1000, py / 1000);

    static ViperEnv e;
    float obs[VIPER_OBS_DIM], rew[1]; unsigned char mask[VIPER_MASK_DIM], term[1], trunc[1]; int32_t act[VIPER_ACT_BRANCHES];
    memset(&e, 0, sizeof e);
    e.observations = obs; e.masks = mask; e.actions = act; e.rewards = rew; e.terminals = term; e.truncations = trunc;
    viper_env_init(&e, 4242u, 1, SCEN_BVR, 2);
    e.use_vmap = 1; e.dr_scale = 0.0f; e.next_episode_seed = 4242u; e.next_episode_level = 2; viper_env_reset(&e);
    printf("[episode over the island]\n");
    CHECK(e.world.terrain_id == VIPER_TERRAIN_REAL && e.world.los_mode == 1, "the episode flies over the island with exact line of sight");
    int red = -1;
    for (int i = 0; i < e.n_jets; i++) if (e.jets[i].team == 1) { red = i; break; }
    for (int i = 0; i < e.n_jets; i++) if (i != 0 && i != red) e.jets[i].alive = 0;
    CHECK(red > 0, "a red jet to look at (jet %d)", red);

    /* west and east of the summit, low (in the valleys either side), pointing at each other */
    const float d_radar = 6000.0f, d_ir = 2500.0f;
    float low = 0.0f;
    for (int s = -1; s <= 1; s += 2) for (float d = d_ir; d <= d_radar; d += d_radar - d_ir)
        low = fmaxf(low, viper_ground_height(&e.world, px, py + s * d));
    low += 60.0f;                                                       /* 60 m above the higher of the four spots */
    printf("  low pass at %.0f m (summit %.0f m)\n", low, ph);
    CHECK(low < ph - 50.0f, "the low pass is below the summit");

    /* radar, 12 km apart across the summit */
    place(&e, 0, px, py - d_radar, low, 1.5708f); place(&e, red, px, py + d_radar, low, -1.5708f);
    viper_sensors_update(&e);
    CHECK(!(e.trk_own[0] >> red & 1ull), "radar: Snaefell hides the red jet 12 km away, both at %.0f m", low);
    CHECK(!viper_radar_sees(&e, 0, e.jets[red].rb.pos, e.jets[red].rb.vel, 4.0f), "radar: no return through the hill");
    place(&e, 0, px, py - d_radar, ph + 600.0f, 1.5708f); place(&e, red, px, py + d_radar, ph + 600.0f, -1.5708f);
    viper_sensors_update(&e);
    CHECK((e.trk_own[0] >> red & 1ull) != 0, "radar: in view 600 m above the summit");

    /* IR / visual, 5 km apart, radar off */
    place(&e, 0, px, py - d_ir, low, 1.5708f); place(&e, red, px, py + d_ir, low, -1.5708f);
    e.jets[0].radar_on = 0;
    viper_sensors_update(&e);
    CHECK(!(e.trk_own[0] >> red & 1ull), "IR / visual: Snaefell hides the red jet 5 km away");
    place(&e, 0, px, py - d_ir, ph + 600.0f, 1.5708f); place(&e, red, px, py + d_ir, ph + 600.0f, -1.5708f);
    e.jets[0].radar_on = 0;
    viper_sensors_update(&e);
    CHECK((e.trk_own[0] >> red & 1ull) != 0, "IR / visual: in view above the summit");

    /* a SAM battery west of the summit, on the highest spot 3-8 km out that is still 100 m below it (so nothing close by
     * masks it), against a low jet east of the summit (the battery's own targeting check) */
    float sy = py - 3000.0f, sh = -1.0f;
    for (float d = 3000.0f; d <= 8000.0f; d += 40.0f) {
        float g = viper_ground_height(&e.world, px, py - d);
        if (g > sh && g < ph - 100.0f) { sh = g; sy = py - d; }
    }
    Vec3 site = v3(px, sy, -(sh + 12.0f));
    printf("  SAM site %.0f m, %.1f km west of the summit\n", sh, (py - sy) / 1000);
    CHECK(!viper_los_clear(&e.world, site, v3(px, py + d_radar, -low)), "SAM radar: no track through the hill");
    CHECK(viper_los_clear(&e.world, site, v3(px, py + d_radar, -(ph + 1500.0f))), "SAM radar: tracks the jet once it climbs");

    printf("[curved Earth, open sea 40 km south of the island]\n");
    Vec3 a50 = v3(-40000.0f, -30000.0f, -50.0f), b50 = v3(-40000.0f, 30000.0f, -50.0f);
    Vec3 a300 = v3(-40000.0f, -30000.0f, -300.0f), b300 = v3(-40000.0f, 30000.0f, -300.0f);
    CHECK(viper_ground_height(&e.world, -40000.0f, 0.0f) < 0.5f, "open sea there");
    CHECK(!viper_los_clear(&e.world, a50, b50), "radar: 60 km apart at 50 m, below each other's horizon (about 29 km each)");
    CHECK(viper_los_clear(&e.world, a300, b300), "radar: 60 km apart at 300 m, in view");
    CHECK(!viper_los_clear_k(&e.world, v3(-40000.0f, -28000.0f, -50.0f), v3(-40000.0f, 28000.0f, -50.0f), VIPER_K_OPTIC) &&
          viper_los_clear(&e.world, v3(-40000.0f, -28000.0f, -50.0f), v3(-40000.0f, 28000.0f, -50.0f)),
          "56 km apart at 50 m: inside the radar horizon (4/3 Earth), beyond the optical one (7/6 Earth)");
    ViperWorld legacy = e.world; legacy.los_mode = 0;
    CHECK(viper_los_clear(&legacy, a50, b50), "the original check (los_mode 0) has no horizon: same pair in view");

    printf("[exact against the original 32-sample check, rays grazing the summit]\n");
    int both = 0, only_exact = 0, only_legacy = 0, n = 0;
    for (int k = 0; k < 400; k++) {
        float ang = 0.0157f * k, L = 20000.0f + 150.0f * (k % 300), off = 0.05f + 0.9f * (float)((k * 37) % 100) / 100.0f;
        Vec3 a = v3(px - cosf(ang) * L * off, py - sinf(ang) * L * off, -(ph - 15.0f + (k % 5) * 10.0f));
        Vec3 b = v3(px + cosf(ang) * L * (1.0f - off), py + sinf(ang) * L * (1.0f - off), a.z);
        int ex = viper_los_clear(&e.world, a, b), lg = viper_los_clear(&legacy, a, b);
        n++; both += ex == lg; only_exact += !ex && lg; only_legacy += ex && !lg;
    }
    printf("  %d rays: agree %d, blocked only by the exact check %d, only by the original %d\n", n, both, only_exact, only_legacy);
    CHECK(only_exact > 0, "the exact check catches summit crossings the 32-sample check steps over");

    clock_t c0 = clock(); int clear = 0; uint32_t s = 12345u;
    for (int k = 0; k < 200000; k++) {
        s = s * 1664525u + 1013904223u; float x0 = ((s >> 8) & 0xFFFF) / 65535.0f * 50000.0f - 25000.0f;
        s = s * 1664525u + 1013904223u; float y0 = ((s >> 8) & 0xFFFF) / 65535.0f * 50000.0f - 25000.0f;
        s = s * 1664525u + 1013904223u; float x1 = ((s >> 8) & 0xFFFF) / 65535.0f * 50000.0f - 25000.0f;
        s = s * 1664525u + 1013904223u; float y1 = ((s >> 8) & 0xFFFF) / 65535.0f * 50000.0f - 25000.0f;
        s = s * 1664525u + 1013904223u; float z = 100.0f + ((s >> 8) & 0xFF) * 20.0f;
        clear += viper_los_clear(&e.world, v3(x0, y0, -z), v3(x1, y1, -(z + 500.0f)));
    }
    double us = 1e6 * (double)(clock() - c0) / CLOCKS_PER_SEC / 200000.0;
    printf("  random rays over the island at 100-5200 m: %.1f%% clear, %.2f us per check\n", clear / 2000.0, us);
    CHECK(us < 50.0, "a check costs under 50 us");

    printf("TERRAIN LOS: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

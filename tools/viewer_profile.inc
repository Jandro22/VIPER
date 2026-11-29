/* viewer_profile.inc - included by viewer_game.inc: best rank, fastest win and win streak per mode, plus the music volume,
 * saved next to the executable in viper_profile.cfg (override the path with VIPER_PROFILE).  Automated runs (--shot,
 * --stress, --test-transitions) never write it. */
enum { RANK_NONE = -1, RANK_C = 0, RANK_B, RANK_A, RANK_S };
static const char* RANK_NAMES[4] = { "C", "B", "A", "S" };
typedef struct { int rank; float best_time; int streak, best_streak, wins, sorties; } ModeRecord;
static ModeRecord g_profile[MODE_COUNT];
static int g_profile_writable = 1;
static float g_vol_music = 0.6f;
static int g_fullscreen, g_skip_brief;
static const char* PROFILE_KEYS[MODE_COUNT] = { "wvr", "bvr", "gauntlet", "furball" };

static const char* profile_path(void) {
    static char path[1024];
    const char* o = getenv("VIPER_PROFILE");
    if (o && o[0]) snprintf(path, sizeof path, "%s", o);
    else snprintf(path, sizeof path, "%sviper_profile.cfg", GetApplicationDirectory());
    return path;
}

static void profile_clear(void) {
    memset(g_profile, 0, sizeof g_profile);
    for (int m = 0; m < MODE_COUNT; m++) g_profile[m].rank = RANK_NONE;
}

static void profile_load(void) {
    profile_clear();
    FILE* f = fopen(profile_path(), "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        char key[32]; ModeRecord r; float v;
        if (sscanf(line, "music %f", &v) == 1) { if (v >= 0.0f && v <= 1.0f) g_vol_music = v; continue; }
        if (sscanf(line, "fullscreen %f", &v) == 1) { g_fullscreen = v > 0.5f; continue; }
        if (sscanf(line, "skip_brief %f", &v) == 1) { g_skip_brief = v > 0.5f; continue; }
        if (sscanf(line, "%31s rank=%d best_time=%f streak=%d best_streak=%d wins=%d sorties=%d", key, &r.rank, &r.best_time,
                   &r.streak, &r.best_streak, &r.wins, &r.sorties) != 7) continue;
        if (r.rank < RANK_NONE || r.rank > RANK_S || !(r.best_time >= 0.0f) || r.streak < 0 || r.wins < 0 || r.sorties < 0) continue;
        for (int m = 0; m < MODE_COUNT; m++) if (!strcmp(key, PROFILE_KEYS[m])) g_profile[m] = r;
    }
    fclose(f);
}

static void profile_save(void) {
    if (!g_profile_writable) return;
    FILE* f = fopen(profile_path(), "w");
    if (!f) { fprintf(stderr, "profile: cannot write %s\n", profile_path()); return; }
    fprintf(f, "# VIPER showcase profile\nmusic %.2f\nfullscreen %d\nskip_brief %d\n", g_vol_music, g_fullscreen, g_skip_brief);
    for (int m = 0; m < MODE_COUNT; m++) {
        const ModeRecord* r = &g_profile[m];
        fprintf(f, "%s rank=%d best_time=%.2f streak=%d best_streak=%d wins=%d sorties=%d\n", PROFILE_KEYS[m], r->rank,
                r->best_time, r->streak, r->best_streak, r->wins, r->sorties);
    }
    fclose(f);
}

/* one finished player sortie; returns 1 if the rank or the fastest time improved */
static int profile_record(int mode, int rank, int won, float time_s) {
    ModeRecord* r = &g_profile[mode];
    int improved = 0;
    r->sorties++;
    if (rank > r->rank) { r->rank = rank; improved = 1; }
    if (won) {
        r->wins++; r->streak++;
        if (r->streak > r->best_streak) r->best_streak = r->streak;
        if (r->best_time <= 0.0f || time_s < r->best_time) { r->best_time = time_s; improved = 1; }
    } else r->streak = 0;
    profile_save();
    return improved;
}

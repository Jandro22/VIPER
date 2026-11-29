/* viper_audio.h - the showcase viewer's sound (raylib audio), included by viper_viewer.c after the simulator globals.
 * Every sound is compiled into the executable (tools/gen_sfx.py writes assets/sfx/, tools/embed_assets.py packs them); a file
 * with the same name in an assets/sfx/ folder beside the executable or in the working directory replaces the built-in one:
 *   loops    engine_loop, ab_loop (afterburner + G buffet), cannon (M61), ir_growl, ir_lock, rwr_launch, wind_rush (cloud dive),
 *            music_pad and music_pulse (ambience and tension; the Music / Ambience slider)
 *   one-shot missile_launch, explosion (delayed by distance / speed of sound), flare, rwr_search, whoosh (missile fly-by),
 *            radio_click (squelch before every radio line), player_hit (immediate, full volume, never attenuated)
 * The listener is the camera; one-shots use sound aliases so several can overlap, with distance attenuation and pan. */
#include <math.h>
#include "viper_sfx_data.h"

enum { SL_HUM = 0, SL_RUMBLE, SL_GUN, SL_GROWL, SL_LOCK, SL_LAUNCHWARN, SL_REPLAY, SL_WIND, SL_PAD, SL_PULSE, SL_N };
enum { SO_LAUNCH = 0, SO_BOOM, SO_FLARE, SO_SEARCH, SO_WHOOSH, SO_UI_HOVER, SO_UI_CLICK, SO_UI_CONFIRM, SO_RADIO, SO_PLAYER_HIT, SO_N };
#define SO_VOICES 6
static const char* SL_FILES[SL_N] = { "engine_loop", "ab_loop", "cannon", "ir_growl", "ir_lock", "rwr_launch", "replay_hum", "wind_rush", "music_pad", "music_pulse" };
static const char* SO_FILES[SO_N] = { "missile_launch", "explosion", "flare", "rwr_search", "whoosh", "ui_hover", "ui_click", "ui_confirm", "radio_click", "player_hit" };
static Music au_loop[SL_N]; static int au_loop_ok[SL_N];
static Sound au_base[SO_N], au_voice[SO_N][SO_VOICES]; static int au_ok[SO_N], au_next[SO_N];
static int au_ready;
static int au_from_memory, au_from_disk, au_missing;      /* where the streams came from (reported by --selftest) */
static float g_vol_master, g_vol_sfx;          /* set by audio_init */
static int au_seeker_state;
static float au_seeker_chirp;
typedef struct { float t; Vec3 pos; int kind; float pitch; } AuEvent;
static AuEvent au_q[32]; static int au_qn;
static int au_was_active[VIPER_MAX_MISSILES], au_whooshed[VIPER_MAX_MISSILES], au_cm[VIPER_MAX_JETS], au_gun[VIPER_MAX_JETS], au_rwr_n, au_primed;
static float au_gun_t[VIPER_MAX_JETS], au_prev_mach[VIPER_MAX_JETS];
static unsigned int au_hit_serial;

/* a local override, else the built-in copy: returns 1 with `path` set for a file, 2 with *mem set for embedded data */
static int au_source(const char* name, char* path, size_t cap, const ViperSfx** mem) {
    const char* roots[2] = { GetApplicationDirectory(), "" };
    for (int r = 0; r < 2; r++) for (int ext = 0; ext < 2; ext++) {
        snprintf(path, cap, "%sassets/sfx/%s.%s", roots[r], name, ext ? "ogg" : "wav");
        if (FileExists(path)) return 1;
    }
    for (int k = 0; k < VIPER_SFX_COUNT; k++) if (!strcmp(VIPER_SFX[k].name, name)) { *mem = &VIPER_SFX[k]; return 2; }
    return 0;
}

static void audio_init(void) {
    g_vol_master = 0.8f; g_vol_sfx = 1.0f;
    InitAudioDevice();
    if (!IsAudioDeviceReady()) { fprintf(stderr, "audio: no output device, sound off\n"); return; }
    char path[1200];
    for (int k = 0; k < SL_N; k++) {
        const ViperSfx* mem = NULL;
        int from = au_source(SL_FILES[k], path, sizeof path, &mem);
        if (from == 1) au_loop[k] = LoadMusicStream(path);
        else if (from == 2) au_loop[k] = LoadMusicStreamFromMemory(".wav", mem->data, mem->size);
        au_loop_ok[k] = from && IsMusicValid(au_loop[k]);
        if (au_loop_ok[k]) { au_loop[k].looping = true; SetMusicVolume(au_loop[k], 0.0f); PlayMusicStream(au_loop[k]); au_from_memory += from == 2; au_from_disk += from == 1; }
        else { au_missing++; fprintf(stderr, "audio: missing %s\n", SL_FILES[k]); }
    }
    for (int k = 0; k < SO_N; k++) {
        const ViperSfx* mem = NULL;
        int from = au_source(SO_FILES[k], path, sizeof path, &mem);
        if (from == 1) au_base[k] = LoadSound(path);
        else if (from == 2) { Wave w = LoadWaveFromMemory(".wav", mem->data, mem->size); au_base[k] = LoadSoundFromWave(w); UnloadWave(w); }
        au_ok[k] = from && IsSoundValid(au_base[k]);
        if (au_ok[k]) { for (int v = 0; v < SO_VOICES; v++) au_voice[k][v] = LoadSoundAlias(au_base[k]); au_from_memory += from == 2; au_from_disk += from == 1; }
        else { au_missing++; fprintf(stderr, "audio: missing %s\n", SO_FILES[k]); }
    }
    au_ready = 1;
}

static void audio_unload(void) {
    if (!au_ready) return;
    for (int k = 0; k < SL_N; k++) if (au_loop_ok[k]) UnloadMusicStream(au_loop[k]);
    for (int k = 0; k < SO_N; k++) if (au_ok[k]) { for (int v = 0; v < SO_VOICES; v++) UnloadSoundAlias(au_voice[k][v]); UnloadSound(au_base[k]); }
    CloseAudioDevice();
}

static void audio_reset(void) { memset(au_was_active, 0, sizeof(au_was_active)); memset(au_whooshed, 0, sizeof(au_whooshed)); au_qn = 0; au_primed = 0; au_hit_serial=g_hit_serial; au_seeker_state=0; au_seeker_chirp=0; }

/* listener-relative gain and pan for a world (NED) position */
static float au_gain(Vec3 p, Vector3 cam, float ref) { float d = Vector3Distance(ned2r(p), cam); return 1.0f / (1.0f + powf(d / ref, 1.3f)); }
static float au_pan(Vec3 p, Camera3D cam) {
    Vector3 f = norm3(Vector3Subtract(cam.target, cam.position)), r = norm3(Vector3CrossProduct(f, cam.up));
    float x = Vector3DotProduct(norm3(Vector3Subtract(ned2r(p), cam.position)), r);
    return 0.5f - 0.4f * x;                                          /* raylib: 0.5 centre, 1 left, 0 right */
}
static void au_play(int k, float vol, float pitch, float pan) {
    if (!au_ready || !au_ok[k] || vol < 0.01f) return;
    Sound s = au_voice[k][au_next[k]]; au_next[k] = (au_next[k] + 1) % SO_VOICES;
    SetSoundVolume(s, fminf(1.0f, vol * g_vol_sfx)); SetSoundPitch(s, pitch); SetSoundPan(s, pan); PlaySound(s);
}
static void audio_ui_hover(void) { au_play(SO_UI_HOVER, .20f, 1.0f, .5f); }
static void audio_ui_click(void) { au_play(SO_UI_CLICK, .34f, 1.0f, .5f); }
static void audio_ui_confirm(void) { au_play(SO_UI_CONFIRM, .4f, 1.0f, .5f); }
static void audio_radio_click(void) { au_play(SO_RADIO, .46f, 0.96f + 0.08f * (float)rand() / RAND_MAX, .5f); }
static void viewer_seeker_audio(int state) {
    if (state == 0) au_seeker_state = 0;
    else if (state == 1) {
        au_seeker_state = 1;
        if (au_seeker_chirp <= 0) {
            au_play(SO_SEARCH, 0.42f, 1.38f, 0.5f);
            au_seeker_chirp = 0.30f;
        }
    } else {
        if (au_seeker_state != 2) au_play(SO_SEARCH, 0.7f, 1.9f, 0.5f);
        au_seeker_state = 2;
    }
}
/* the player's own jet: at once, full volume, centred; its own voices, so no later effect or state change cuts it off */
static void audio_player_hit(int fatal) {
    au_play(SO_PLAYER_HIT, 1.0f, fatal ? 0.9f : 1.0f + 0.08f * (float)rand() / RAND_MAX, .5f);
    au_play(SO_BOOM, fatal ? 1.0f : 0.72f, fatal ? 0.78f : 1.3f, .5f);
}

static void audio_explosion(Vec3 pos, Vector3 cam) {               /* heard after the sound has travelled */
    if (au_qn < 32) au_q[au_qn++] = (AuEvent){ Vector3Distance(ned2r(pos), cam) / 343.0f, pos, SO_BOOM, 0.85f + 0.3f * (float)rand() / RAND_MAX };
}
static void au_loop_set(int k, float vol, float pitch) {
    if (!au_loop_ok[k]) return;
    SetMusicVolume(au_loop[k], fminf(1.0f, vol * g_vol_sfx)); SetMusicPitch(au_loop[k], pitch);
}

/* the score: a quiet pad everywhere, and a low pulse that tightens as a merge closes or a missile is on the way */
static float au_tension;
static void au_music(float dt, int me) {
    float want = 0.0f;
    if (g_state == ST_PLAYING && me >= 0 && me < env.n_jets && env.jets[me].alive) {
        int o = opponent_of(me);
        if (o >= 0) want = vclampf((3200.0f - v3len(v3sub(env.jets[o].rb.pos, env.jets[me].rb.pos))) / 2300.0f, 0.0f, 1.0f);
        for (int m = 0; m < VIPER_MAX_MISSILES; m++)
            if (env.missiles[m].active && env.missiles[m].team != env.jets[me].team && env.missiles[m].target == me) want = 1.0f;
    }
    au_tension += (want - au_tension) * (1.0f - expf(-dt / (want > au_tension ? 0.7f : 2.4f)));
    int front = g_state == ST_MENU || g_state == ST_DEBRIEF;
    float pad = front ? 0.55f : g_state == ST_PAUSED ? 0.18f : 0.24f + 0.10f * au_tension;
    float pulse = g_state == ST_PLAYING ? 0.55f * au_tension : front ? 0.07f : 0.0f;
    if (au_loop_ok[SL_PAD]) SetMusicVolume(au_loop[SL_PAD], vclampf(pad * g_vol_music, 0, 1));
    if (au_loop_ok[SL_PULSE]) { SetMusicVolume(au_loop[SL_PULSE], vclampf(pulse * g_vol_music, 0, 1)); SetMusicPitch(au_loop[SL_PULSE], 1.0f + 0.10f * au_tension); }
}

/* once per frame: me = the jet the camera follows (the player in a duel); active = simulation running */
static void audio_update(float dt, Camera3D cam, int me, int active) {
    if (!au_ready) return;
    SetMasterVolume(g_vol_master);
    for (int k = 0; k < SL_N; k++) if (au_loop_ok[k]) UpdateMusicStream(au_loop[k]);
    au_loop_set(SL_REPLAY,g_state == ST_REPLAY ? (active ? .05f : .16f) : 0.f,1);
    au_music(dt, me);
    /* delayed explosions: processed in every state, so a death or the kill camera never swallows one */
    for (int k = 0; k < au_qn; k++) {
        au_q[k].t -= dt;
        if (au_q[k].t <= 0) { au_play(au_q[k].kind, au_gain(au_q[k].pos, cam.position, 1500.0f) * 1.2f, au_q[k].pitch, au_pan(au_q[k].pos, cam)); au_q[k--] = au_q[--au_qn]; }
    }
    au_loop_set(SL_WIND, active || g_state == ST_REPLAY ? 0.85f * g_cloud_density : 0.0f, 0.9f + 0.22f * g_cloud_density);
    if (!active) { for (int k = 0; k < SL_REPLAY; k++) au_loop_set(k, 0, 1); return; }
    if (!au_primed) { for (int i = 0; i < VIPER_MAX_JETS; i++) { au_cm[i] = env.jets[i].cm_charges; au_gun[i] = env.jets[i].gun_rounds; au_prev_mach[i]=env.jets[i].mach; } au_primed = 1; }
    au_seeker_chirp -= dt;
    const JetState* j = &env.jets[me];
    if(me==0 && !g_spectate && au_hit_serial!=g_hit_serial) {
        au_play(SO_BOOM,.34f,1.55f,.5f);
        au_hit_serial=g_hit_serial;
    }
    for(int i=0;i<env.n_jets;i++) {
        if(i==me && au_prev_mach[i]<.995f && env.jets[i].mach>=.995f)
            au_play(SO_BOOM,.28f,.48f,.5f);
        au_prev_mach[i]=env.jets[i].mach;
    }
    /* engine and airframe */
    float pw = j->alive ? j->power : 0.0f, ab = j->alive ? j->ab : 0.0f, buffet = j->alive ? vclampf((j->nz - 4.0f) / 5.0f, 0, 1) : 0.0f;
    au_loop_set(SL_HUM, 0.25f + 0.35f * pw, 0.8f + 0.35f * pw + 0.1f * ab);
    au_loop_set(SL_RUMBLE, 0.75f * ab + 0.35f * buffet, 0.9f + 0.15f * ab);
    /* guns: any jet whose round count dropped recently, loudest wins */
    float gun_v = 0.0f;
    for (int i = 0; i < env.n_jets; i++) {
        if (env.jets[i].gun_rounds < au_gun[i]) au_gun_t[i] = 0.12f; else au_gun_t[i] -= dt;
        au_gun[i] = env.jets[i].gun_rounds;
        if (au_gun_t[i] > 0) gun_v = fmaxf(gun_v, i == me ? 0.9f : 0.9f * au_gain(env.jets[i].rb.pos, cam.position, 500.0f));
    }
    au_loop_set(SL_GUN, gun_v, 1.0f);
    /* launches, fly-bys, flares */
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (ms->active && !au_was_active[m] && ms->type != MSL_BOMB) { au_play(SO_LAUNCH, au_gain(ms->pos, cam.position, 700.0f), 0.9f + 0.2f * (float)rand() / RAND_MAX, au_pan(ms->pos, cam)); au_whooshed[m] = 0; }
        if (ms->active && !au_whooshed[m] && ms->owner != me && j->alive && v3len(v3sub(ms->pos, j->rb.pos)) < 350.0f) {
            float closing = -v3dot(v3sub(ms->vel, j->rb.vel), v3scale(v3sub(j->rb.pos, ms->pos), -1.0f / fmaxf(v3len(v3sub(j->rb.pos, ms->pos)), 1)));
            au_play(SO_WHOOSH, 0.9f, vclampf(1.0f + closing / 1500.0f, 0.7f, 1.6f), au_pan(ms->pos, cam)); au_whooshed[m] = 1;   /* Doppler-shifted pass */
        }
        au_was_active[m] = ms->active;
    }
    for (int i = 0; i < env.n_jets; i++) {
        if (env.jets[i].cm_charges < au_cm[i]) au_play(SO_FLARE, i == me ? 0.8f : 0.8f * au_gain(env.jets[i].rb.pos, cam.position, 600.0f), 0.9f + 0.2f * (float)rand() / RAND_MAX, au_pan(env.jets[i].rb.pos, cam));
        au_cm[i] = env.jets[i].cm_charges;
    }
    /* avionics of the followed jet: Sidewinder growl -> lock tone, RWR search chirp, launch warble */
    float growl = 0, lock = 0, warn = 0;
    if (j->alive) {
        int opp = opponent_of(me), slot = opp >= 0 ? viper_fcc_slot_of(&env, me, opp) : -1;
        float pk = slot >= 0 ? env.fcc[me].trk[slot].pk_ir : 0.0f;
        int ir_sel = me == 0 && !g_spectate ? g_weapon_sel == VWPN_IR && j->n_aim9 > 0 : j->n_aim9 > 0;
        if (ir_sel && me != 0 && slot >= 0) { if (pk > 0.45f) lock = 0.5f; else growl = 0.35f; }
        if (ir_sel && me == 0 && !g_spectate) {
            if (g_seeker_state == 0) growl = 0.18f;
            else if (g_seeker_state == 2) lock = 0.62f;
        }
        for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (env.missiles[m].active && env.missiles[m].team != j->team && env.missiles[m].target == me) warn = 0.5f;
        ViperHud hud; viper_get_hud(&env, me, &hud);
        if (hud.n_rwr > au_rwr_n) au_play(SO_SEARCH, 0.45f, 1.0f, 0.5f);
        au_rwr_n = hud.n_rwr;
    }
    if (g_state == ST_REPLAY) growl = lock = warn = 0;                 /* no cockpit tones over the replay */
    au_loop_set(SL_GROWL, growl, 1.0f); au_loop_set(SL_LOCK, lock, au_seeker_state == 2 ? 1.85f : 1.0f); au_loop_set(SL_LAUNCHWARN, warn, 1.0f);
}

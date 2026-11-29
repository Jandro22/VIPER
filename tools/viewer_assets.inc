/* viewer_assets.inc - included by viewer_main.inc: the pilot weights and launch-zone table compiled into the executable
 * (tools/embed_assets.py), each replaceable by a file on disk.  Fonts and sounds are handled in ui_init and audio_init. */
#include "viper_pilot_data.h"
#include "viper_dlz_data.h"

static char g_pilot_source[1200], g_dlz_source[1200];

/* --weights, else a viper_pilot.bin beside the executable or in the working directory, else the built-in one */
static ViperNN* viewer_load_pilot(const char* forced) {
    char path[1200];
    if (forced) { snprintf(g_pilot_source, sizeof g_pilot_source, "%s", forced); return viper_nn_load(forced); }
    for (int r = 0; r < 2; r++) {
        snprintf(path, sizeof path, "%sviper_pilot.bin", r ? "" : GetApplicationDirectory());
        if (!FileExists(path)) continue;
        ViperNN* from_disk = viper_nn_load(path);
        if (from_disk) { snprintf(g_pilot_source, sizeof g_pilot_source, "%s", path); return from_disk; }
    }
    snprintf(g_pilot_source, sizeof g_pilot_source, "embedded");
    return viper_nn_load_memory(g_viper_pilot, VIPER_PILOT_SIZE);
}

static int viewer_load_dlz(void) {
    if (FileExists("core/data/dlz_lut.bin") && viper_dlz_load("core/data/dlz_lut.bin")) { snprintf(g_dlz_source, sizeof g_dlz_source, "core/data/dlz_lut.bin"); return 1; }
    snprintf(g_dlz_source, sizeof g_dlz_source, "embedded");
    return viper_dlz_load_memory(g_viper_dlz, VIPER_DLZ_SIZE_BYTES);
}

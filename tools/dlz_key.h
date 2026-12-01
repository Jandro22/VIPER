/* dlz_key.h - the launch-zone table's source key (host only): FNV-1a 64 over the missile constants, the table's layout,
 * the flyout that defines a knot and the builder's sampling.  Carriage returns are skipped, so a checkout's line endings do
 * not matter.  Run from the repository root.  Shared by tools/build_dlz_lut.cu (writes it) and tests/test_dlz_drift.c
 * (checks it). */
#ifndef VIPER_DLZ_KEY_H
#define VIPER_DLZ_KEY_H
#include <stdio.h>

static int dlz_source_key(char out[48]) {
    static const char* const files[] = { "core/include/viper_dlz_params.h", "core/include/viper_dlz_lut.h", "core/src/viper_dlz.c",
                                         "tools/build_dlz_lut.cu" };
    unsigned long long h = 14695981039346656037ULL;
    for (int i = 0; i < (int)(sizeof(files) / sizeof(files[0])); i++) {
        FILE* f = fopen(files[i], "rb");
        if (!f) { fprintf(stderr, "dlz_source_key: cannot read %s\n", files[i]); return 0; }
        for (int c = fgetc(f); c != EOF; c = fgetc(f))
            if (c != '\r') { h ^= (unsigned char)c; h *= 1099511628211ULL; }
        fclose(f);
        h ^= 0xFFu; h *= 1099511628211ULL;                       /* file boundary */
    }
    snprintf(out, 48, "src-%016llx", h);
    return 1;
}
#endif

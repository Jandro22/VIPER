/* viper_acmi.c - Tacview .acmi text writer (flat-earth NED -> lon/lat/alt around a reference). */
#include <stdio.h>
#include <math.h>
#include "viper_acmi.h"
#include "viper_math.h"

#define RAD2DEG 57.29577951

static void to_geo(const ViperAcmi* a, Vec3 p, double* lon, double* lat, double* alt) {
    *lat = a->ref_lat + (double)p.x / 111320.0;
    *lon = a->ref_lon + (double)p.y / (111320.0 * cos(a->ref_lat * 0.017453292519943295));
    *alt = -(double)p.z;
}

int viper_acmi_open(ViperAcmi* a, const char* path, const char* title, double ref_lat, double ref_lon) {
    FILE* f = fopen(path, "w");
    if (!f) return 0;
    a->fp = f; a->ref_lat = ref_lat; a->ref_lon = ref_lon; a->frames = 0;
    fprintf(f, "FileType=text/acmi/tacview\nFileVersion=2.2\n");
    fprintf(f, "0,ReferenceTime=2025-01-01T00:00:00Z\n0,Title=%s\n0,Author=libviper\n", title ? title : "VIPER");
    return 1;
}

void viper_acmi_time(ViperAcmi* a, double t) {
    if (!a->fp) return;
    fprintf((FILE*)a->fp, "#%.2f\n", t);
    a->frames++;
}

void viper_acmi_jet(ViperAcmi* a, int id, const char* name, const JetState* j, int blue) {
    if (!a->fp) return;
    double lon, lat, alt;
    to_geo(a, j->rb.pos, &lon, &lat, &alt);
    fprintf((FILE*)a->fp,
            "%x,T=%.7f|%.7f|%.1f|%.1f|%.1f|%.1f,Name=%s,Type=Air+FixedWing,Color=%s,Coalition=%s\n",
            id, lon, lat, alt, j->roll * RAD2DEG, j->pitch * RAD2DEG, j->yaw * RAD2DEG,
            name ? name : "F-16C", blue ? "Blue" : "Red", blue ? "Allies" : "Enemies");
}

void viper_acmi_point(ViperAcmi* a, int id, const char* name, const char* type, Vec3 pos, int blue) {
    if (!a->fp) return;
    double lon, lat, alt;
    to_geo(a, pos, &lon, &lat, &alt);
    fprintf((FILE*)a->fp, "%x,T=%.7f|%.7f|%.1f,Name=%s,Type=%s,Color=%s\n",
            id, lon, lat, alt, name, type, blue ? "Blue" : "Red");
}

void viper_acmi_remove(ViperAcmi* a, int id) {
    if (a->fp) fprintf((FILE*)a->fp, "-%x\n", id);
}

void viper_acmi_close(ViperAcmi* a) {
    if (a->fp) { fclose((FILE*)a->fp); a->fp = 0; }
}

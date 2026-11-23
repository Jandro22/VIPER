/* viper_acmi.h - lightweight Tacview text (.acmi) telemetry logger. */
#ifndef VIPER_ACMI_H
#define VIPER_ACMI_H

#include "viper_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void* fp;               /* FILE* */
    double ref_lat, ref_lon;
    int frames;
} ViperAcmi;

int  viper_acmi_open(ViperAcmi* a, const char* path, const char* title, double ref_lat, double ref_lon);
void viper_acmi_time(ViperAcmi* a, double t);                         /* "#t" frame header */
void viper_acmi_jet(ViperAcmi* a, int id, const char* name, const JetState* j, int blue);
void viper_acmi_point(ViperAcmi* a, int id, const char* name, const char* type, Vec3 pos_ned, int blue);
void viper_acmi_remove(ViperAcmi* a, int id);
void viper_acmi_close(ViperAcmi* a);

#ifdef __cplusplus
}
#endif
#endif

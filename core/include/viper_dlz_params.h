/* viper_dlz_params.h - the missile motor, guidance, seeker and warhead constants that the weapons code flies
 * (viper_weapons.c), kept apart because the launch-zone table is made of them: this file is part of the table's source key
 * (tools/dlz_key.h), so changing a number here makes tests/test_dlz_drift.c ask for a new table.  A change to the flight
 * code itself is caught by that test's re-flown fingerprint instead. */
#ifndef VIPER_DLZ_PARAMS_H
#define VIPER_DLZ_PARAMS_H

/* motor burn and boost time (s), boost and sustain acceleration (m/s^2), g limit, navigation constant, seeker half-angle
 * (rad), fuze radius (m), single-shot kill probability, flight time (s) */
typedef struct { float burn, boost_t, a_boost, a_sus, maxg, N, fov, fuse, pk, life; } MslParams;
#define MP_SAM_REACH 6
static const MslParams MP[7] = {
    {0},
    /* AMRAAM */ { 8.0f, 2.0f, 95.0f, 55.0f, 35.0f, 4.0f, 0.70f, 15.0f, 0.85f, 70.0f },
    /* AIM-9X */ { 4.0f, 1.0f, 160.0f, 110.0f, 60.0f, 4.0f, 0.90f, 10.0f, 0.80f, 25.0f },
    /* HARM   */ { 20.0f, 2.0f, 60.0f, 32.0f, 20.0f, 4.0f, 0.80f, 40.0f, 0.90f, 120.0f },
    /* SAM    */ { 12.0f, 3.0f, 90.0f, 60.0f, 35.0f, 4.0f, 0.80f, 45.0f, 0.80f, 45.0f },
    /* bomb   */ { 0 },
    /* SAM, longer reach (VIPER_SAM_REACH) */ { 12.0f, 5.0f, 130.0f, 65.0f, 35.0f, 4.0f, 0.80f, 45.0f, 0.80f, 65.0f },
};

#endif

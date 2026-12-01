/* viper_iface.h - the versioned v2 observation / action / mask contract (design doc section 6).
 * Every offset used by the writer, the tactician, the C99 brain and the trainer comes from this file.  viper_schema_hash()
 * folds all of them into one number; exported .bin weights carry it and a mismatch fails loudly at load time. */
#ifndef VIPER_IFACE_H
#define VIPER_IFACE_H
#include "viper_types.h"

#define VIPER_IFACE_VERSION 2

/* ---- pinned deviations from the design document (rev. C).  Each value is used by the code, folded into viper_schema_hash()
 * and mirrored in train/prereg.yaml; tests/test_iface_pin.py fails if any of the three drifts. ---- */
#define VIPER_DEFL_RIGHT_SIGN   1     /* deflection "right" = SIGN * (r x up).  +1 is v x lift, the true right in NED; the
                                         document's lift x v would be -1 (it points left) */
#define VIPER_NAV_LEAD_LIMIT_DEG 110  /* waypoint / pump / CCIP references lead the ground track by at most this heading */

/* ---- action heads, autoregressive order ---- */
#define VIPER_ACT_BRANCHES 11
enum { A_TGT = 0, A_WPN, A_REF, A_DAZ, A_DEL, A_GFRAC, A_SPEED, A_FLOOR, A_CM, A_RADAR, A_COMMIT };
#define VIPER_NONE_SLOT   16          /* target head index 16 = NONE */
#define VIPER_N_TGT       17
#define VIPER_N_WPN       6
#define VIPER_N_REF       11
#define VIPER_N_DAZ       13
#define VIPER_N_DEL       11
#define VIPER_N_GFRAC     5
#define VIPER_N_SPEED     6
#define VIPER_N_FLOOR     4
#define VIPER_N_CM        4
#define VIPER_N_RADAR     3
#define VIPER_N_COMMIT    3
#define VIPER_N_LOGITS (VIPER_N_TGT + VIPER_N_WPN + VIPER_N_REF + VIPER_N_DAZ + VIPER_N_DEL + VIPER_N_GFRAC + \
                        VIPER_N_SPEED + VIPER_N_FLOOR + VIPER_N_CM + VIPER_N_RADAR + VIPER_N_COMMIT)        /* 83 */
#define VIPER_DAZ_ZERO 6              /* index of 0 deg in d_az */
#define VIPER_DEL_ZERO 5              /* index of 0 deg in d_el */

enum { REF_OWN_VEL = 0, REF_TARGET_LOS, REF_LEAD, REF_CCIP, REF_ILS, REF_NOTCH_L, REF_NOTCH_R, REF_PUMP, REF_WAYPOINT, REF_CRANK_L, REF_CRANK_R };
enum { VWPN_NONE = 0, VWPN_AAM, VWPN_IR, VWPN_HARM, VWPN_BOMB, VWPN_GUN };     /* action order = viper_weapon_fire() codes */
enum { SPD_VREF = 0, SPD_340, SPD_440, SPD_540, SPD_640, SPD_MAXAB };
enum { VCM_NONE = 0, VCM_CHAFF, VCM_FLARE, VCM_BOTH };
enum { RADAR_SEARCH = 0, RADAR_STT, RADAR_STBY };
enum { FRAME_LIFT = 0, FRAME_HORIZON_BLEND = 1 };

/* ---- mask layout (uint8, 1 = legal) ---- */
#define VM_TGT    0                                           /* [17] */
#define VM_WPN    (VM_TGT + VIPER_N_TGT)                      /* [17][6]  conditioned on target */
#define VM_REF    (VM_WPN + VIPER_N_TGT * VIPER_N_WPN)        /* [17][11] conditioned on target */
#define VM_SPEED  (VM_REF + VIPER_N_TGT * VIPER_N_REF)        /* [6] */
#define VM_CM     (VM_SPEED + VIPER_N_SPEED)                  /* [4] */
#define VIPER_MASK_DIM (VM_CM + VIPER_N_CM)                   /* 316 */

/* ---- ownship block ---- */
enum {
    O_KEAS = 0, O_MACH, O_MSL, O_AGL, O_VZ, O_ALPHA, O_SBETA, O_P, O_Q, O_R, O_NZ,
    O_GRAV = O_NZ + 1,            /* 3: gravity direction in body */
    O_VAIR = O_GRAV + 3,          /* 3: air-relative velocity in body / 600 */
    O_WIND = O_VAIR + 3,          /* 3: wind estimate in body / 30 */
    O_ES = O_WIND + 3, O_PS, O_CORNER, O_GAVAIL, O_GMARGIN, O_AOAM, O_FUEL, O_BINGO,
    O_FPV,                        /* 3: flight-path error unit vector in the deflection frame (fwd, right, up) */
    O_SPDERR = O_FPV + 3, O_ROLLSIN, O_ROLLCOS, O_GCAS, O_GCASAGE, O_LIMITER, O_ENPROT, O_FLOORF, O_FALLBACK, O_WPOLE,
    O_RESID, O_CUEINV, O_PUSH,
    O_FAN,                        /* 20: 5 azimuths x 4 ranges terrain clearance */
    O_TTT = O_FAN + 20,
    O_INV,                        /* 5: radar AAM, IR AAM, HARM, bomb, gun */
    O_FIRE = O_INV + 5,           /* 6: fire-control state one-hot */
    O_DWELL = O_FIRE + 6, O_NOWN, O_SUPREQ, O_TTACT, O_OWNTTI,
    O_RADAR,                      /* 3: radar mode one-hot (search/TWS, STT, standby) */
    O_GIMAZ = O_RADAR + 3, O_GIMEL, O_STTSLOT,
    O_ROE,                        /* 3: weapons hold / free / tight */
    O_MINAGL = O_ROE + 3, O_BINGOF, O_TIME,
    O_ATC,                        /* 4: hold short, cleared takeoff/departure, cleared to land, go around */
    O_WOW = O_ATC + 4, O_GEAR,
    O_ILSV, O_ILSLOC, O_ILSGS, O_ILSVREF, O_ILSCSIN, O_ILSCCOS, O_ILSALONG, O_ILSH,
    O_WPSIN, O_WPCOS, O_WPRANGE, O_WPALT,
    O_NONEWPN,                    /* 6: wpn mask of the NONE target */
    O_NONEREF = O_NONEWPN + VIPER_N_WPN,        /* 11 */
    O_PREV_REF = O_NONEREF + VIPER_N_REF,       /* 11: previous action memory */
    O_PREV_DAZ = O_PREV_REF + VIPER_N_REF,      /* sin, cos */
    O_PREV_DEL = O_PREV_DAZ + 2,
    O_PREV_G = O_PREV_DEL + 2,
    O_PREV_SPD,                                 /* 6 */
    O_PREV_FLOOR = O_PREV_SPD + VIPER_N_SPEED,
    O_PREV_CM,
    O_PREV_WPN,                                 /* 6 */
    O_PREV_TGT = O_PREV_WPN + VIPER_N_WPN,      /* slot / 16 */
    O_PREV_TGTV,
    O_PMASK_SPD,                                /* 6: current speed mask */
    O_PMASK_CM = O_PMASK_SPD + VIPER_N_SPEED,   /* 4 */
    O_RIPPLE = O_PMASK_CM + VIPER_N_CM,
    V2_OWN_DIM
};

/* ---- entity token ---- */
enum {
    E_VALID = 0,
    E_TYPE,                       /* 8 */
    E_ASSIGNED = E_TYPE + 8, E_SELECTED, E_BRIEFED,
    E_LOS,                        /* 3: body-frame LOS unit vector */
    E_LOGR = E_LOS + 3, E_RVALID, E_CLOSURE, E_LOSAZ, E_LOSEL, E_ASPSIN, E_ASPCOS, E_ATASIN, E_ATACOS, E_ALTD, E_SPEED,
    E_HSIN, E_HCOS, E_ELEV,       /* bearing relative to own ground track (sin, cos), LOS elevation / 90 deg */
    E_SRC,                        /* 5 */
    E_QUAL = E_SRC + 5, E_AGE, E_TMASK, E_GIMBAL,
    E_EMODE,                      /* 4: none, search, track, launch/guidance */
    E_RWR = E_EMODE + 4,
    E_PK_AAM, E_PK_IR, E_PK_HARM,
    E_RN,                         /* 4: R / R(Pk>=0.5) per defender class, clamped, /2 */
    E_CCIPA = E_RN + 4, E_CCIPC, E_INWIN, E_FRINN, E_FRINT, E_SAMR, E_SAMIN, E_SAMT,
    E_TTI, E_TTICONF,
    E_NOTCHL,                     /* 3 */
    E_NLCLR = E_NOTCHL + 3,
    E_NOTCHR,                     /* 3 */
    E_NRCLR = E_NOTCHR + 3,
    E_CRANKL,                     /* 3 */
    E_CRANKR = E_CRANKL + 3,      /* 3 */
    E_WPNMASK = E_CRANKR + 3,     /* 6 */
    E_REFMASK = E_WPNMASK + VIPER_N_WPN,        /* 11 */
    V2_ENT_DIM = E_REFMASK + VIPER_N_REF
};

#define V2_OBS_DIM   (V2_OWN_DIM + VIPER_N_SLOTS * V2_ENT_DIM)

/* ---- legacy observation (Ablation 1a): 289 v1 floats followed by the mask bits ---- */
#define VL_OWN_DIM    49
#define VL_INTENT_DIM 16
#define VL_SLOT_DIM   14
#define VL_BASE_DIM   (VL_OWN_DIM + VL_INTENT_DIM + VIPER_N_SLOTS * VL_SLOT_DIM)    /* 289 */
#define VL_OBS_DIM    (VL_BASE_DIM + VIPER_MASK_DIM)                                /* 605 */

/* ---- extension block, appended after the entity slots (Amendment 7).  Nothing before it moves, so a brain exported without
 * it reads only the first V2_OBS_DIM floats and the schema hash is unchanged.  A brain that reads it says so in its file
 * (VNN5), which carries VIPER_EXT_VERSION and the size; change either and bump the version. ---- */
#define VIPER_EXT_VERSION 1
#define VIPER_CAS_FLOOR   3600.0f     /* m over the strike point: the scripted tactician releases only above this */
enum {
    X_MISSION = 0,                    /* MODE_N: the mission, one-hot (MODE_*) */
    /* bomb release geometry against the briefed strike point, CAS only (all zero otherwise).  "along" is how far the present
     * impact point lies past (+) or short of (-) the point along the ground track, "cross" how far to the right of it */
    X_REL_VALID = X_MISSION + MODE_N, /* 1: an impact point was computed */
    X_REL_ALONG,                      /* tanh(along / 50 m) */
    X_REL_CROSS,                      /* tanh(cross / 20 m): the first bomb releases within 20 m */
    X_REL_ALONG_FAR,                  /* along / 2000 m, clipped */
    X_REL_CROSS_FAR,                  /* cross / 500 m, clipped */
    X_REL_TTR,                        /* seconds until the impact point reaches the point / 30, clipped; negative once past */
    X_REL_PASSED,                     /* 1: the release point is behind (impact point past it, or the point behind the jet) */
    X_REL_FLOOR,                      /* (height over the point - VIPER_CAS_FLOOR) / 2000 m, clipped */
    V2_EXT_DIM
};

/* observation buffers are always allocated at the full size; legacy mode uses the first VL_OBS_DIM floats */
#define VIPER_OBS_DIM (V2_OBS_DIM + V2_EXT_DIM)

/* optional extension of the privileged state (viper_env_privx), read only by critics that ask for it: ground-site
 * hidden figures and timers, own-jet randomisation, uncertainty multipliers and the optional physics switches.  It has no
 * part in the schema hash and no brain file reads it. */
#define VIPER_PRIVX_DIM 80
#define VIPER_PRIVX_SAM 8     /* values per ground site, sites first */

/* ---- privileged (critic-only, truth) state and auxiliary belief targets ---- */
#define VP_OWN 12
#define VP_RED 4
#define VP_RED_DIM 14
#define VP_SAM_DIM 8
#define VP_GND 8
#define VP_GND_DIM 4
#define VP_MSL 8
#define VP_MSL_DIM 9
#define VIPER_PRIV_DIM (VP_OWN + VP_RED * VP_RED_DIM + VIPER_MAX_SAMS * VP_SAM_DIM + VP_GND * VP_GND_DIM + VP_MSL * VP_MSL_DIM)  /* 220 */
#define VIPER_AUX_PER_SLOT 5          /* true body-frame position 2 s ahead (3), alive (1), emitting (1) */
#define VIPER_AUX_DIM (VIPER_N_SLOTS * VIPER_AUX_PER_SLOT + 2)                                            /* 82 */

/* ---- helicopter interface (viper_helo_env.h): 5 decisions a second.  Observation = ownship inputs, entity slots, then the
 * egocentric terrain / canopy / exposure patch (viper_helo.h), which a small convolutional encoder reads.  Own schema
 * hash (viper_helo_schema_hash). */
#define VIPER_HELO_IFACE_VERSION 1
#define VIPER_HELO_OWN_DIM   32                  /* [30] alive */
#define VIPER_HELO_ENT_DIM   24                  /* [0] valid, [1..8] type one-hot */
#define VIPER_HELO_SLOTS     16
#define VIPER_HELO_PATCH     11                  /* cells per side of the patch */
#define VIPER_HELO_CHANNELS  3
#define VIPER_HELO_PATCH_DIM (VIPER_HELO_CHANNELS * VIPER_HELO_PATCH * VIPER_HELO_PATCH)       /* 363 */
#define VIPER_HELO_OBS_DIM   (VIPER_HELO_OWN_DIM + VIPER_HELO_SLOTS * VIPER_HELO_ENT_DIM + VIPER_HELO_PATCH_DIM)   /* 779 */
/* the patch encoder: two 3 x 3 convolutions of stride 2 and padding 1 (11 -> 6 -> 3 cells), then a linear layer; its
 * output joins the ownship inputs */
#define VIPER_HELO_CONV1     16
#define VIPER_HELO_CONV2     32
#define VIPER_HELO_PATCH_FEAT 64
#define VIPER_HELO_SLOT_ARMOUR 0   /* 4 */
#define VIPER_HELO_SLOT_SHORAD 4   /* 3 */
#define VIPER_HELO_SLOT_RADAR  7   /* 1 */
#define VIPER_HELO_SLOT_MINE   8   /* 2: own missiles in flight */
#define VIPER_HELO_SLOT_INBOUND 10 /* 2: missiles coming in */
enum { HT_ARMOUR = 0, HT_SHORAD, HT_RADAR, HT_MINE, HT_INBOUND };
enum { HA_TGT = 0, HA_FWD, HA_LAT, HA_ALT, HA_TURN, HA_FIRE, VIPER_HELO_BRANCHES };
#define VIPER_HELO_N_TGT  17
#define VIPER_HELO_N_FWD  7
#define VIPER_HELO_N_LAT  5
#define VIPER_HELO_N_ALT  7
#define VIPER_HELO_N_TURN 9
#define VIPER_HELO_N_FIRE 2
#define VIPER_HELO_N_LOGITS (VIPER_HELO_N_TGT + VIPER_HELO_N_FWD + VIPER_HELO_N_LAT + VIPER_HELO_N_ALT + VIPER_HELO_N_TURN + VIPER_HELO_N_FIRE)  /* 47 */
#define VIPER_HELO_VM_TGT  0
#define VIPER_HELO_VM_FIRE 17    /* per target: 17 x 2 */
#define VIPER_HELO_MASK_DIM 51

/* ---- ground-defence operator interface (viper_sam.h): one decision per site per second.  A brain for it uses the same
 * network and file format as the pilot, with its own schema hash, so neither can be loaded as the other. ---- */
#define VIPER_SAM_IFACE_VERSION 2   /* 2: the optical tracker's inputs (ownship 31, entity 30) */
#define VIPER_SAM_AGENTS   6                 /* VIPER_MAX_SAMS */
#define VIPER_SAM_OWN_DIM  32
#define VIPER_SAM_ENT_DIM  32                /* [0] valid, [1..8] type one-hot, as the pilot's entity slots */
#define VIPER_SAM_SLOTS    16                /* VIPER_N_SLOTS */
#define VIPER_SAM_OBS_DIM  (VIPER_SAM_OWN_DIM + VIPER_SAM_SLOTS * VIPER_SAM_ENT_DIM)                              /* 544 */
/* entity slots by kind: aircraft slot = jet index, so the target head points straight at the aircraft */
#define VIPER_SAM_SLOT_AIR   0               /* 8: aircraft */
#define VIPER_SAM_SLOT_ARM   8               /* 2: anti-radiation missiles guiding on this site */
#define VIPER_SAM_SLOT_ALLY 10               /* 3: other sites */
#define VIPER_SAM_SLOT_OWN  13               /* 3: this site's interceptors in flight */
enum { SAMT_AIRCRAFT = 0, SAMT_ARM, SAMT_ALLY, SAMT_INTERCEPTOR };
enum { SA_TGT = 0, SA_RADAR, SA_LAUNCH, SA_SHUT, VIPER_SAM_BRANCHES };     /* action heads, target first */
#define VIPER_SAM_N_TGT    17                /* 16 slots + none (VIPER_NONE_SLOT) */
#define VIPER_SAM_N_RADAR   3
enum { SAMR_OFF = 0, SAMR_SEARCH, SAMR_TRACK };
#define VIPER_SAM_N_LAUNCH  2                /* hold, launch */
#define VIPER_SAM_N_SHUT    4                /* no shutdown, or off for 5, 10 or 20 s */
#define VIPER_SAM_N_LOGITS (VIPER_SAM_N_TGT + VIPER_SAM_N_RADAR + VIPER_SAM_N_LAUNCH + VIPER_SAM_N_SHUT)          /* 26 */
#define VIPER_SAM_VM_TGT     0               /* mask: targets, radar modes, launch per target, shutdown lengths */
#define VIPER_SAM_VM_RADAR  17
#define VIPER_SAM_VM_LAUNCH 20
#define VIPER_SAM_VM_SHUT   54
#define VIPER_SAM_MASK_DIM  58

#ifdef __cplusplus
extern "C" {
#endif
uint32_t viper_sam_schema_hash(void);
uint32_t viper_helo_schema_hash(void);
uint32_t viper_schema_hash(void);
#ifdef __cplusplus
}
#endif
#endif

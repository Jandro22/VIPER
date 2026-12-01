"""iface.py - Python mirror of core/include/viper_iface.h.  The schema hash is checked against the loaded library, so a
drifted copy fails loudly at start-up."""
SCHEMA_HASH = 0x98286FF2

ACT_BINS = (17, 6, 11, 13, 11, 5, 6, 4, 4, 3, 3)          # tgt wpn ref d_az d_el g_frac speed floor cm radar commit
ACT_NAMES = ("tgt", "wpn", "ref", "d_az", "d_el", "g_frac", "speed", "floor", "cm", "radar", "commit")
NB = len(ACT_BINS)
A_TGT, A_WPN, A_REF, A_DAZ, A_DEL, A_GFRAC, A_SPEED, A_FLOOR, A_CM, A_RADAR, A_COMMIT = range(NB)
N_LOGITS = sum(ACT_BINS)                                  # 83
N_TGT, N_WPN, N_REF = 17, 6, 11
HEAD_BINS = N_LOGITS - N_TGT                              # 66: every head after the target pointer
N_PREFIX = N_LOGITS - N_TGT - ACT_BINS[A_COMMIT]          # 63: one-hot of earlier choices

MASK_DIM = 316
VM_TGT, VM_WPN, VM_REF, VM_SPEED, VM_CM = 0, 17, 119, 306, 312

N_SLOTS = 16
OWN_DIM, ENT_DIM = 171, 91
BASE_OBS_DIM = OWN_DIM + N_SLOTS * ENT_DIM                # 1627: ownship block, then the entity slots
EXT_VERSION, EXT_DIM = 1, 15                              # appended block: mission one-hot (7), CAS release geometry (8)
N_MISSIONS = 7                                            # the extension starts with the mission one-hot
OBS_DIM = BASE_OBS_DIM + EXT_DIM                          # 1642: what the simulator writes
E_VALID, E_TYPE, N_TYPES = 0, 1, 8
LEGACY_BASE_DIM = 289
LEGACY_OBS_DIM = LEGACY_BASE_DIM + MASK_DIM               # 605
PRIV_DIM, AUX_DIM, N_METRICS = 220, 82, 27
PRIVX_DIM = 80                       # optional privileged extension (viper_env_privx); not part of the schema
# the previous-choice inputs [first, past last) that training can drop: steering = reference, angle offsets and load factor
PREV_INPUTS = {"steer": (128, 144), "weapon": (152, 158), "all": (128, 160)}
METRIC_NAMES = ("success", "survived", "crash_reason", "gcas", "shots", "waste", "dup_harm", "fallback", "aam_kills", "msl_in",
                "msl_defeated", "sam_time", "ccip_err", "min_agl", "first_shot", "fuel_end", "scen", "sam_kills", "sam_total",
                "armor_kills", "armor_total", "red_shot", "blue_lost", "harm_shots", "depart", "nz_hold", "nz_peak")
# pinned deviations from the design document (core/include/viper_iface.h; also in train/prereg.yaml)
DEFL_RIGHT_SIGN, NAV_LEAD_LIMIT_DEG = 1, 110
SCENARIOS = {"traffic": 0, "bvr": 1, "wvr": 2, "sead": 3, "cas": 4, "mixed": 5, "a2a": 6, "sead_cas": 7}
LEVELS = {"traffic": 3, "bvr": 2, "wvr": 2, "sead": 2, "cas": 2, "mixed": 3, "a2a": 2, "sead_cas": 2}

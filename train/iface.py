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

# ground-defence operators (viper_sam.h): own interface and schema hash, one decision per site per second
SAM_SCHEMA_HASH = 0xDB7C33D7
SAM_IFACE_VERSION = 2                                     # 2: the optical tracker's inputs
SAM_ACT_BINS = (17, 3, 2, 4)                              # target, radar (off search track), launch, shutdown (none 5 10 20 s)
SAM_ACT_NAMES = ("tgt", "radar", "launch", "shut")
SAM_N_LOGITS = sum(SAM_ACT_BINS)                          # 26
SAM_HEAD_BINS = SAM_N_LOGITS - SAM_ACT_BINS[0]            # 9
SAM_N_PREFIX = SAM_HEAD_BINS - SAM_ACT_BINS[-1]           # 5
SAM_AGENTS, SAM_OWN_DIM, SAM_ENT_DIM, SAM_SLOTS = 6, 32, 32, 16
SAM_OBS_DIM = SAM_OWN_DIM + SAM_SLOTS * SAM_ENT_DIM       # 544
SAM_MASK_DIM = 58
SAM_VM_TGT, SAM_VM_RADAR, SAM_VM_LAUNCH, SAM_VM_SHUT = 0, 17, 20, 54      # launch: two flags per target
SAM_O_ALIVE = 30                                          # ownship input: the site is alive

# the helicopter (viper_helo_env.h): own interface and schema hash, 5 decisions a second, with an egocentric patch
HELO_SCHEMA_HASH = 0x7E718C5A
HELO_IFACE_VERSION = 1
HELO_ACT_BINS = (17, 7, 5, 7, 9, 2)                       # target, forward, sideways, height mode, turn, fire
HELO_ACT_NAMES = ("tgt", "fwd", "lat", "alt", "turn", "fire")
HELO_OWN_DIM, HELO_ENT_DIM, HELO_SLOTS = 32, 24, 16
HELO_PATCH, HELO_CHANNELS = 11, 3
HELO_PATCH_DIM = HELO_CHANNELS * HELO_PATCH * HELO_PATCH  # 363
HELO_OBS_DIM = HELO_OWN_DIM + HELO_SLOTS * HELO_ENT_DIM + HELO_PATCH_DIM  # 779
HELO_CONV1, HELO_CONV2, HELO_PATCH_FEAT = 16, 32, 64      # the patch encoder
HELO_MASK_DIM = 51
HELO_VM_TGT, HELO_VM_FIRE = 0, 17                         # fire: two flags per target
# the previous-choice inputs [first, past last) that training can drop: steering = reference, angle offsets and load factor
PREV_INPUTS = {"steer": (128, 144), "weapon": (152, 158), "all": (128, 160)}
METRIC_NAMES = ("success", "survived", "crash_reason", "gcas", "shots", "waste", "dup_harm", "fallback", "aam_kills", "msl_in",
                "msl_defeated", "sam_time", "ccip_err", "min_agl", "first_shot", "fuel_end", "scen", "sam_kills", "sam_total",
                "armor_kills", "armor_total", "red_shot", "blue_lost", "harm_shots", "depart", "nz_hold", "nz_peak")
# pinned deviations from the design document (core/include/viper_iface.h; also in train/prereg.yaml)
DEFL_RIGHT_SIGN, NAV_LEAD_LIMIT_DEG = 1, 110
SCENARIOS = {"traffic": 0, "bvr": 1, "wvr": 2, "sead": 3, "cas": 4, "mixed": 5, "a2a": 6, "sead_cas": 7}
LEVELS = {"traffic": 3, "bvr": 2, "wvr": 2, "sead": 2, "cas": 2, "mixed": 3, "a2a": 2, "sead_cas": 2}

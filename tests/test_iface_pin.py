"""test_iface_pin.py - the deviations from design document rev. C are pinned in three places that must agree: the C contract
(core/include/viper_iface.h, folded into viper_schema_hash()), the Python mirror (train/iface.py) and the pre-registration
(train/prereg.yaml, iface_* keys).  Any drift fails here.   usage: python tests/test_iface_pin.py   (after building bindings/puffer)"""
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
import iface  # noqa: E402
import viper_puffer as lib  # noqa: E402
from common import load_config  # noqa: E402

cfg = load_config(os.path.join(ROOT, "train", "prereg.yaml"))
header = open(os.path.join(ROOT, "core", "include", "viper_iface.h")).read()


def define(name):
    m = re.search(rf"#define\s+{name}\s+(-?\d+)", header)
    return int(m.group(1)) if m else None


def yml(key):
    v = cfg.get(key)
    return int(v, 16) if isinstance(v, str) and v.startswith("0x") else v


FAILS = 0
CHECKS = [
    ("schema hash", yml("iface_schema_hash"), {"library": lib.SCHEMA_HASH, "iface.py": iface.SCHEMA_HASH}),
    ("deflection right sign", yml("iface_defl_right_sign"), {"header": define("VIPER_DEFL_RIGHT_SIGN"), "iface.py": iface.DEFL_RIGHT_SIGN}),
    ("navigation lead limit (deg)", yml("iface_nav_lead_limit_deg"), {"header": define("VIPER_NAV_LEAD_LIMIT_DEG"), "iface.py": iface.NAV_LEAD_LIMIT_DEG}),
    ("ownship dim", yml("iface_own_dim"), {"library": lib.OWN_DIM, "iface.py": iface.OWN_DIM}),
    ("entity dim", yml("iface_entity_dim"), {"library": lib.ENT_DIM, "iface.py": iface.ENT_DIM}),
    ("observation dim (base)", yml("iface_obs_dim"), {"library": lib.BASE_OBS_DIM, "iface.py": iface.BASE_OBS_DIM}),
    ("extension version", yml("iface_ext_version"), {"header": define("VIPER_EXT_VERSION"), "library": lib.EXT_VERSION, "iface.py": iface.EXT_VERSION}),
    ("extension dim", yml("iface_ext_dim"), {"library": lib.EXT_DIM, "iface.py": iface.EXT_DIM}),
    ("total observation dim", yml("iface_obs_dim") + yml("iface_ext_dim"), {"library": lib.OBS_DIM, "iface.py": iface.OBS_DIM}),
    # the ground-defence operator's interface (amendment 9)
    ("site schema hash", yml("iface_sam_schema_hash"), {"library": lib.SAM_SCHEMA_HASH, "iface.py": iface.SAM_SCHEMA_HASH}),
    ("site observation dim", yml("iface_sam_obs_dim"), {"library": lib.SAM_OBS_DIM, "iface.py": iface.SAM_OBS_DIM}),
    ("site mask dim", yml("iface_sam_mask_dim"), {"header": define("VIPER_SAM_MASK_DIM"), "library": lib.SAM_MASK_DIM, "iface.py": iface.SAM_MASK_DIM}),
    ("site action heads", iface.SAM_ACT_BINS, {"library": tuple(lib.SAM_ACT_BINS), "header": tuple(define(f"VIPER_SAM_N_{k}") for k in ("TGT", "RADAR", "LAUNCH", "SHUT"))}),
    ("site slots and sizes", (iface.SAM_AGENTS, iface.SAM_OWN_DIM, iface.SAM_ENT_DIM, iface.SAM_SLOTS),
     {"library": (lib.SAM_AGENTS, lib.SAM_OWN_DIM, lib.SAM_ENT_DIM, lib.SAM_SLOTS)}),
    ("site mask offsets", (iface.SAM_VM_TGT, iface.SAM_VM_RADAR, iface.SAM_VM_LAUNCH, iface.SAM_VM_SHUT),
     {"header": tuple(define(f"VIPER_SAM_VM_{k}") for k in ("TGT", "RADAR", "LAUNCH", "SHUT"))}),
    # not pre-registered (training only): the Python mirror against the library
    ("privileged extension dim", lib.vb.PRIVX_DIM, {"iface.py": iface.PRIVX_DIM}),
    ("previous steering inputs", (lib.vb.O_PREV_REF, lib.vb.O_PREV_SPD), {"iface.py": iface.PREV_INPUTS["steer"]}),
    ("previous weapon inputs", (lib.vb.O_PREV_WPN, lib.vb.O_PREV_TGT), {"iface.py": iface.PREV_INPUTS["weapon"]}),
    ("all previous-choice inputs", (lib.vb.O_PREV_REF, lib.vb.O_PMASK_SPD), {"iface.py": iface.PREV_INPUTS["all"]}),
]
for name, pinned, others in CHECKS:
    bad = {k: v for k, v in others.items() if v != pinned}
    FAILS += bool(bad)
    print(f"  [{'FAIL' if bad else 'ok  '}] {name:28s} pinned {pinned}  " + "  ".join(f"{k} {v}" for k, v in others.items()))
print("INTERFACE PIN:", "FAIL" if FAILS else "PASS")
sys.exit(1 if FAILS else 0)

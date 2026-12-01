"""gen_device_src.py - derive CUDA-annotated copies of the libviper physics sources.

The C99 core stays untouched (CPU golden reference). This script copies the physics-critical files into
bindings/cuda/gen/, prefixing every top-level function with `__host__ __device__` and turning the big constant
aero tables into `__device__ const` arrays. The generated code is textually the same algorithm, so the GPU and CPU
paths cannot drift apart by hand-editing.
usage: python gen_device_src.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "gen")
os.makedirs(OUT, exist_ok=True)

SRC = ["viper_aero.c", "viper_gear.c", "viper_flcs.c", "viper_physics.c", "viper_terrain.c",
       "viper_traffic.c", "viper_rf.c", "viper_sensors.c", "viper_weapons.c", "viper_sam.c", "viper_dlz.c", "viper_fpec.c", "viper_fcc.c",
       "viper_scenarios.c", "viper_autopilot.c", "viper_env.c",
       "viper_helo.c", "viper_helo_env.c",                          # the helicopter library (viper_cuda_helo.cu)
       "viper_tac_view.c", "viper_war.c"]                           # the war environment (viper_cuda_war.cu)
HDR = ["viper_math.h", "viper_f16_tables.h", "viper_dynamics.h", "viper_iface.h", "viper_env.h", "viper_sim.h", "viper_fpec.h",
       "viper_fcc.h", "viper_dlz_lut.h", "viper_dlz_params.h", "viper_rf.h", "viper_sam.h", "viper_helo.h", "viper_helo_env.h", "viper_tac_view.h", "viper_war.h"]
DECL = re.compile(r"^((?:float|void|int)\s+viper_\w+\s*\()", re.M)

# function definition at column 0:  [static] [inline] <type tokens> name( ... ) {
FUNC = re.compile(r"^((?:static\s+)?(?:inline\s+)?(?:const\s+)?(?:unsigned\s+)?[A-Za-z_]\w*(?:\s*\*)?\s+\**[A-Za-z_]\w*\s*\((?:[^;{}]*?)\)\s*\{)", re.M)
TABLE = re.compile(r"^static const (\w+)(?=\s+\w+\s*\[)", re.M)
KEYWORDS = ("if", "for", "while", "switch", "return", "else")


def annotate(text):
    def sub(m):
        head = m.group(1)
        first = head.split("(")[0].split()[-1].lstrip("*")
        if first in KEYWORDS:
            return head
        return "__host__ __device__ " + head
    text = FUNC.sub(sub, text)
    text = TABLE.sub(r"__device__ const \1", text)
    return text


def main():
    for f in HDR:
        t = open(os.path.join(ROOT, "core", "include", f)).read()
        open(os.path.join(OUT, f), "w").write(annotate(t))
    for f in SRC:
        t = open(os.path.join(ROOT, "core", "src", f)).read()
        # math.h pulls in the device-capable libm; rename nothing, annotate only
        open(os.path.join(OUT, f), "w").write(annotate(t))
    print("generated", len(HDR) + len(SRC), "files in", OUT)


if __name__ == "__main__":
    main()

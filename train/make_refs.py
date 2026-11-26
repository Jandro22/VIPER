"""make_refs.py - write the pinned reference values and derived thresholds of amendment 1 into train/prereg.yaml.

Inputs: the result JSON of the v1 references (train/eval_v1.py: arms rung0_floor, rung0_script) and of the v2 references
(train/eval_matrix.py: arms floor, script), both on protocol_eval_seed_base with protocol_eval_episodes per cell.  The
derivation rule is the one stated in the amendment; nothing here is a free choice.
usage: python train/make_refs.py build/rung0.json build/refs_v2.json"""
import json
import os
import sys

from common import load_config

HERE = os.path.dirname(os.path.abspath(__file__))
PREREG = os.path.join(HERE, "prereg.yaml")
MARK = "# ---- reference values and derived thresholds (written by train/make_refs.py) ----"
CELLS = ["traffic_dr1", "bvr_dr0", "bvr_dr1", "wvr_dr1", "sead_dr1", "cas_dr1", "mixed_dr1"]
METRICS = ["win", "sam_kill_frac", "armor_kill_frac", "exchange_ratio", "objective_completion"]


def main():
    cfg = load_config(PREREG)
    v1 = json.load(open(sys.argv[1]))["arms"]
    v2 = json.load(open(sys.argv[2]))["arms"]
    fam = {"v1": (v1["rung0_floor"][0], v1["rung0_script"][0]), "v2": (v2["floor"][0], v2["script"][0])}
    lines = [MARK, f"# evaluation seed base {cfg['protocol_eval_seed_base']}, {fam['v2'][0]['sead_dr1']['n']} episodes per cell"]
    ref = {}
    for f, (floor, script) in fam.items():
        for c in CELLS:
            if floor[c]["n"] < cfg["protocol_eval_episodes"]:
                raise SystemExit("references need the full episode count")
            for m in METRICS:
                a, b = floor[c].get(m), script[c].get(m)
                if a is None or b is None:
                    continue
                ref[(f, c, m)] = (a, b)
                lines.append(f"ref_{f}_floor_{c}_{m}: {a:.6f}")
                lines.append(f"ref_{f}_script_{c}_{m}: {b:.6f}")
    head = float(cfg["protocol_min_headroom"])

    def threshold(cell, target):
        """original absolute win target on the v1 scale; on the v2 scale when v1 has too little headroom there or its own
        script does not reach the target."""
        a, b = ref[("v1", cell, "win")]
        scale = "v1"
        if b - a < head * max(1.0, abs(b)) or target > b:
            a, b = ref[("v2", cell, "win")]
            scale = "v2"
        return (target - a) / (b - a), scale

    def margin(cell, m):
        a, b = ref[("v1", cell, "win")]
        return m / (b - a)

    for name, cell, target in (("thr_1a_sead", "sead_dr1", 0.78), ("thr_1b_sead", "sead_dr1", 0.83),
                               ("thr_1b_cas", "cas_dr1", 0.50), ("thr_1b_bvr", "bvr_dr0", 0.30)):
        v, scale = threshold(cell, target)
        lines.append(f"{name}: {v:.4f}          # from win >= {target} on {cell}, {scale} scale")
    lines.append(f"thr_1a_margin: {margin('sead_dr1', 0.10):.4f}        # from a 0.10 win margin over rung 0")
    lines.append(f"thr_traffic_slack: {margin('traffic_dr1', 0.02):.4f}    # from a 0.02 win slack")
    text = open(PREREG).read()
    text = text.split(MARK)[0].rstrip("\n") + "\n\n" + "\n".join(lines) + "\n"
    open(PREREG, "w").write(text)
    print("\n".join(l for l in lines if l.startswith(("thr_", "ref_v1_floor_sead", "ref_v2_floor_sead"))))
    print("wrote", PREREG)


if __name__ == "__main__":
    main()

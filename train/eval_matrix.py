"""eval_matrix.py - the v2 evaluation harness (design doc 9.2 - 9.4).

Protocol: for every cell (scenario, dr_scale) each of n fixed seeds is played once (first episode), the same seed set for every
arm (common random numbers).  Wilson intervals per cell and training seed, t-interval over training seeds for the arm mean,
paired per-seed differences against a baseline arm, and the pre-registered gates of train/prereg.yaml.

An ARM is  name=SPEC  where SPEC is `scripted`, `random`, or a comma-separated list of .pt checkpoints (one per training seed).
Results of other code versions (train/eval_v1.py for Rung 0) are merged with --load results.json.

usage:
  python train/eval_matrix.py tactician=scripted floor=random --scenarios traffic cas sead --dr 0 1 --out build/eval.json
  python train/eval_matrix.py a1a=ck_s0.pt,ck_s1.pt --load build/rung0.json --baseline rung0 --prereg train/prereg.yaml --rung rung1a
"""
import argparse
import json
import re
import sys

import numpy as np
import torch

from common import wilson, t_interval, load_config
from iface import LEVELS, METRIC_NAMES

M = {n: i for i, n in enumerate(METRIC_NAMES)}


def summarise(r):
    """per-cell summary of one (policy, scenario, dr) run."""
    win, done, m = r["win"], r["done"], r["metrics"]
    n = len(win)
    p, lo, hi = wilson(int(win.sum()), n)
    d = done
    mm = m[d] if d.any() else m[:1]
    shots = mm[:, M["shots"]].sum()
    msl_in = mm[:, M["msl_in"]].sum()
    deaths = float((mm[:, M["survived"]] < 0.5).sum())
    ccip = mm[:, M["ccip_err"]]
    first = mm[:, M["first_shot"]]
    return {
        "n": n, "unfinished": int((~done).sum()), "win": p, "lo": lo, "hi": hi,
        "survival": float(mm[:, M["survived"]].mean()), "gcas_per_ep": float(mm[:, M["gcas"]].mean()),
        "terrain_death": float(np.isin(mm[:, M["crash_reason"]], (1, 2, 3)).mean()),
        "fuel_end": float(mm[:, M["fuel_end"]].mean()), "min_agl_p05": float(np.quantile(mm[:, M["min_agl"]], 0.05)),
        "shots_per_ep": float(shots / len(mm)), "waste_rate": float(mm[:, M["waste"]].sum() / max(shots, 1)),
        "dup_harm_per_ep": float(mm[:, M["dup_harm"]].mean()), "illegal_per_ep": float(mm[:, M["fallback"]].mean()),
        "missile_defeat_rate": float(mm[:, M["msl_defeated"]].sum() / msl_in) if msl_in > 0 else None,
        "exchange_ratio": float(mm[:, M["aam_kills"]].sum() / max(deaths, 1.0)),
        "sam_time_s": float(mm[:, M["sam_time"]].mean()),
        "ccip_err_m": float(ccip[ccip >= 0].mean()) if (ccip >= 0).any() else None,
        "first_shot_s": float(first[first >= 0].mean()) if (first >= 0).any() else None,
        "dither_per_s": float(r["dither"].mean()),
        "win_vector": "".join("1" if w else "0" for w in win),
    }


def evaluate_arm(spec, scenarios, drs, n, seed_base, hz, frame, verbose=True):
    """-> list (one per training seed) of {"scen_drX": summary}."""
    from fresh_eval import FreshEval, scripted_actor, random_actor_factory
    from models.entity_attention import load_policy
    members = [spec] if spec in ("scripted", "random") else spec.split(",")
    out = []
    for mi, member in enumerate(members):
        net, obs_mode, mhz = None, "v2", hz
        if member not in ("scripted", "random"):
            net, ck = load_policy(member, "cuda"); net.eval()
            obs_mode = net.obs_mode
            mhz = int(ck.get("args", {}).get("hz", hz))
        cells = {}
        for sc in scenarios:
            fe = FreshEval(sc, n, seed=seed_base, obs_mode=obs_mode, hz=mhz, frame=frame)
            for dr in drs:
                if member == "scripted":
                    act = scripted_actor
                elif member == "random":
                    act = random_actor_factory(seed_base)
                else:
                    act = fe.policy_actor(net)
                s = summarise(fe.run(act, dr))
                s["hz"] = mhz
                cells[f"{sc}_dr{dr:g}"] = s
                if verbose:
                    print(f"  {member[-40:]:40s} {sc:8s} dr {dr:g}: {100 * s['win']:5.1f}% [{100 * s['lo']:5.1f}, {100 * s['hi']:5.1f}] "
                          f"surv {100 * s['survival']:5.1f}% gcas {s['gcas_per_ep']:.2f} waste {100 * s['waste_rate']:4.1f}% dither {s['dither_per_s']:.2f}/s", flush=True)
            del fe
            torch.cuda.empty_cache()
        out.append(cells)
    return out


def arm_cell(arm, cell):
    return np.array([seed[cell]["win"] for seed in arm])


def paired(arm, base, cell):
    """per-training-seed paired difference of the win vectors on the common seed set."""
    diffs = []
    for i, s in enumerate(arm):
        b = base[min(i, len(base) - 1)]
        a_v = np.frombuffer(s[cell]["win_vector"].encode(), np.uint8) - 48.0
        b_v = np.frombuffer(b[cell]["win_vector"].encode(), np.uint8) - 48.0
        if len(a_v) != len(b_v):
            raise ValueError(f"{cell}: arms were evaluated on different seed sets")
        diffs.append(float((a_v - b_v).mean()))
    if len(diffs) < 2:                                       # one training seed: episode-level paired interval
        a_v = np.frombuffer(arm[0][cell]["win_vector"].encode(), np.uint8) - 48.0
        b_v = np.frombuffer(base[0][cell]["win_vector"].encode(), np.uint8) - 48.0
        d = a_v - b_v
        half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        return float(d.mean()), float(d.mean() - half), float(d.mean() + half)
    return t_interval(diffs)


def check_rung(prereg, rung, arm, base):
    """evaluate the `<cell>_win >= x` and non-regression conditions of one rung."""
    cfg = load_config(prereg)
    results = []
    for key, rule in cfg.items():
        if not key.startswith(rung + "_") or not isinstance(rule, str):
            continue
        for cell, op, val in re.findall(r"(\w+_dr\d)_win\s*(>=)\s*(baseline\s*-\s*[\d.]+|rung1a\s*-\s*[\d.]+|[\d.]+)", rule):
            name = cell[:cell.rfind("_dr")] + "_" + cell[cell.rfind("_dr") + 1:]
            if name not in arm[0]:
                results.append((key, cell, None, "cell not evaluated"))
                continue
            mean = float(arm_cell(arm, name).mean())
            if val[0].isdigit():
                target = float(val)
                ok = mean >= target
                if "primary" in key and base is not None:
                    d, lo, _ = paired(arm, base, name)
                    ok = ok and lo > 0
                    results.append((key, name, ok, f"{mean:.3f} >= {target} and paired diff {d:+.3f} (lower95 {lo:+.3f}) > 0"))
                else:
                    results.append((key, name, ok, f"{mean:.3f} >= {target}"))
            else:
                if base is None:
                    results.append((key, name, None, "needs a baseline arm")); continue
                slack = float(val.split("-")[1])
                ref = float(arm_cell(base, name).mean())
                results.append((key, name, mean >= ref - slack, f"{mean:.3f} >= baseline {ref:.3f} - {slack}"))
    if len(arm) < int(cfg.get("protocol_gating_seeds", 5)):
        results.append(("protocol", "seeds", False, f"{len(arm)} training seed(s), gating rungs need {cfg.get('protocol_gating_seeds', 5)}"))
    if arm and next(iter(arm[0].values()))["n"] < int(cfg.get("protocol_eval_episodes", 500)):
        results.append(("protocol", "n", False, "fewer than 500 episodes per cell"))
    return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="*", help="name=SPEC")
    ap.add_argument("--scenarios", nargs="+", default=["traffic", "bvr", "wvr", "sead", "cas", "mixed"], choices=list(LEVELS))
    ap.add_argument("--dr", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed-base", type=int, default=5000011)
    ap.add_argument("--hz", type=int, default=5, help="decision rate of scripted / random arms (checkpoints use their own)")
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--load", nargs="*", default=[], help="result JSON files to merge")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--prereg", default=None)
    ap.add_argument("--rung", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms = {}
    for path in a.load:
        arms.update(json.load(open(path))["arms"])
    for spec in a.arms:
        name, _, s = spec.partition("=")
        arms[name] = evaluate_arm(s or name, a.scenarios, a.dr, a.n, a.seed_base, a.hz, a.frame)
    cells = sorted({c for arm in arms.values() for c in arm[0]})
    print("\n| cell | " + " | ".join(arms) + " |")
    print("|---|" + "---|" * len(arms))
    for c in cells:
        row = []
        for name, arm in arms.items():
            if c not in arm[0]:
                row.append("-"); continue
            v = arm_cell(arm, c)
            if len(v) > 1:
                m, lo, hi = t_interval(v); row.append(f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
            else:
                s = arm[0][c]; row.append(f"{100 * s['win']:.1f} [{100 * s['lo']:.1f}, {100 * s['hi']:.1f}]")
        print(f"| {c} | " + " | ".join(row) + " |")
    if a.baseline:
        base = arms[a.baseline]
        print(f"\npaired differences vs {a.baseline} (percentage points, 95 %):")
        for name, arm in arms.items():
            if name == a.baseline:
                continue
            for c in cells:
                if c in arm[0] and c in base[0]:
                    d, lo, hi = paired(arm, base, c)
                    print(f"  {name:16s} {c:12s} {100 * d:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]")
    if a.prereg and a.rung:
        base = arms.get(a.baseline) if a.baseline else None
        for name, arm in arms.items():
            if name == a.baseline:
                continue
            res = check_rung(a.prereg, a.rung, arm, base)
            print(f"\n{a.rung} gates for arm {name}:")
            for key, cell, ok, why in res:
                print(f"  [{'PASS' if ok else ('????' if ok is None else 'FAIL')}] {key:28s} {cell:14s} {why}")
            print(f"  => {'PASS' if res and all(r[2] is True for r in res) else 'NOT PASSED'}")
    if a.out:
        json.dump({"args": vars(a), "arms": arms}, open(a.out, "w"))
        print("wrote", a.out)


if __name__ == "__main__":
    main()

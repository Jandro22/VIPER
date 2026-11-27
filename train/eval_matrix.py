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
import os
import re
import sys

import numpy as np
import torch

from common import wilson, t_interval, load_config
from iface import LEVELS, METRIC_NAMES

M = {n: i for i, n in enumerate(METRIC_NAMES)}
NZ_SUSTAIN_S = 0.5          # a load factor above 9 g held longer than this is an overload
MIN_HEADROOM = 0.20         # a metric gates a cell only if script - floor >= this share of max(1, |script|)


def mission_metrics(mm, win):
    """the pre-registered mission metrics of one cell, as ratios of sums over its episodes (None when undefined)."""
    s = lambda name: float(mm[:, M[name]].sum())
    ratio = lambda a, b: a / b if b > 0 else None
    scen = mm[:, M["scen"]].astype(int)
    # objective completion: share of the episode's own objective destroyed (SEAD: SAMs, CAS: armour, air combat: hostile
    # aircraft shot down or the episode won); traffic episodes count their success
    obj = win.astype(np.float64).copy()
    for code, k, t in ((3, "sam_kills", "sam_total"), (4, "armor_kills", "armor_total")):
        sel = (scen == code) & (mm[:, M[t]] > 0)
        obj[sel] = mm[sel, M[k]] / mm[sel, M[t]]
    return {
        "sam_kill_frac": ratio(s("sam_kills"), s("sam_total")),
        "sam_kills_per_harm": ratio(s("sam_kills"), s("harm_shots")),
        "armor_kill_frac": ratio(s("armor_kills"), s("armor_total")),
        "exchange_ratio": ratio(s("red_shot"), max(s("blue_lost"), 1.0)),
        "objective_completion": float(obj.mean()),
        "depart_rate": float(mm[:, M["depart"]].mean()),
        "overload_rate": float((mm[:, M["nz_hold"]] > NZ_SUSTAIN_S).mean()),
        "nz_peak_max": float(mm[:, M["nz_peak"]].max()),
    }


def normalised(arm, floor, script, min_headroom=MIN_HEADROOM):
    """(arm - floor) / (script - floor); None when a value is undefined or the script's headroom over the floor is too small."""
    if arm is None or floor is None or script is None or abs(script - floor) < min_headroom * max(1.0, abs(script)):
        return None
    return (arm - floor) / (script - floor)


def summarise(r):
    """per-cell summary of one (policy, scenario, dr) run."""
    win, done, m = r["win"], r["done"], r["metrics"]
    n = len(win)
    p, lo, hi = wilson(int(win.sum()), n)
    d = done
    mm = m[d] if d.any() else m[:1]
    shots = mm[:, M["shots"]].sum()
    msl_in = mm[:, M["msl_in"]].sum()
    ccip = mm[:, M["ccip_err"]]
    first = mm[:, M["first_shot"]]
    return {
        "n": n, "unfinished": int((~done).sum()), "win": p, "lo": lo, "hi": hi, **mission_metrics(mm, win[d] if d.any() else win[:1]),
        "survival": float(mm[:, M["survived"]].mean()), "gcas_per_ep": float(mm[:, M["gcas"]].mean()),
        "terrain_death": float(np.isin(mm[:, M["crash_reason"]], (1, 2, 3)).mean()),
        "fuel_end": float(mm[:, M["fuel_end"]].mean()), "min_agl_p05": float(np.quantile(mm[:, M["min_agl"]], 0.05)),
        "shots_per_ep": float(shots / len(mm)), "waste_rate": float(mm[:, M["waste"]].sum() / max(shots, 1)),
        "dup_harm_per_ep": float(mm[:, M["dup_harm"]].mean()), "illegal_per_ep": float(mm[:, M["fallback"]].mean()),
        "missile_defeat_rate": float(mm[:, M["msl_defeated"]].sum() / msl_in) if msl_in > 0 else None,
        "sam_time_s": float(mm[:, M["sam_time"]].mean()),
        "ccip_err_m": float(ccip[ccip >= 0].mean()) if (ccip >= 0).any() else None,
        "first_shot_s": float(first[first >= 0].mean()) if (first >= 0).any() else None,
        "dither_per_s": float(r["dither"].mean()),
        "win_vector": "".join("1" if w else "0" for w in win),
    }


def evaluate_arm(spec, scenarios, drs, n, seed_base, hz, frame, verbose=True, batch=True):
    """-> list (one per training seed) of {"scen_drX": summary}.  batch: checkpoints that read the same observation at the
    same rate fly side by side in one simulator (the same worlds, bit for bit, as one at a time)."""
    from fresh_eval import FreshEval, scripted_actor, random_actor_factory
    from models.entity_attention import load_policy
    members = [spec] if spec in ("scripted", "random") else spec.split(",")
    groups = []                                              # [(obs_mode, hz, [(member, net)])]
    for member in members:
        net, obs_mode, mhz = None, "v2", hz
        if member not in ("scripted", "random"):
            net, ck = load_policy(member, "cuda"); net.eval()
            obs_mode = net.obs_mode
            mhz = int(ck.get("args", {}).get("hz", hz))
        if batch and groups and groups[-1][:2] == (obs_mode, mhz):
            groups[-1][2].append((member, net))
        else:
            groups.append((obs_mode, mhz, [(member, net)]))
    out = []
    for obs_mode, mhz, group in groups:
        k = len(group)
        cells = [{} for _ in group]
        for sc in scenarios:
            fe = FreshEval(sc, n, seed=seed_base, obs_mode=obs_mode, hz=mhz, frame=frame, copies=k)
            for dr in drs:
                if group[0][0] == "scripted":
                    act = scripted_actor
                elif group[0][0] == "random":
                    act = random_actor_factory(seed_base)
                else:
                    act = fe.policy_actor([net for _, net in group])
                r = fe.run(act, dr)
                for i, (member, _) in enumerate(group):
                    s = summarise({**r, **{key: r[key][i * n:(i + 1) * n] for key in ("win", "done", "metrics", "dither")}})
                    s["hz"] = mhz
                    cells[i][f"{sc}_dr{dr:g}"] = s
                    if verbose:
                        print(f"  {member[-40:]:40s} {sc:8s} dr {dr:g}: {100 * s['win']:5.1f}% [{100 * s['lo']:5.1f}, {100 * s['hi']:5.1f}] "
                              f"surv {100 * s['survival']:5.1f}% gcas {s['gcas_per_ep']:.2f} waste {100 * s['waste_rate']:4.1f}% dither {s['dither_per_s']:.2f}/s", flush=True)
            del fe
            torch.cuda.empty_cache()
        out.extend(cells)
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


def family(arm_name):
    """which interface an arm belongs to: every arm of rung 0 is v1, everything else v2."""
    return "v1" if arm_name.startswith("rung0") else "v2"


def metric_values(arm, cell, metric):
    """one value per training seed (None entries if the metric is undefined there)."""
    return [seed[cell].get(metric) for seed in arm]


def term_values(cfg, arm_name, arm, term):
    """per-seed values of `cell.metric` or `S(cell.metric)`; returns (array, None) or (None, reason)."""
    m = re.fullmatch(r"(S\()?(\w+_dr\d)\.(\w+)\)?", term.strip())
    if not m:
        return None, f"cannot parse term {term!r}"
    norm, cell, metric = bool(m.group(1)), m.group(2), m.group(3)
    if cell not in arm[0]:
        return None, f"cell {cell} not evaluated"
    v = metric_values(arm, cell, metric)
    if any(x is None for x in v):
        return None, f"{metric} undefined on {cell}"
    v = np.array(v, dtype=np.float64)
    if norm:
        fam = family(arm_name)
        floor, script = cfg.get(f"ref_{fam}_floor_{cell}_{metric}"), cfg.get(f"ref_{fam}_script_{cell}_{metric}")
        if floor is None or script is None:
            return None, f"no pinned {fam} reference for {cell}.{metric} (run train/make_refs.py)"
        s = normalised(v, float(floor), float(script), float(cfg.get("protocol_min_headroom", MIN_HEADROOM)))
        if s is None:
            return None, f"{cell}.{metric}: script headroom over the floor too small to gate"
        v = s
    return v, None


def expr_values(cfg, arm_name, arm, expr):
    """`term` or `mean(term, term, ...)` -> per-seed array."""
    expr = expr.strip()
    terms = [expr]
    if expr.startswith("mean("):
        terms = [t for t in expr[5:-1].split(",")]
    vals = []
    for t in terms:
        v, why = term_values(cfg, arm_name, arm, t)
        if v is None:
            return None, why
        vals.append(v)
    return np.mean(vals, axis=0), None


def check_rung(prereg, rung, arm_name, arms):
    """evaluate every `<rung>_*` rule of the pre-registration for one arm.  Returns [(key, condition, ok|None, detail)].
    Rule: conditions joined by " and "; `expr >= value | thr_name | <arm>+x | <arm>-x` or `expr == x`.  A condition that
    compares against another arm also needs, for primary rules with a "+", that arm to lie below the lower 95 % bound of
    the training-seed t-interval."""
    cfg = load_config(prereg)
    arm = arms[arm_name]
    results = []
    for key, rule in cfg.items():
        if not key.startswith(rung + "_") or not isinstance(rule, str) or not re.search(r">=|==", rule):
            continue
        if not re.match(r"\s*(S\(|mean\(|\w+_dr\d\.)", rule):                 # prose rule (probe, Elo, ...): checked by hand
            results.append((key, rule[:58], None, "manual check, not evaluated here")); continue
        for cond in rule.split(" and "):
            m = re.fullmatch(r"\s*(.+?)\s*(>=|==)\s*(.+?)\s*", cond)
            if not m:
                results.append((key, cond, None, "cannot parse")); continue
            expr, op, rhs = m.groups()
            v, why = expr_values(cfg, arm_name, arm, expr)
            if v is None:
                results.append((key, cond, None, why)); continue
            ref = re.fullmatch(r"(rung\w+?)([+-])(\w+(?:\.\d+)?)", rhs)
            base = None
            try:
                if ref:
                    other, sign, delta = ref.groups()
                    if other not in arms:
                        results.append((key, cond, None, f"needs arm {other} (--load)")); continue
                    base, why = expr_values(cfg, other, arms[other], expr)
                    if base is None:
                        results.append((key, cond, None, why)); continue
                    d = float(cfg.get(delta, delta))
                    target = float(base.mean()) + (d if sign == "+" else -d)
                else:
                    target = float(cfg.get(rhs, rhs))
            except ValueError:
                results.append((key, cond, None, f"unknown threshold {rhs!r} (run train/make_refs.py)")); continue
            mean = float(v.mean())
            ok = abs(mean - target) < 1e-9 if op == "==" else mean >= target
            detail = f"{mean:.4f} {op} {target:.4f}"
            if base is not None and "primary" in key and "+" in rhs:
                lo = t_interval(v)[1] if len(v) > 1 else float("-inf")
                ok = ok and lo > float(base.mean())
                detail += f", lower95 {lo:.4f} > {float(base.mean()):.4f}"
            results.append((key, cond, bool(ok), detail))
    if len(arm) < int(cfg.get("protocol_gating_seeds", 5)):
        results.append(("protocol", "seeds", False, f"{len(arm)} training seed(s), gating rungs need {cfg.get('protocol_gating_seeds', 5)}"))
    first = next(iter(arm[0].values()))
    if first["n"] < int(cfg.get("protocol_eval_episodes", 500)):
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
    ap.add_argument("--seed-base", type=int, default=None, help="default: protocol_eval_seed_base of train/prereg.yaml")
    ap.add_argument("--hz", type=int, default=5, help="decision rate of scripted / random arms (checkpoints use their own)")
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--load", nargs="*", default=[], help="result JSON files to merge")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--prereg", default=None)
    ap.add_argument("--rung", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.seed_base is None:
        a.seed_base = int(load_config(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prereg.yaml"))["protocol_eval_seed_base"])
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
    print("\nmission metrics (first training seed):")
    cols = ("sam_kill_frac", "armor_kill_frac", "exchange_ratio", "objective_completion", "depart_rate", "overload_rate")
    print("| cell | arm | " + " | ".join(cols) + " |")
    for c in cells:
        for name, arm in arms.items():
            if c in arm[0]:
                print(f"| {c} | {name} | " + " | ".join("-" if arm[0][c].get(k) is None else f"{arm[0][c][k]:.3f}" for k in cols) + " |")
    if a.prereg and a.rung:
        for name, arm in arms.items():
            if name == a.baseline or name in ("floor", "script") or (name.startswith("rung") and name != a.rung):   # references / earlier rungs
                continue
            res = check_rung(a.prereg, a.rung, name, arms)
            print(f"\n{a.rung} gates for arm {name}:")
            for key, cell, ok, why in res:
                print(f"  [{'PASS' if ok else ('????' if ok is None else 'FAIL')}] {key:24s} {cell:58s} {why}")
            print(f"  => {'PASS' if res and all(r[2] is True for r in res) else 'NOT PASSED'}")
    if a.out:
        json.dump({"args": vars(a), "arms": arms}, open(a.out, "w"))
        print("wrote", a.out)


if __name__ == "__main__":
    main()

"""eval_sam.py - ground-defence operators against frozen attacking aircraft, on the CPU simulator and the C99 runtime.

  legacy    the built-in site logic (10 Hz, switches targets freely)
  scripted  the same doctrine said in the operator's actions, once a second
  neural    an exported operator (--brain sam_ew.bin), once a second
  silent    every radar off throughout: what hiding alone scores
against the scripted tactician and the shipped neural pilot.  Every row flies the same episode seeds (SEAD, longer-reach
interceptor, coast and handoff, sensor physics, jammers on in every other episode).  An episode counts until it first ends.
"site reward" is the training objective summed over an episode's sites; "radar on" the share of living site-seconds
transmitting.
usage: python train/eval_sam.py [--brain sam_ew.bin] [--episodes 128] [--seed 900000]"""
import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
import viper_puffer as lib  # noqa: E402
from iface import METRIC_NAMES  # noqa: E402

KC_HIT, KC_LAUNCH, SIDE_SAM = 3, 2, 2
SUB = 5                                       # simulator steps (5 Hz) per operator decision (1 Hz)


def run(operator, blue, a):
    """one row: dict of per-episode arrays"""
    blocks = (False, True) if a.jam_w and a.rf & 4 else (False,)      # half the episodes without jammers, half with
    out = {k: [] for k in ("lost", "sites_lost", "sites", "success", "launches", "hits", "seconds", "reward", "alive", "on", "jam")}
    for p, jamming in enumerate(blocks):
        n = a.episodes // len(blocks)
        env = lib.ViperVecEnv(n, 1, "sead", a.level, seed=a.seed, num_threads=a.threads)
        env.set_sam_doctrine(a.doctrine)
        env.set_rf(a.rf, jam_blue_w=a.jam_w if jamming else 0.0)
        env.set_sam_external(operator != "legacy")
        if blue == "neural":
            env.use_brain(blue=True, script_cas=False)
        if operator == "neural":
            env.load_sam_brain(a.brain)
        env.set_episodes(a.seed + p * 100000 + np.arange(n), a.level)
        done = np.zeros(n, bool)
        row = {k: np.zeros(n) for k in ("lost", "sites_lost", "sites", "success", "launches", "hits", "seconds", "reward", "alive", "on")}
        quiet = np.zeros((n, lib.SAM_AGENTS, len(lib.SAM_ACT_BINS)), np.int32)
        quiet[..., 0] = lib.SAM_ACT_BINS[0] - 1                       # no target, radar off
        env.sam_rewards()
        step = 0
        while not done.all() and step < 5 * 1200:
            if step % SUB == 0:
                if operator == "scripted":
                    env.set_sam_actions(env.sam_teacher())
                elif operator == "neural":
                    env.sam_brain_actions()
                elif operator == "silent":
                    env.set_sam_actions(quiet)
                obs = env.sam_obs()[0]
                alive = obs[..., 30] > 0.5
                row["alive"] += alive.sum(1) * ~done
                row["on"] += (alive & (obs[..., 0] < 0.5)).sum(1) * ~done        # ownship value 0: radar off
            if blue == "neural":
                env.brain_actions()
                _, _, term, trunc = env.step()
            else:
                _, _, term, trunc = env.step(env.teacher_actions())
            step += 1
            row["reward"] += env.sam_rewards().sum(1) * ~done
            first = (term | trunc).astype(bool) & ~done
            if first.any():
                m = env.metrics()
                ev, count = env.kill_chain()
                for i in np.nonzero(first)[0]:
                    col = lambda k: m[i, METRIC_NAMES.index(k)]
                    row["lost"][i] = col("blue_lost") > 0
                    row["sites_lost"][i], row["sites"][i] = col("sam_kills"), col("sam_total")
                    row["success"][i] = col("success")
                    e = ev[i, :count[i]]
                    row["launches"][i] = ((e[:, 1] == KC_LAUNCH) & (e[:, 5] == SIDE_SAM)).sum()
                    row["hits"][i] = ((e[:, 1] == KC_HIT) & (e[:, 5] == SIDE_SAM)).sum()
                    row["seconds"][i] = step / SUB
                done |= first
        assert done.all(), "episodes did not end"
        for k, v in row.items():
            out[k].extend(v)
        out["jam"].extend([jamming] * n)
        env.close()
    return {k: np.array(v) for k, v in out.items()}


def summary(r):
    n = len(r["lost"])
    se = lambda x: 1.96 * np.std(x, ddof=1) / math.sqrt(len(x))
    p = r["lost"].mean()
    return (f"site reward {r['reward'].mean():+.3f} +-{se(r['reward']):.3f}  aircraft lost {p:.3f} +-{se(r['lost']):.3f}  "
            f"(clean {r['lost'][~r['jam']].mean():.3f}, jammed {r['lost'][r['jam']].mean() if r['jam'].any() else float('nan'):.3f})  "
            f"sites lost {r['sites_lost'].sum() / r['sites'].sum():.3f}  radar on {r['on'].sum() / max(1, r['alive'].sum()):.2f}  "
            f"interceptors/episode {r['launches'].mean():.2f}  hit share {r['hits'].sum() / max(1, r['launches'].sum()):.3f}  "
            f"attack success {r['success'].mean():.3f}  [{n} episodes]")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default=None, help="an exported operator; without it only the scripted rows run")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--doctrine", type=int, default=14)
    ap.add_argument("--rf", type=int, default=15)
    ap.add_argument("--jam-w", type=float, default=1000.0)
    ap.add_argument("--blue", default="scripted,neural")
    ap.add_argument("--operators", default=None, help="default: silent,legacy,scripted[,neural]")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    operators = (a.operators or ("silent,legacy,scripted,neural" if a.brain else "silent,legacy,scripted")).split(",")
    results = {}
    for blue in a.blue.split(","):
        for op in operators:
            r = results[(op, blue)] = run(op, blue, a)
            print(f"{op:8s} vs {blue:8s} pilot: {summary(r)}", flush=True)
        if "neural" in operators and "scripted" in operators:        # paired on the episode seeds
            diff = lambda k: results[("neural", blue)][k] - results[("scripted", blue)][k]
            half = lambda x: 1.96 * x.std(ddof=1) / math.sqrt(len(x))
            print(f"  neural - scripted, paired, vs {blue} pilot: " + ", ".join(
                f"{name} {diff(k).mean():+.3f} +-{half(diff(k)):.3f}" for k, name in
                (("reward", "site reward"), ("lost", "aircraft lost"), ("sites_lost", "sites lost per episode"))), flush=True)
    return results


if __name__ == "__main__":
    main()

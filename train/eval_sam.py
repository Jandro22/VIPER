"""eval_sam.py - ground-defence operators against frozen attacking aircraft, on the CPU simulator and the C99 runtime.

  silent    every radar off throughout: what hiding alone scores
  legacy    the built-in site logic (10 Hz, switches targets freely)
  scripted  the same doctrine said in the operator's actions, once a second
  ambush    pop-up ambush (sam_rules.py): dark until an aircraft is inside --ambush-km, once a second
  neural    an exported operator (--brain sam_ew.bin), once a second
against the scripted tactician and the shipped neural pilot.  --scenario strike (default): a ground-attack episode whose
convoy 1 to --def-sites sites defend, the bombers carrying --harms anti-radiation missiles as well; sead: the sites are the
target.  Every row flies the same episode seeds (longer-reach interceptor, coast and handoff, sensor physics, jammers on
in every other episode, optical trackers on the sites).  An episode counts until it first ends.  "reward" is the training
objective summed over an episode's sites; "radar on" the share of living site-seconds transmitting.
usage: python train/eval_sam.py [--brain sam_ew.bin] [--episodes 128] [--seed 900000] [--scenario strike|sead]"""
import argparse
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
import viper_puffer as lib  # noqa: E402
from iface import METRIC_NAMES  # noqa: E402
from sam_rules import ambush  # noqa: E402

KC_HIT, KC_LAUNCH, SIDE_SAM = 3, 2, 2
SUB = 5                                       # simulator steps (5 Hz) per operator decision (1 Hz)
CONVOY = 4.0                                  # armoured vehicles in a ground-attack convoy (viper_scenarios.c)
KEYS = ("lost", "sites_lost", "sites", "asset", "success", "launches", "hits", "seconds", "reward", "alive", "on")


def run(operator, blue, a):
    """one row: dict of per-episode arrays"""
    strike = a.scenario == "strike"
    blocks = (False, True) if a.jam_w and a.rf & 4 else (False,)      # half the episodes without jammers, half with
    out = {k: [] for k in KEYS + ("jam",)}
    for p, jamming in enumerate(blocks):
        n = a.episodes // len(blocks)
        env = lib.ViperVecEnv(n, 1, "cas" if strike else "sead", a.level, seed=a.seed, num_threads=a.threads)
        env.set_sam_doctrine(a.doctrine)
        env.set_rf(a.rf, jam_blue_w=a.jam_w if jamming else 0.0)
        env.set_sam_optics(1000.0 * a.optics_km)
        if strike:
            env.set_defended_strike(a.def_sites, a.harms)
        env.set_sam_external(operator != "legacy")
        if blue == "neural":
            env.use_brain(blue=True, script_cas=False)
        if operator == "neural":
            env.load_sam_brain(a.brain)
        env.set_episodes(a.seed + p * 100000 + np.arange(n), a.level)
        done = np.zeros(n, bool)
        row = {k: np.zeros(n) for k in KEYS}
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
                obs, mask = env.sam_obs()
                if operator == "ambush":
                    env.set_sam_actions(ambush(torch.from_numpy(obs), torch.from_numpy(mask), 1000.0 * a.ambush_km).numpy().astype(np.int32))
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
                    # share of the convoy's CONVOY armoured vehicles destroyed.  The armor_kills metric is armor_total (which
                    # counts the two flak units) less the vehicles alive, so it is 2 even with the convoy untouched
                    row["asset"][i] = 1.0 - (col("armor_total") - col("armor_kills")) / CONVOY if strike else 0.0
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


def half(x):
    """half-width of the 95 % interval of a mean over episodes"""
    return 1.96 * np.std(x, ddof=1) / math.sqrt(len(x))


def summary(r):
    n = len(r["lost"])
    asset = f"asset destroyed {r['asset'].mean():.3f}  " if r["asset"].any() else ""
    return (f"reward {r['reward'].mean():+.3f} +-{half(r['reward']):.3f}  {asset}attack success {r['success'].mean():.3f}  "
            f"aircraft lost {r['lost'].mean():.3f} +-{half(r['lost']):.3f}  sites lost {r['sites_lost'].sum() / max(1, r['sites'].sum()):.3f}  "
            f"radar on {r['on'].sum() / max(1, r['alive'].sum()):.2f}  interceptors/episode {r['launches'].mean():.2f}  "
            f"hit share {r['hits'].sum() / max(1, r['launches'].sum()):.3f}  {r['seconds'].mean():.0f} s  [{n} episodes]")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default=None, help="an exported operator; without it only the scripted rows run")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--scenario", choices=("strike", "sead"), default="strike")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--def-sites", type=int, default=3, help="strike: most sites around the convoy")
    ap.add_argument("--harms", type=int, default=2, help="strike: anti-radiation missiles each bomber also carries")
    ap.add_argument("--optics-km", type=float, default=20.0, help="range of the sites' optical tracker (0: none)")
    ap.add_argument("--ambush-km", type=float, default=16.0)
    ap.add_argument("--doctrine", type=int, default=14)
    ap.add_argument("--rf", type=int, default=15)
    ap.add_argument("--jam-w", type=float, default=1000.0)
    ap.add_argument("--blue", default="scripted,neural")
    ap.add_argument("--operators", default=None, help="default: silent,legacy,scripted,ambush[,neural]")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    operators = (a.operators or "silent,legacy,scripted,ambush" + (",neural" if a.brain else "")).split(",")
    results = {}
    for blue in a.blue.split(","):
        for op in operators:
            r = results[(op, blue)] = run(op, blue, a)
            print(f"{op:8s} vs {blue:8s} pilot: {summary(r)}", flush=True)
        for mine in ("ambush", "neural"):                       # paired on the episode seeds
            for ref in ("silent", "legacy", "scripted", "ambush"):
                if mine == ref or mine not in operators or ref not in operators:
                    continue
                diff = lambda k: results[(mine, blue)][k] - results[(ref, blue)][k]
                print(f"  {mine} - {ref}, paired, vs {blue} pilot: " + ", ".join(
                    f"{name} {diff(k).mean():+.3f} +-{half(diff(k)):.3f}" for k, name in
                    (("reward", "reward"), ("asset", "asset destroyed"), ("lost", "aircraft lost"),
                     ("sites_lost", "sites lost per episode"))), flush=True)
    return results


if __name__ == "__main__":
    main()

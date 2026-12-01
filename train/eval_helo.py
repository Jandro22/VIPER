"""eval_helo.py - the anti-armour helicopter mission on the CPU simulator and the C99 runtime: the scripted baselines and an
exported pilot on the same episode seeds.

  idle    hovers where it started: what doing nothing scores
  high    flies in high and fires when it can
  popup   nap-of-the-earth approach and pop-up attack
  neural  an exported pilot (--brain helo.bin), greedy

An episode counts until it first ends.  "reward" is the training objective summed over the episode, "armour" the vehicles
destroyed of four, "success" the whole convoy destroyed with the helicopter alive.
usage: python train/eval_helo.py [--brain helo.bin] [--episodes 128] [--seed 900001] [--levels 2,3]"""
import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
import viper_puffer as lib  # noqa: E402

SCRIPTS = {"idle": 0, "high": 1, "popup": 2}
END_SHOT, END_CRASH = 1, 2


def run(who, level, a):
    """the first finished episode of every seed: [episodes, 11] in viper_puffer.HELO_RESULTS order"""
    env = lib.HeloVecEnv(a.episodes, level, bool(a.island), 0)
    if who == "neural":
        env.load_brain(a.brain)
    env.set_episodes((a.seed + 7919 * np.arange(a.episodes)).astype(np.uint32))
    out = np.zeros((a.episodes, len(lib.HELO_RESULTS)), np.float32)
    done = np.zeros(a.episodes, bool)
    for _ in range(1600):                                  # 300 s at 0.2 s, and a margin
        if who == "neural":
            env.brain_actions()
        else:
            env.script(SCRIPTS[who])
        env.step()
        results, count = env.results()
        first = (count > 0) & ~done
        out[first] = results[first]
        done |= first
        if done.all():
            break
    assert done.all(), "episodes did not end"
    return out


def half(x):
    """half-width of the 95 % interval of a mean over episodes"""
    return 1.96 * np.std(x, ddof=1) / math.sqrt(len(x))


def column(r, name):
    return r[:, lib.HELO_RESULTS.index(name)]


def summary(r):
    c = lambda name: column(r, name)
    return (f"reward {c('ret').mean():+.3f} +-{half(c('ret')):.3f}  armour {c('armour').mean():.2f}  success {c('success').mean():.3f}  "
            f"shot down {(c('end') == END_SHOT).mean():.3f}  crashed {(c('end') == END_CRASH).mean():.3f}  "
            f"missiles {c('fired').mean():.2f}  teams destroyed {c('teams').mean():.2f}  exposed {c('exposed_s').mean():.0f} s  "
            f"{c('time_s').mean():.0f} s  [{len(r)} episodes]")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default=None, help="an exported pilot; without it only the scripted rows run")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--seed", type=int, default=900001)
    ap.add_argument("--levels", default="2,3")
    ap.add_argument("--island", type=int, default=1)
    ap.add_argument("--operators", default=None, help="default: idle,high,popup[,neural]")
    a = ap.parse_args(argv)
    who = (a.operators or "idle,high,popup" + (",neural" if a.brain else "")).split(",")
    results = {}
    for level in (int(x) for x in a.levels.split(",")):
        for w in who:
            r = results[(w, level)] = run(w, level, a)
            print(f"level {level} {w:7s}: {summary(r)}", flush=True)
        for mine, ref in (("popup", "high"), ("neural", "high"), ("neural", "popup"), ("neural", "idle")):
            if mine in who and ref in who:                 # paired on the episode seeds
                d = lambda k: column(results[(mine, level)], k) - column(results[(ref, level)], k)
                print(f"  level {level} {mine} - {ref}, paired: " + ", ".join(
                    f"{name} {d(k).mean():+.3f} +-{half(d(k)):.3f}" for k, name in
                    (("ret", "reward"), ("armour", "armour"), ("success", "success"))), flush=True)
    return results


if __name__ == "__main__":
    main()

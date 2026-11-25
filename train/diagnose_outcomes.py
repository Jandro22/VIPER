"""diagnose_outcomes.py - why do episodes end?  Win / timeout / death-cause breakdown for a checkpoint on one scenario.

  python train/diagnose_outcomes.py train/checkpoints/unified_gpu_v6.pt --scenario sead --dr 1.0 --episodes 400
Accepts everything eval_matrix.py accepts (.pt, .bin, router directory) plus the pseudo checkpoints `random` and `zero` (uniform-random / all-zero
action baselines: a policy-independent floor for each scenario).  Death causes come from the sim's own crash_reason of the ownship at episode end
(viper_types.h): hull/sink/lateral = terrain or runway impact, shot = killed by a missile (SAM or air-to-air), traffic / friendly = collisions.
Needs the built Python extension (viper_binding)."""
import argparse
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for extra in (os.environ.get("VIPER_BINDINGS"), os.path.join(ROOT, "bindings", "puffer")):
    if extra and os.path.isdir(extra): sys.path.insert(0, extra)
sys.path.insert(0, HERE)

CRASH = {0: "no crash", 1: "terrain/hull impact", 2: "terrain sink-rate", 3: "terrain lateral", 4: "NaN state", 5: "shot down (missile)", 6: "traffic collision", 7: "friendly collision"}


def breakdown(agent, scenario, dr, episodes, seed, n_envs=None, level=None):
    """FIRST-EPISODE protocol (as eval_matrix): `episodes` envs, each contributes exactly its first finished episode. `agent` must be built for `episodes` envs."""
    from common import ViperVecEnv
    import viper_binding as vb
    from eval_matrix import LEVELS
    env = ViperVecEnv(episodes, 1, scenario, LEVELS[scenario] if level is None else level, seed=seed)
    env.reset(); vb.set_dr_scale(env._h, float(dr), 1); agent.reset()
    out = Counter(); agl = []; done = np.zeros(episodes, bool)
    for _ in range(6000):
        o, r, t, tr = env.step(agent.step_actions(env))
        d = (t | tr).astype(bool); fin = d & ~done
        if fin.any():
            lc = vb.last_crash(env._h)
            for i in np.nonzero(fin)[0]:
                if tr[i]: out["timeout"] += 1
                elif r[i] > 0.5: out["WIN"] += 1
                else:
                    out[CRASH.get(int(lc[i][0]), f"crash#{lc[i][0]}") if int(lc[i][0]) else "lost (no crash flag)"] += 1; agl.append(float(lc[i][2]))
        done |= fin; agent.done(d)
        if done.all(): break
    env.close()
    n = int(done.sum())
    if n < episodes: out["unfinished at cap"] += episodes - n; n = episodes
    return out, n, agl


class Baseline:
    def __init__(self, mode, n):
        self.mode, self.n, self.rng = mode, n, np.random.default_rng(0)

    def reset(self): pass
    def done(self, m): pass

    def step_actions(self, env):
        n = env.observations.shape[0]
        if self.mode == "zero": return np.zeros((n, 7), np.int32)
        return np.stack([self.rng.integers(0, b, n) for b in (11, 11, 7, 5, 2, 5, 4)], 1).astype(np.int32)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint"); ap.add_argument("--scenario", default="sead"); ap.add_argument("--dr", type=float, nargs="+", default=[1.0])
    ap.add_argument("--episodes", type=int, default=400); ap.add_argument("--seed", type=int, default=1000); ap.add_argument("--envs", type=int, default=64, help="(ignored: one env per episode)")
    ap.add_argument("--level", type=int, default=None)
    a = ap.parse_args(argv)
    from eval_matrix import Agent
    agent = Baseline(a.checkpoint, a.episodes) if a.checkpoint in ("random", "zero") else Agent(a.checkpoint, a.episodes)
    for dr in a.dr:
        out, n, agl = breakdown(agent, a.scenario, dr, a.episodes, a.seed, a.envs, a.level)
        print(f"\n{a.checkpoint} | {a.scenario} | dr_scale {dr:g} | {n} episodes")
        for k, v in out.most_common():
            print(f"  {k:24s} {100 * v / n:5.1f}%  ({v})")
        if agl: print(f"  median AGL at non-win death: {np.median(agl):.0f} m")


if __name__ == "__main__":
    main()

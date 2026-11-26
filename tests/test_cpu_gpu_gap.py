"""test_cpu_gpu_gap.py - training runs on the GPU environment and deployment on the C core, so watch the mission-outcome gap
between them.  The scripted tactician plays the SAME episode seeds on both; the paired difference of the success vectors is
reported with a 95 % interval.  A cell is flagged when the interval lies entirely outside +-LIMIT points.
usage: python tests/test_cpu_gpu_gap.py [n=2000] [seed base] [scenarios...]"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from viper_puffer import ViperVecEnv, METRIC_NAMES  # noqa: E402
from fresh_eval import FreshEval, scripted_actor  # noqa: E402
from iface import LEVELS  # noqa: E402

LIMIT = 0.02
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 6600007
scenarios = sys.argv[3:] or ["cas", "sead", "traffic"]
flags = 0
for sc in scenarios:
    for dr in (0.0, 1.0):
        fe = FreshEval(sc, n, seed=seed)
        gpu = fe.run(scripted_actor, dr)
        seeds, level = fe.seeds, LEVELS[sc]
        del fe
        env = ViperVecEnv(n, 1, sc, level, seed=seed)
        env.set_curriculum(level)
        env.set_episodes(seeds, level)
        env.set_dr_scale(dr, reset=True)
        done = np.zeros(n, bool); win = np.zeros(n, bool)
        for _ in range(620 * 5):
            env.step(env.teacher_actions())
            fin = ((env.terminals | env.truncations) > 0) & ~done
            if fin.any():
                m = env.metrics()
                win[fin] = m[fin, METRIC_NAMES.index("success")] > 0.5
                done |= fin
            if done.all():
                break
        env.close()
        d = win.astype(float) - gpu["win"].astype(float)
        half = 1.96 * d.std(ddof=1) / np.sqrt(n)
        flag = d.mean() - half > LIMIT or d.mean() + half < -LIMIT
        flags += flag
        print(f"[{'FLAG' if flag else 'ok  '}] {sc:8s} dr {dr:g}: CPU {100 * win.mean():5.1f}%  GPU {100 * gpu['win'].mean():5.1f}%  "
              f"paired CPU-GPU {100 * d.mean():+5.2f} points [{100 * (d.mean() - half):+5.2f}, {100 * (d.mean() + half):+5.2f}]  "
              f"episodes that differ {int((d != 0).sum())}/{n}  unfinished {int((~done).sum())}/{int((~gpu['done']).sum())}", flush=True)
print("CPU/GPU OUTCOME GAP:", f"{flags} cell(s) beyond +-{100 * LIMIT:.0f} points" if flags else f"within +-{100 * LIMIT:.0f} points")
sys.exit(1 if flags else 0)

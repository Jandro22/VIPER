"""watch_policy.py - record a trained policy flying whole episodes on the C core and turn each into a replay page.
Works for every checkpoint, including the legacy-encoder ones of the ablation ladder that the game viewer cannot load.
usage: python tools/watch_policy.py ckpt.pt [--scenario sead] [--episodes 3] [--dr 1] [--seed 8200019] [--out build/watch]"""
import argparse
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from viper_puffer import ViperVecEnv, METRIC_NAMES  # noqa: E402
from models.entity_attention import load_policy  # noqa: E402
from iface import LEVELS  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("checkpoint")
ap.add_argument("--scenario", default="sead", choices=list(LEVELS))
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--dr", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=8200019)
ap.add_argument("--out", default=os.path.join(ROOT, "build", "watch"))
a = ap.parse_args()

net, ck = load_policy(a.checkpoint, "cpu")
net.eval()
hz = int(ck.get("args", {}).get("hz", 5))
legacy = net.obs_mode == "legacy"
level = LEVELS[a.scenario]
os.makedirs(a.out, exist_ok=True)
M = {n: i for i, n in enumerate(METRIC_NAMES)}
name = os.path.splitext(os.path.basename(a.checkpoint))[0]
for ep in range(a.episodes):
    seed = np.array([(ep * 7919 + a.seed) % 0x00FFFFFF + 1], np.uint32)
    env = ViperVecEnv(1, 1, a.scenario, level, seed=int(seed[0]), num_threads=1)
    env.set_config(frame=1, obs_mode=1 if legacy else 0)
    env.set_substeps(10 if hz == 10 else 20)
    env.set_episodes(seed, level)
    env.set_dr_scale(a.dr, reset=True)
    stem = os.path.join(a.out, f"{name}_{a.scenario}_{ep + 1}")
    env.acmi_start(0, stem + ".acmi", f"{name} {a.scenario} episode {ep + 1}")
    h = net.initial_state(1, "cpu")
    steps = 0
    with torch.no_grad():
        while steps < 620 * hz:
            core, h = net.step(torch.from_numpy(env.observations[:, :net.obs_dim].copy()), h)
            act, _ = net.act(core, torch.from_numpy(env.masks.copy()), deterministic=True)
            env.step(act.numpy().astype(np.int32))
            steps += 1
            env.acmi_record()          # after the step: the recorder closes itself on a tick-0 (fresh) episode
            if env.terminals[0] or env.truncations[0]:
                break
    env.acmi_stop()
    m = env.metrics()[0]
    env.close()
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "acmi_to_html.py"), stem + ".acmi", stem + ".html"], check=True,
                   stdout=subprocess.DEVNULL)
    outcome = "success" if m[M["success"]] > 0.5 else ("timed out" if m[M["survived"]] > 0.5 else "lost the aircraft")
    print(f"episode {ep + 1}: {outcome:17s} after {steps / hz:5.1f} s | SAM sites destroyed {int(m[M['sam_kills']])}/{int(m[M['sam_total']])} "
          f"| shots {int(m[M['shots']])} | {stem}.html")

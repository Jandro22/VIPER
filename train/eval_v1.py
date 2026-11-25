"""eval_v1.py - Rung 0: evaluate v1 checkpoints (code at commit 1752d82, checked out in a git worktree) under the v2 harness
protocol (first episode of n fixed seeds per cell, common seed set, Wilson intervals) and write the JSON that
eval_matrix.py --load merges.  The v1 code is imported from --root, never from this tree.
usage: python train/eval_v1.py --root <worktree> --arm rung0 ck_s0.pt ck_s1.pt ... --out build/rung0.json"""
import argparse
import ctypes
import json
import math
import os
import sys

import numpy as np


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", default="rung0")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--scenarios", nargs="+", default=["sead", "traffic", "bvr", "wvr", "cas"])
    ap.add_argument("--dr", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed-base", type=int, default=5000011)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    sys.path.insert(0, os.path.join(root, "bindings", "puffer"))
    sys.path.insert(0, os.path.join(root, "train"))
    import torch
    from gpu_env import GpuVecEnv
    from common import load_net
    from models.entity_attention import sample_actions
    levels = {"traffic": 3, "bvr": 2, "wvr": 2, "sead": 2, "cas": 2, "mixed": 3}
    seeds = ((np.arange(a.n, dtype=np.uint64) * 7919 + a.seed_base) % 0x00FFFFFF + 1).astype(np.uint32)
    arm = []
    for path in a.ckpts:
        net = load_net(path, torch.device("cuda")); net.eval()
        cells = {}
        for sc in a.scenarios:
            env = GpuVecEnv(a.n, sc, levels[sc], seed=a.seed_base)
            for dr in a.dr:
                env.set_curriculum(levels[sc])
                env.set_episode_samples(seeds, np.full(a.n, levels[sc], np.int32))
                env.set_dr_scale(dr, reset=True)
                if hasattr(env, "write_obs"):
                    env.write_obs()
                log = lambda: (env.log(), env._log)[1]
                base = log().clone()
                done = torch.zeros(a.n, dtype=torch.bool, device="cuda"); win = torch.zeros_like(done)
                h = net.initial_state(a.n, "cuda")
                for step in range(6200):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        lg, h = net.step(env.obs, h)
                    env.act.copy_(sample_actions(lg, True)[0].int()); env.step()
                    cur = log()
                    fin = (cur[:, 0] > base[:, 0]) & ~done
                    win |= fin & (cur[:, 1] > base[:, 1]); done |= fin
                    h = h * (1 - ((env.term | env.trunc) > 0).float()).unsqueeze(-1)
                    if step % 50 == 49 and bool(done.all()):
                        break
                w = win.cpu().numpy()
                p, lo, hi = wilson(int(w.sum()), a.n)
                cells[f"{sc}_dr{dr:g}"] = {"n": a.n, "unfinished": int((~done).sum()), "win": p, "lo": lo, "hi": hi, "win_vector": "".join("1" if x else "0" for x in w)}
                print(f"  {os.path.basename(path):40s} {sc:8s} dr {dr:g}: {100 * p:5.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}]", flush=True)
        arm.append(cells)
    json.dump({"arms": {a.arm: arm}}, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

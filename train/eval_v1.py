"""eval_v1.py - Rung 0: evaluate v1 (code at commit 1752d82, checked out in a git worktree) under the v2 harness protocol:
first episode of n fixed seeds per cell, the common seed set, greedy decisions, Wilson intervals and the same mission
metrics.  Arms: v1 checkpoints (one per training seed), `random` (uniform over the v1 action bins: the v1 floor) and
`scripted` (the v1 teacher).  The JSON merges into train/eval_matrix.py with --load.  The v1 code is imported from --root,
never from this tree; the worktree must be instrumented (tools/v1_instrument.py) and its GPU env rebuilt.

usage: python train/eval_v1.py --root <worktree> --out build/rung0.json rung0=a.pt,b.pt rung0_floor=random rung0_script=scripted"""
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


def mission_metrics(c, win):
    """same definitions as train/eval_matrix.mission_metrics; columns of c: scen, sam kills/total, armour kills/total,
    red shot down, blue lost."""
    ratio = lambda a, b: float(a) / float(b) if b > 0 else None
    scen = c[:, 0].astype(int)
    obj = win.astype(np.float64).copy()
    for code, k, t in ((3, 1, 2), (4, 3, 4)):
        sel = (scen == code) & (c[:, t] > 0)
        obj[sel] = c[sel, k] / c[sel, t]
    return {"sam_kill_frac": ratio(c[:, 1].sum(), c[:, 2].sum()), "armor_kill_frac": ratio(c[:, 3].sum(), c[:, 4].sum()),
            "exchange_ratio": ratio(c[:, 5].sum(), max(c[:, 6].sum(), 1.0)), "objective_completion": float(obj.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+", help="name=ck.pt[,ck.pt...] | name=random | name=scripted")
    ap.add_argument("--root", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["traffic", "bvr", "wvr", "sead", "cas", "mixed"])
    ap.add_argument("--dr", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    specs = [(s.partition("=")[0], s.partition("=")[2]) for s in a.arms]
    specs = [(n, s if s in ("random", "scripted") else ",".join(os.path.abspath(p) for p in s.split(","))) for n, s in specs]
    root = os.path.abspath(a.root)
    sys.path.insert(0, os.path.join(root, "bindings", "puffer"))
    sys.path.insert(0, os.path.join(root, "train"))
    import torch
    import gpu_env
    from gpu_env import GpuVecEnv
    from common import load_net
    from models import entity_attention as v1m
    levels = {"traffic": 3, "bvr": 2, "wvr": 2, "sead": 2, "cas": 2, "mixed": 3}
    seeds = ((np.arange(a.n, dtype=np.uint64) * 7919 + a.seed_base) % 0x00FFFFFF + 1).astype(np.uint32)
    lib = gpu_env._lib()
    lib.viper_cuda_env_counts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    bins = torch.tensor(list(v1m.ACT_BINS), device="cuda", dtype=torch.float32)
    out = {}
    for name, spec in specs:
        members = [spec] if spec in ("random", "scripted") else spec.split(",")
        arm = []
        for member in members:
            net = None
            if member not in ("random", "scripted"):
                net = load_net(member, torch.device("cuda")); net.eval()
            cells = {}
            for sc in a.scenarios:
                env = GpuVecEnv(a.n, sc, levels[sc], seed=a.seed_base)
                counts = torch.zeros(a.n, 8, device="cuda")
                for dr in a.dr:
                    gen = torch.Generator(device="cuda").manual_seed(a.seed_base)
                    env.set_curriculum(levels[sc])
                    env.set_episode_samples(seeds, np.full(a.n, levels[sc], np.int32))
                    env.set_dr_scale(dr, reset=True)
                    if hasattr(env, "write_obs"):
                        env.write_obs()
                    log = lambda: (env.log(), env._log)[1]
                    base = log().clone()
                    done = torch.zeros(a.n, dtype=torch.bool, device="cuda"); win = torch.zeros_like(done)
                    got = torch.zeros(a.n, 8, device="cuda")
                    h = net.initial_state(a.n, "cuda") if net is not None else None
                    for step in range(6200):
                        if member == "random":
                            u = torch.rand(a.n, len(bins), device="cuda", generator=gen)
                            env.act.copy_((u * bins).int())
                        elif member == "scripted":
                            env.act.copy_(env.teacher_actions())
                        else:
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                lg, h = net.step(env.obs, h)
                            env.act.copy_(v1m.sample_actions(lg, True)[0].int())
                        env.step()
                        cur = log()
                        fin = (cur[:, 0] > base[:, 0]) & ~done
                        if bool(fin.any()):
                            assert lib.viper_cuda_env_counts(env.envs.data_ptr(), a.n, counts.data_ptr(), ctypes.c_void_p(env.stream)) == 0
                            got = torch.where(fin.unsqueeze(-1), counts, got)
                        win |= fin & (cur[:, 1] > base[:, 1]); done |= fin
                        if h is not None:
                            h = h * (1 - ((env.term | env.trunc) > 0).float()).unsqueeze(-1)
                        if step % 50 == 49 and bool(done.all()):
                            break
                    w, d, c = win.cpu().numpy(), done.cpu().numpy(), got.cpu().numpy()
                    p, lo, hi = wilson(int(w.sum()), a.n)
                    cell = {"n": a.n, "unfinished": int((~d).sum()), "win": p, "lo": lo, "hi": hi,
                            "win_vector": "".join("1" if x else "0" for x in w), **mission_metrics(c[d] if d.any() else c[:1], w[d] if d.any() else w[:1])}
                    cells[f"{sc}_dr{dr:g}"] = cell
                    print(f"  {name:14s} {os.path.basename(member)[-34:]:34s} {sc:8s} dr {dr:g}: {100 * p:5.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}]", flush=True)
                del env
                torch.cuda.empty_cache()
            arm.append(cells)
        out[name] = arm
    json.dump({"args": vars(a), "arms": out}, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

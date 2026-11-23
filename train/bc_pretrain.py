"""bc_pretrain.py - Phase 1: behavioural-cloning warm start from the scripted C autopilot (viper_autopilot.c).

The autopilot labels every state; the behaviour policy executes a *perturbed* version of those labels so the
dataset covers recovery states (DAgger-flavoured), while the student is trained on the clean teacher labels.
usage: python train/bc_pretrain.py [--transitions 2000000] [--updates 4000] [--scenario traffic] [--level 2]
"""
import argparse
import os
import time

import numpy as np
import torch

from common import ViperVecEnv, ACT_BINS, ViperNet, device, evaluate, print_eval, ROOT
from models.entity_attention import bc_loss, split_logits


def collect(env, steps, rng, p_shift=0.25, p_random=0.02):
    N = env.total_agents
    obs = np.empty((steps, N, env.observations.shape[1]), dtype=np.float16)
    lab = np.empty((steps, N, len(ACT_BINS)), dtype=np.uint8)
    don = np.zeros((steps, N), dtype=np.uint8)
    bins = np.array(ACT_BINS)
    env.reset()
    for t in range(steps):
        teacher = env.teacher_actions()
        obs[t] = env.observations
        lab[t] = teacher
        ex = teacher.copy()
        shift = rng.random(N) < p_shift
        d = rng.integers(-1, 2, (N, 2))
        ex[shift, :2] = np.clip(ex[shift, :2] + d[shift], 0, bins[:2] - 1)
        rnd = rng.random(N) < p_random
        if rnd.any():
            ex[rnd] = (rng.random((rnd.sum(), len(bins))) * bins).astype(np.int32)
        _, _, te, tr = env.step(ex)
        don[t] = (te | tr)
    return obs, lab, don


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scenario", default="traffic")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "checkpoints", "bc.pt"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    dev = device()
    env = ViperVecEnv(a.envs, 1, a.scenario, a.level, seed=a.seed + 1)
    steps = a.transitions // a.envs
    t0 = time.time()
    obs, lab, don = collect(env, steps, rng)
    env.close()
    print(f"collected {steps * a.envs:,} transitions in {time.time() - t0:.0f}s "
          f"({don.sum()} episode ends); obs {obs.nbytes / 1e9:.2f} GB")

    net = ViperNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.updates, pct_start=0.1)
    S, N, T = steps, a.envs, a.seq
    t0 = time.time()
    for u in range(a.updates):
        ei = rng.integers(0, N, a.batch)
        si = rng.integers(0, S - T, a.batch)
        idx_t = si[None, :] + np.arange(T)[:, None]            # [T,B]
        idx_e = np.broadcast_to(ei[None, :], idx_t.shape)
        o = torch.from_numpy(obs[idx_t, idx_e].astype(np.float32)).to(dev)       # [T,B,284]
        y = torch.from_numpy(lab[idx_t, idx_e].astype(np.int64)).to(dev)
        dprev = np.zeros((T, a.batch), dtype=np.float32)
        dprev[1:] = don[idx_t[:-1], idx_e[:-1]]
        dprev = torch.from_numpy(dprev).to(dev)
        logits, _, _ = net.unroll(o, net.initial_state(a.batch, dev), dprev)
        loss = bc_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if u % 250 == 0 or u == a.updates - 1:
            with torch.no_grad():
                accs = [(l.argmax(-1) == y[..., i]).float().mean().item() for i, l in enumerate(split_logits(logits))]
            print(f"upd {u:5d} loss {loss.item():.3f} acc/branch " + " ".join(f"{x:.2f}" for x in accs) +
                  f"  [{time.time() - t0:.0f}s]", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({"model": net.state_dict(), "args": vars(a)}, a.out)
    print("saved", a.out)
    print("evaluating BC policy (deterministic) on", a.scenario)
    res = evaluate(net, dev, a.scenario, a.level, n_envs=128, episodes=300)
    print_eval(res)


if __name__ == "__main__":
    main()

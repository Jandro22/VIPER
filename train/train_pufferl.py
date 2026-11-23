"""train_pufferl.py - recurrent PPO + GAE with automatic curriculum progression (Phase 2).

PufferLib itself could not be installed in this environment (it does not build on Windows / Python 3.14), so this
is a self-contained PuffeRL-style trainer on the same vector-env contract: zero-copy shared buffers, a C thread
pool stepping envs while the GPU runs the policy, GRU state carried across the rollout, an auto-curriculum that
advances when the rolling success rate crosses a threshold, and an optional decaying behaviour-cloning anchor
(teacher labels from the C autopilot) so the policy never forgets the warm start.

usage: python train/train_pufferl.py --config train/configs/stage1_flight_traffic.yaml [--init train/checkpoints/bc.pt]
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import torch

from common import (ViperVecEnv, ViperNet, device, evaluate, print_eval, load_config, ROOT)
from models.entity_attention import sample_actions, evaluate_actions, bc_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--total-steps", type=float, default=None)
    ap.add_argument("--minutes", type=float, default=None, help="stop after this wall-clock budget")
    a = ap.parse_args()
    c = load_config(a.config)
    total = int(a.total_steps if a.total_steps else c.get("total_steps", 20_000_000))
    out = a.out or os.path.join(ROOT, "train", "checkpoints", c.get("name", "stage") + ".pt")
    dev = device()
    torch.manual_seed(int(c.get("seed", 0)))
    N, T = int(c.get("num_envs", 512)), int(c.get("horizon", 64))
    scenario = c.get("scenario", "traffic")
    level = int(c.get("curriculum_start", 0))
    max_level = int(c.get("curriculum_max", 6))

    env = ViperVecEnv(N, int(c.get("num_agents", 1)), scenario, level, seed=int(c.get("seed", 0)) + 11)
    NA = env.total_agents
    net = ViperNet().to(dev)
    if a.init:
        ck = torch.load(a.init, map_location=dev)
        net.load_state_dict(ck["model"] if "model" in ck else ck)
        print("initialised from", a.init)
    opt = torch.optim.Adam(net.parameters(), lr=float(c.get("lr", 1e-4)), eps=1e-5)
    gamma, lam = float(c.get("gamma", 0.995)), float(c.get("gae_lambda", 0.95))
    clip, ent_c, vf_c = float(c.get("clip", 0.2)), float(c.get("ent_coef", 0.002)), float(c.get("vf_coef", 0.5))
    epochs, n_mb = int(c.get("epochs", 3)), int(c.get("minibatches", 4))
    bc0, bc_iters = float(c.get("bc_coef", 0.3)), int(c.get("bc_decay_iters", 150))
    warm = int(c.get("critic_warmup_iters", 6))
    up_thresh = float(c.get("advance_success", 0.8))
    lr0 = opt.param_groups[0]["lr"]
    dev_priv = bool(c.get("use_privileged", True))

    obs_b = torch.zeros(T, NA, env.observations.shape[1], device=dev)
    act_b = torch.zeros(T, NA, 7, dtype=torch.long, device=dev)
    teach_b = torch.zeros(T, NA, 7, dtype=torch.long, device=dev)
    logp_b = torch.zeros(T, NA, device=dev)
    rew_b = torch.zeros(T, NA, device=dev)
    done_b = torch.zeros(T, NA, device=dev)
    val_b = torch.zeros(T, NA, device=dev)
    priv_b = torch.zeros(T, NA, 16, device=dev)

    env.reset()
    h = net.initial_state(NA, dev)
    done_prev = torch.zeros(NA, device=dev)
    steps_done, it = 0, 0
    t_start = time.time()
    ep_hist = deque(maxlen=20)            # (episodes, successes) deltas per iteration
    last_log = env.log()
    best = -1.0
    print(f"PPO: {NA} agents x {T} horizon = {NA * T:,} steps/iter, scenario={scenario}, level={level}, device={dev}")

    while steps_done < total:
        if a.minutes and (time.time() - t_start) / 60.0 > a.minutes:
            break
        net.eval()
        h0 = h.clone()
        dprev_b = torch.zeros(T, NA, device=dev)
        t_roll = time.time()
        with torch.inference_mode():
            for t in range(T):
                obs = torch.from_numpy(env.observations).to(dev)
                obs_b[t] = obs
                dprev_b[t] = done_prev
                h = h * (1.0 - done_prev).unsqueeze(-1)
                logits, h = net.step(obs, h)
                pv = torch.from_numpy(env.privileged()).to(dev) if dev_priv else None
                if pv is not None:
                    priv_b[t] = pv
                val_b[t] = net.value(h, pv)
                acts, logp, _ = sample_actions(logits)
                act_b[t], logp_b[t] = acts, logp
                if bc0 > 0 and it < bc_iters:
                    teach_b[t] = torch.from_numpy(env.teacher_actions()).to(dev).long()
                _, r, te, tr = env.step(acts.cpu().numpy().astype(np.int32))
                rew_b[t] = torch.from_numpy(r).to(dev)
                d = torch.from_numpy((te | tr).astype(np.float32)).to(dev)
                done_b[t] = d
                done_prev = d
            obs = torch.from_numpy(env.observations).to(dev)
            h_last = h * (1.0 - done_prev).unsqueeze(-1)
            _, h_last = net.step(obs, h_last)
            nv = net.value(h_last, torch.from_numpy(env.privileged()).to(dev) if dev_priv else None)
        t_roll = time.time() - t_roll

        # GAE
        adv = torch.zeros(T, NA, device=dev)
        last = torch.zeros(NA, device=dev)
        for t in reversed(range(T)):
            nxt = nv if t == T - 1 else val_b[t + 1]
            nonterm = 1.0 - done_b[t]
            delta = rew_b[t] + gamma * nxt * nonterm - val_b[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + val_b

        # PPO update over env-subsets (full sequences, GRU re-unrolled from the stored h0)
        net.train()
        for g in opt.param_groups:
            g["lr"] = lr0 * max(0.1, 1.0 - steps_done / total)
        pg_on = it >= warm
        bc_coef = bc0 * max(0.0, 1.0 - it / max(1, bc_iters))
        stats = np.zeros(4)
        for ep in range(epochs):
            perm = torch.randperm(NA, device=dev)
            for mb in perm.chunk(n_mb):
                logits, v, _ = net.unroll(obs_b[:, mb], h0[mb], dprev_b[:, mb], priv_b[:, mb] if dev_priv else None)
                nlp, ent = evaluate_actions(logits, act_b[:, mb])
                ratio = (nlp - logp_b[:, mb]).exp()
                A = adv[:, mb]
                A = (A - A.mean()) / (A.std() + 1e-8)
                pg = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vl = 0.5 * (v - ret[:, mb]).pow(2).mean()
                loss = vf_c * vl - ent_c * ent.mean()
                if pg_on:
                    loss = loss + pg
                if bc_coef > 0:
                    loss = loss + bc_coef * bc_loss(logits, teach_b[:, mb])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                stats += np.array([pg.item(), vl.item(), ent.mean().item(), ratio.mean().item()])
        stats /= epochs * n_mb

        steps_done += NA * T
        it += 1
        lg = env.log()
        d_ep, d_ok = lg["episodes"] - last_log["episodes"], lg["successes"] - last_log["successes"]
        last_log = lg
        ep_hist.append((d_ep, d_ok))
        te_, ts_ = sum(x[0] for x in ep_hist), sum(x[1] for x in ep_hist)
        rate = ts_ / te_ if te_ > 20 else 0.0
        if it % 5 == 0 or it == 1:
            sps = NA * T / max(1e-6, (time.time() - t_roll - t_start) if False else (t_roll + 1e-6))
            print(f"it {it:4d} steps {steps_done / 1e6:6.2f}M lvl {level} succ(20it) {rate:5.1%} "
                  f"R/step {rew_b.mean().item():+.4f} ent {stats[2]:.2f} vl {stats[1]:.4f} bc {bc_coef:.2f} "
                  f"rollout {NA * T / t_roll / 1000:.0f}k sps  [{(time.time() - t_start) / 60:.1f} min]", flush=True)
        if te_ > 100 and rate >= up_thresh and level < max_level:
            level += 1
            env.set_curriculum(level)
            ep_hist.clear()
            print(f"  >>> curriculum -> level {level}")
        if it % 25 == 0:
            torch.save({"model": net.state_dict(), "steps": steps_done, "level": level}, out)

    torch.save({"model": net.state_dict(), "steps": steps_done, "level": level}, out)
    env.close()
    print("saved", out, f"after {steps_done:,} steps in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

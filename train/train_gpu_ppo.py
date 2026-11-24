"""train_gpu_ppo.py - fully GPU-resident recurrent PPO: the simulator (viper_cuda_env.dll), the policy, rollout buffers and
the PPO update all live in VRAM; the only host traffic is logging. Recipe = the verified-stable one: branch-weighted entropy,
target_kl early stop, KL anchor, critic warm-up (value-only, detached trunk), timeout bootstrapping from the saved final
observation. usage: python train/train_gpu_ppo.py --config train/configs/stage1_flight_traffic.yaml --init bc.pt --minutes 3"""
import argparse
import os
import time

import numpy as np
import torch

from common import ViperNet, load_config, device, ROOT
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions, evaluate_actions, bc_loss, padded_logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--total-steps", type=float, default=None)
    ap.add_argument("--critic-warmup-iters", type=int, default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    dev = device()
    torch.manual_seed(int(c.get("seed", 0)))
    N, T = a.envs, int(c.get("horizon", 64))
    level = int(c.get("curriculum_start", 0)); max_level = int(c.get("curriculum_max", 6))
    env = GpuVecEnv(N, c.get("scenario", "traffic"), level, seed=int(c.get("seed", 0)) + 3)
    net = ViperNet().to(dev)
    anchor = None
    if a.init:
        ck = torch.load(a.init, map_location=dev); net.load_state_dict(ck["model"] if "model" in ck else ck)
    kl_coef = float(c.get("kl_coef", 0.0))
    if kl_coef > 0 and a.init:
        anchor = ViperNet().to(dev); anchor.load_state_dict(net.state_dict()); anchor.eval()
        for p_ in anchor.parameters(): p_.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=float(c.get("lr", 1e-4)), eps=1e-5, fused=True)
    gamma, lam = float(c.get("gamma", 0.995)), float(c.get("gae_lambda", 0.95))
    clip, ent_c, vf_c = float(c.get("clip", 0.2)), float(c.get("ent_coef", 0.0005)), float(c.get("vf_coef", 0.5))
    epochs, n_mb = int(c.get("epochs", 2)), int(c.get("minibatches", 4))
    bc0, bc_iters, bc_floor = float(c.get("bc_coef", 0.0)), int(c.get("bc_decay_iters", 1000)), float(c.get("bc_floor", 0.0))
    target_kl = float(c.get("target_kl", 0.0))
    warm = a.critic_warmup_iters if a.critic_warmup_iters is not None else int(c.get("critic_warmup_iters", 10))
    total = int(a.total_steps or c.get("total_steps", 1e9))
    up = float(c.get("advance_success", 0.9)); min_eps = int(c.get("curriculum_min_episodes", 400))
    out = a.out or os.path.join(ROOT, "train", "checkpoints", c.get("name", "gpu") + "_gpu.pt")
    lr0 = opt.param_groups[0]["lr"]

    f32 = dict(device=dev, dtype=torch.float32)
    obs_b = torch.zeros(T, N, 289, **f32); act_b = torch.zeros(T, N, 7, dtype=torch.long, device=dev)
    teach_b = torch.zeros(T, N, 7, dtype=torch.long, device=dev)
    logp_b = torch.zeros(T, N, **f32); rew_b = torch.zeros(T, N, **f32); done_b = torch.zeros(T, N, **f32)
    term_b = torch.zeros(T, N, **f32); trunc_b = torch.zeros(T, N, **f32); val_b = torch.zeros(T, N, **f32)
    priv_b = torch.zeros(T, N, 16, **f32); fobs_b = torch.zeros(T, N, 289, **f32); fpriv_b = torch.zeros(T, N, 16, **f32)
    hpost_b = torch.zeros(T, N, 128, **f32); dprev_b = torch.zeros(T, N, **f32)
    h = net.initial_state(N, dev); done_prev = torch.zeros(N, device=dev)
    steps, it = 0, 0
    t_start = time.time(); last = env.log(); hist = []
    print(f"GPU PPO: {N} envs x {T} = {N*T:,} steps/iter, scenario={c.get('scenario')} level={level}", flush=True)

    while steps < total and (time.time() - t_start) / 60 < a.minutes:
        net.eval(); h0 = h.clone()
        torch.cuda.synchronize(); t_r = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t in range(T):
                obs_b[t].copy_(env.obs); dprev_b[t] = done_prev
                h = h * (1 - done_prev).unsqueeze(-1)
                logits, h = net.step(env.obs, h)
                pv = env.privileged(); priv_b[t].copy_(pv)
                val_b[t] = net.value(h, pv).float()
                acts, logp, _ = sample_actions(logits)
                act_b[t] = acts; logp_b[t] = logp
                if bc0 > 0 and (it < bc_iters or bc_floor > 0):
                    teach_b[t] = env.teacher_actions().long()
                env.act.copy_(acts.int())
                env.step()
                rew_b[t] = env.rew; term_b[t] = env.term.float(); trunc_b[t] = env.trunc.float()
                fobs_b[t].copy_(env.fobs); fpriv_b[t].copy_(env.fpriv); hpost_b[t] = h
                done_prev = ((env.term | env.trunc) > 0).float(); done_b[t] = done_prev
            nv = net.value(net.step(env.obs, h * (1 - done_prev).unsqueeze(-1))[1], env.privileged()).float()
            tmask = trunc_b > 0                                          # timeout bootstrap from the saved final observation
            trunc_val = torch.zeros(T, N, device=dev)
            if tmask.any():
                fh = net.step(fobs_b[tmask], hpost_b[tmask])[1]
                trunc_val[tmask] = net.value(fh, fpriv_b[tmask]).float()
        torch.cuda.synchronize(); t_roll = time.time() - t_r

        adv = torch.zeros(T, N, device=dev); last_a = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nxt = nv if t == T - 1 else val_b[t + 1]
            nxt = torch.where(trunc_b[t] > 0, trunc_val[t], nxt)
            delta = rew_b[t] + gamma * nxt * (1 - term_b[t]) - val_b[t]
            last_a = delta + gamma * lam * (1 - done_b[t]) * last_a
            adv[t] = last_a
        ret = adv + val_b

        t_u = time.time(); net.train()
        for g in opt.param_groups: g["lr"] = lr0 * max(0.1, 1 - steps / total) if total < 1e9 else lr0
        pg_on = it >= warm
        bc_coef = max(bc_floor if bc0 > 0 else 0.0, bc0 * max(0.0, 1 - it / max(1, bc_iters)))
        stop = False
        for ep in range(epochs):
            if stop: break
            perm = torch.randperm(N, device=dev)
            for mb in perm.chunk(n_mb):
                A = adv[:, mb]; A = (A - A.mean()) / (A.std() + 1e-8)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, v, _ = net.unroll(obs_b[:, mb], h0[mb], dprev_b[:, mb], priv_b[:, mb], detach_value=not pg_on)
                    nlp, ent = evaluate_actions(logits, act_b[:, mb])
                    ratio = (nlp - logp_b[:, mb]).exp()
                    pg = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                    vl = 0.5 * (v - ret[:, mb]).pow(2).mean()
                    if pg_on:
                        loss = vf_c * vl - ent_c * ent.mean() + pg
                        if bc_coef > 0: loss = loss + bc_coef * bc_loss(logits, teach_b[:, mb])
                        if anchor is not None:
                            with torch.no_grad(): al, _, _ = anchor.unroll(obs_b[:, mb], h0[mb], dprev_b[:, mb], None)
                            ap_, cp_ = padded_logp(al), padded_logp(logits)
                            loss = loss + kl_coef * (ap_.exp() * (ap_ - cp_)).sum(-1).sum(-1).mean()
                    else:
                        loss = vf_c * vl
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                if pg_on and target_kl > 0 and ((ratio - 1) - torch.log(ratio)).mean().item() > 1.5 * target_kl:
                    stop = True; break
        torch.cuda.synchronize(); t_upd = time.time() - t_u
        steps += N * T; it += 1
        if it % 5 == 0 or it == 1:
            cur = env.log(); dE, dS = cur[0] - last[0], cur[1] - last[1]; last = cur
            hist.append((dE, dS)); hist = hist[-8:]
            te, ts = sum(x[0] for x in hist), sum(x[1] for x in hist); rate = ts / max(1, te)
            print(f"it {it:4d} steps {steps/1e6:7.2f}M lvl {level} succ {rate:5.1%} (eps {te}) ent {ent.mean().item():.2f} "
                  f"rollout {t_roll*1000:.0f}ms update {t_upd*1000:.0f}ms end2end {N*T/(t_roll+t_upd)/1000:.0f}k SPS "
                  f"[{(time.time()-t_start)/60:.1f} min]", flush=True)
            if te >= min_eps and rate >= up and level < max_level:
                level += 1; env.set_curriculum(level); hist = []; print(f"  >>> curriculum -> level {level}", flush=True)
    torch.save({"model": net.state_dict(), "steps": steps, "level": level}, out)
    print("saved", out, f"{steps:,} steps in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

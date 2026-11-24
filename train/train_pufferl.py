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
from models.entity_attention import sample_actions, evaluate_actions, bc_loss, OWN_DIM, padded_logp
from league import League, LeagueDriver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--total-steps", type=float, default=None)
    ap.add_argument("--anchor", default=None, help="frozen policy for the KL anchor (default: --init)")
    ap.add_argument("--critic-warmup-iters", type=int, default=None)
    ap.add_argument("--minutes", type=float, default=None, help="stop after this wall-clock budget")
    a = ap.parse_args()
    c = load_config(a.config)
    total = int(a.total_steps if a.total_steps else c.get("total_steps", 20_000_000))
    out = a.out or os.path.join(ROOT, "train", "checkpoints", c.get("name", "stage") + ".pt")
    dev = device()
    amp_enabled = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(int(c.get("seed", 0)))
    N, T = int(c.get("num_envs", 512)), int(c.get("horizon", 64))
    scenario = c.get("scenario", "traffic")
    level = int(c.get("curriculum_start", 0))
    max_level = int(c.get("curriculum_max", 6))

    env = ViperVecEnv(N, int(c.get("num_agents", 1)), scenario, level, seed=int(c.get("seed", 0)) + 11)
    NA = env.total_agents
    net = ViperNet().to(dev)
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"] if "model" in ck else ck)
        print("initialised from", a.init)
    kl_coef = float(c.get("kl_coef", 0.0))
    anchor = None
    if kl_coef > 0:
        anchor = ViperNet().to(dev)
        ack = torch.load(a.anchor or a.init, map_location=dev, weights_only=False)
        anchor.load_state_dict(ack["model"] if "model" in ack else ack)
        anchor.eval()
        for q_ in anchor.parameters():
            q_.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=float(c.get("lr", 1e-4)), eps=1e-5, fused=(dev.type == "cuda"))
    gamma, lam = float(c.get("gamma", 0.995)), float(c.get("gae_lambda", 0.95))
    clip, ent_c, vf_c = float(c.get("clip", 0.2)), float(c.get("ent_coef", 0.002)), float(c.get("vf_coef", 0.5))
    epochs, n_mb = int(c.get("epochs", 3)), int(c.get("minibatches", 4))
    bc_floor = float(c.get("bc_floor", 0.0))
    target_kl = float(c.get("target_kl", 0.0))
    bc0, bc_iters = float(c.get("bc_coef", 0.3)), int(c.get("bc_decay_iters", 150))
    warm = int(a.critic_warmup_iters if a.critic_warmup_iters is not None else c.get("critic_warmup_iters", 10))
    up_thresh = float(c.get("advance_success", 0.8))
    curriculum_min = int(c.get("curriculum_min_episodes", 200))
    mode_window = int(c.get("curriculum_mode_window", curriculum_min))
    lr0 = opt.param_groups[0]["lr"]
    dev_priv = bool(c.get("use_privileged", True))

    league = League(int(c.get("league_size", 64)))
    driver = None
    na_env = env.num_agents
    if c.get("league", False):
        driver = LeagueDriver(env, net, league, dev, np.random.default_rng(int(c.get("seed", 0)) + 5),
                              p_current=float(c.get("p_current", 0.5)), p_hist=float(c.get("p_hist", 0.3)))
        league.add(net, "init")
        for ex in c.get("exploiter_profiles", []) if isinstance(c.get("exploiter_profiles"), list) else []:
            pass
    league_every = int(c.get("league_every", 10))
    league_rotate = int(c.get("league_rotate", 8))
    prev_ticks = np.array(env.ticks())

    obs_b = torch.zeros(T, NA, env.observations.shape[1], device=dev)
    act_b = torch.zeros(T, NA, 7, dtype=torch.long, device=dev)
    teach_b = torch.zeros(T, NA, 7, dtype=torch.long, device=dev)
    logp_b = torch.zeros(T, NA, device=dev)
    rew_b = torch.zeros(T, NA, device=dev)
    done_b = torch.zeros(T, NA, device=dev)
    term_b = torch.zeros(T, NA, device=dev)
    trunc_b = torch.zeros(T, NA, device=dev)
    trunc_next_val_b = torch.zeros(T, NA, device=dev)
    val_b = torch.zeros(T, NA, device=dev)
    priv_b = torch.zeros(T, NA, 16, device=dev)

    env.reset()
    if driver:
        driver.assign()
    prev_ticks = np.array(env.ticks())
    h = net.initial_state(NA, dev)
    done_prev = torch.zeros(NA, device=dev)
    steps_done, it = 0, 0
    t_start = time.time()
    ep_hist = deque(maxlen=curriculum_min)
    mode_hist = {0: deque(maxlen=mode_window), 1: deque(maxlen=mode_window)}
    last_log = env.log()
    best = -1.0
    print(f"PPO: {NA} agents x {T} horizon = {NA * T:,} steps/iter, scenario={scenario}, level={level}, device={dev}, bf16={amp_enabled}")

    while steps_done < total:
        if a.minutes and (time.time() - t_start) / 60.0 > a.minutes:
            break
        net.eval()
        h0 = h.clone()
        dprev_b = torch.zeros(T, NA, device=dev)
        t_roll = time.time()
        env_step_s = 0.0
        rollout_infer_s = 0.0
        with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            for t in range(T):
                t_infer = time.perf_counter()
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
                if bc0 > 0 and (it < bc_iters or bc_floor > 0):
                    teach_b[t] = torch.from_numpy(env.teacher_actions()).to(dev).long()
                act_np = acts.cpu().numpy().astype(np.int32)
                rollout_infer_s += time.perf_counter() - t_infer
                episode_modes = env.observations[:, OWN_DIM:OWN_DIM + 7].argmax(1).copy()
                t_env = time.perf_counter()
                if driver:
                    driver.act()
                _, r, te, tr = env.step(act_np)
                env_step_s += time.perf_counter() - t_env
                rew_b[t] = torch.from_numpy(r).to(dev)
                term_b[t] = torch.from_numpy(te.astype(np.float32)).to(dev)
                trunc_b[t] = torch.from_numpy(tr.astype(np.float32)).to(dev)
                done_np = (te | tr).astype(bool)
                if driver:
                    ticks = np.array(env.ticks())
                    env_done = ticks < prev_ticks
                    prev_ticks = ticks
                    won = ((te.astype(bool)) & (r > 0.5)).reshape(env.num_envs, na_env).any(1)
                    driver.on_done(env_done, won)
                trunc_np = tr.astype(bool)
                d = torch.from_numpy(done_np.astype(np.float32)).to(dev)
                done_b[t] = d
                done_prev = d
                if trunc_np.any():
                    t_infer = time.perf_counter()
                    trunc_rows = torch.from_numpy(np.flatnonzero(trunc_np)).to(dev)
                    final_obs = torch.from_numpy(env.final_observations[trunc_np]).to(dev)
                    final_h = h.index_select(0, trunc_rows)
                    _, final_h = net.step(final_obs, final_h)
                    final_priv = torch.from_numpy(env.final_privileged[trunc_np]).to(dev) if dev_priv else None
                    trunc_next_val_b[t, trunc_rows] = net.value(final_h, final_priv).float()
                    rollout_infer_s += time.perf_counter() - t_infer
                for row in np.flatnonzero(done_np):
                    succeeded = bool(te[row] and r[row] > 0.5)
                    ep_hist.append(succeeded)
                    if episode_modes[row] in mode_hist:
                        mode_hist[int(episode_modes[row])].append(succeeded)
            t_infer = time.perf_counter()
            obs = torch.from_numpy(env.observations).to(dev)
            h_last = h * (1.0 - done_prev).unsqueeze(-1)
            _, h_last = net.step(obs, h_last)
            nv = net.value(h_last, torch.from_numpy(env.privileged()).to(dev) if dev_priv else None)
            rollout_infer_s += time.perf_counter() - t_infer
        t_roll = time.time() - t_roll

        # GAE
        adv = torch.zeros(T, NA, device=dev)
        last = torch.zeros(NA, device=dev)
        for t in reversed(range(T)):
            nxt = nv if t == T - 1 else val_b[t + 1]
            nxt = torch.where(trunc_b[t].bool(), trunc_next_val_b[t], nxt)
            nonterm = 1.0 - term_b[t]
            delta = rew_b[t] + gamma * nxt * nonterm - val_b[t]
            last = delta + gamma * lam * (1.0 - done_b[t]) * last
            adv[t] = last
        ret = adv + val_b

        # PPO update over env-subsets (full sequences, GRU re-unrolled from the stored h0)
        t_update = time.perf_counter()
        net.train()
        for g in opt.param_groups:
            g["lr"] = lr0 * max(0.1, 1.0 - steps_done / total)
        pg_on = it >= warm
        bc_coef = max(bc_floor if bc0 > 0 else 0.0, bc0 * max(0.0, 1.0 - it / max(1, bc_iters)))
        stats = np.zeros(4)
        stop_ppo = False
        for ep in range(epochs):
            if stop_ppo:
                break
            perm = torch.randperm(NA, device=dev)
            for mb in perm.chunk(n_mb):
                A = adv[:, mb]
                A = (A - A.mean()) / (A.std() + 1e-8)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    logits, v, _ = net.unroll(obs_b[:, mb], h0[mb], dprev_b[:, mb], priv_b[:, mb] if dev_priv else None,
                                              detach_value=not pg_on)
                    nlp, ent = evaluate_actions(logits, act_b[:, mb])
                    ratio = (nlp - logp_b[:, mb]).exp()
                    pg = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                    vl = 0.5 * (v - ret[:, mb]).pow(2).mean()
                    if pg_on:       # actor learns only after the critic has been warmed up on the frozen BC policy
                        loss = vf_c * vl - ent_c * ent.mean() + pg
                        if bc_coef > 0:
                            loss = loss + bc_coef * bc_loss(logits, teach_b[:, mb])
                        if anchor is not None:      # KL(anchor || current): keeps traffic/landing skills while league play reshapes combat
                            with torch.no_grad():
                                al, _, _ = anchor.unroll(obs_b[:, mb], h0[mb], dprev_b[:, mb], None)
                            ap_, cp_ = padded_logp(al), padded_logp(logits)
                            loss = loss + kl_coef * (ap_.exp() * (ap_ - cp_)).sum(-1).sum(-1).mean()
                    else:           # critic warm-up: value head only, trunk/actor untouched (value reads detached features)
                        loss = vf_c * vl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                stats += np.array([pg.item(), vl.item(), ent.mean().item(), ratio.mean().item()])
                if pg_on and target_kl > 0:
                    approx_kl = ((ratio - 1.0) - torch.log(ratio)).mean().item()
                    if approx_kl > 1.5 * target_kl:      # policy moved far enough this iteration
                        stop_ppo = True
                        break
        stats /= epochs * n_mb
        ppo_update_s = time.perf_counter() - t_update

        steps_done += NA * T
        it += 1
        lg = env.log()
        d_ep, d_ok = lg["episodes"] - last_log["episodes"], lg["successes"] - last_log["successes"]
        last_log = lg
        rate = sum(ep_hist) / len(ep_hist) if ep_hist else 0.0
        takeoff_rate = sum(mode_hist[0]) / len(mode_hist[0]) if mode_hist[0] else 0.0
        landing_rate = sum(mode_hist[1]) / len(mode_hist[1]) if mode_hist[1] else 0.0
        if it % 5 == 0 or it == 1:
            total_iter_s = t_roll + ppo_update_s
            timing = (f"env_step {env_step_s*1000:.0f}ms, rollout_infer {rollout_infer_s*1000:.0f}ms, "
                      f"ppo_update {ppo_update_s*1000:.0f}ms, end2end {(NA*T)/max(total_iter_s,1e-6)/1000:.0f}k SPS")
            gates = f"takeoff {len(mode_hist[0])}/{mode_window} {takeoff_rate:.1%}, landing {len(mode_hist[1])}/{mode_window} {landing_rate:.1%}"
            print(f"it {it:4d} steps {steps_done / 1e6:6.2f}M lvl {level} succ(20it) {rate:5.1%} "
                  f"R/step {rew_b.mean().item():+.4f} ent {stats[2]:.2f} vl {stats[1]:.4f} bc {bc_coef:.2f} "
                  f"{timing}; {gates} [{(time.time() - t_start) / 60:.1f} min]", flush=True)
        if scenario == "traffic":
            gate_ready = (len(mode_hist[0]) >= curriculum_min and len(mode_hist[1]) >= curriculum_min and
                          takeoff_rate >= up_thresh and landing_rate >= up_thresh)
        else:
            gate_ready = len(ep_hist) >= curriculum_min and rate >= up_thresh
        if gate_ready and level < max_level:
            level += 1
            env.set_curriculum(level)
            ep_hist.clear()
            for hist in mode_hist.values():
                hist.clear()
            print(f"  >>> curriculum -> level {level}")
        if driver and it % league_rotate == 0:
            driver.rotate()
        if driver and it % league_every == 0:
            league.add(net, f"it{it}")
        if driver and it % 10 == 0:
            print(f"  league: {len(league)} ckpts ({league.ram_mb():.0f} MB RAM) opp mix current/hist/exploiter = {driver.counts.tolist()}", flush=True)
        if it % 25 == 0:
            torch.save({"model": net.state_dict(), "steps": steps_done, "level": level}, out)

    torch.save({"model": net.state_dict(), "steps": steps_done, "level": level}, out)
    env.close()
    final_rate = sum(ep_hist) / len(ep_hist) if ep_hist else 0.0
    print(f"RESULT mission_rate={final_rate:.4f} level={level} steps={steps_done}", flush=True)
    print("saved", out, f"after {steps_done:,} steps in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

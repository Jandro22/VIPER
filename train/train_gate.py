"""Train a soft policy-level gate over five frozen mission specialists.

The experts retain independent recurrent state. Their action logits are mixed
by the learned gate before the MultiDiscrete policy is sampled.

RETIRED: this is a v1 tool (289 observations, seven action branches). The v1 network and its sampling helpers (ViperNet,
sample_actions, evaluate_actions) were removed when the v2 interface replaced them (commit 845a668), so only --help works
here; check out an earlier commit to run it.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import load_config, device, ROOT
from gpu_env import GpuVecEnv
from plr import PrioritizedLevelReplay
from dr_curriculum import DrCurriculum, add_args as add_dr_args
from telemetry import JsonlLogger, gate_summary, inject_config_defaults
from fresh_eval import FreshEval


class GateNet(nn.Module):
    def __init__(self, hidden=96, experts=5):
        super().__init__()
        self.fc1 = nn.Linear(289, hidden)
        self.gate = nn.Linear(hidden, experts)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs):
        z = F.silu(self.fc1(obs))
        return self.gate(z), self.value(z).squeeze(-1)


RETIRED = ("train_gate.py needs the v1 network (ViperNet), which was removed with the v1 interface in commit 845a668. "
           "Check out an earlier commit to run it.")


def load_expert(path, dev):
    raise SystemExit(RETIRED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--traffic", default=None, help="specialist checkpoint (or specialist_traffic in the --config yaml)")
    ap.add_argument("--bvr", default=None, help="specialist checkpoint (or specialist_bvr in the --config yaml)")
    ap.add_argument("--wvr", default=None, help="specialist checkpoint (or specialist_wvr in the --config yaml)")
    ap.add_argument("--sead", default=None, help="specialist checkpoint (or specialist_sead in the --config yaml)")
    ap.add_argument("--cas", default=None, help="specialist checkpoint (or specialist_cas in the --config yaml)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-plr", action="store_true")
    add_dr_args(ap)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--plr-replay-prob", type=float, default=0.5, help="cap on the share of episodes that replay a stored seed (>= 1 - this are fresh unseen seeds)")
    ap.add_argument("--eval-every", type=int, default=None, help="iterations between fresh-seed greedy evaluations gating the dr_scale curriculum and the best saver (default 30 with a dr curriculum)")
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--eval-steps", type=int, default=1800)
    ap.add_argument("--log-jsonl", default=None, help="append one JSON line per log interval (gate specialist weights / entropy included)")
    inject_config_defaults(ap)
    a = ap.parse_args()
    raise SystemExit(RETIRED)                      # what follows is the v1 trainer as it was, kept for reference
    cfg = load_config(a.config); dev = device()
    for n in ("traffic", "bvr", "wvr", "sead", "cas"):
        if getattr(a, n) is None: setattr(a, n, cfg.get(f"specialist_{n}"))
        if getattr(a, n) is None: ap.error(f"no checkpoint for specialist '{n}': pass --{n} or set specialist_{n} in {a.config}")
    torch.manual_seed(int(cfg.get("seed", 0)) + 991)
    N, T = a.envs, a.horizon
    level = int(cfg.get("curriculum_start", 2)); max_level = int(cfg.get("curriculum_max", 10))
    env = GpuVecEnv(N, cfg.get("scenario", "mixed"), level, seed=int(cfg.get("seed", 0)) + 71)
    drc = DrCurriculum.from_args(a)
    if drc is not None: env.set_dr_scale(drc.scale, reset=True)
    paths = [a.traffic, a.bvr, a.wvr, a.sead, a.cas]
    experts = [load_expert(p, dev) for p in paths]
    hs = [net.initial_state(N, dev) for net in experts]
    gate = GateNet().to(dev)
    opt = torch.optim.Adam(gate.parameters(), lr=a.lr, eps=1e-5, fused=dev.type == "cuda")
    gamma, lam = float(cfg.get("gamma", 0.995)), float(cfg.get("gae_lambda", 0.95))
    clip = float(cfg.get("clip", 0.2)); ent_coef = float(cfg.get("gate_entropy_coef", 0.002))
    vf_coef = float(cfg.get("vf_coef", 0.5)); n_minibatches = max(1, int(a.minibatches))
    use_plr = bool(cfg.get("plr", True)) and not a.no_plr
    plr = PrioritizedLevelReplay(int(cfg.get("plr_capacity", 8192)), max(float(cfg.get("plr_new_fraction", 0.4)), 1.0 - a.plr_replay_prob),
                                 int(cfg.get("seed", 0)) + 93, float(cfg.get("plr_solved_retest", 0.1))) if use_plr else None
    seen_episodes = env.episode_info()[0][:, 0].copy() if plr is not None else None
    out = a.out or os.path.join(ROOT, "train", "checkpoints", "soft_gate.pt")

    obs_b = torch.zeros(T, N, 289, device=dev)
    expert_b = torch.zeros(T, N, 5, 45, device=dev)
    act_b = torch.zeros(T, N, 7, dtype=torch.long, device=dev)
    logp_b = torch.zeros(T, N, device=dev); rew_b = torch.zeros(T, N, device=dev)
    val_b = torch.zeros(T, N, device=dev); term_b = torch.zeros(T, N, device=dev)
    done_b = torch.zeros(T, N, device=dev); trunc_b = torch.zeros(T, N, device=dev)
    fobs_b = torch.zeros(T, N, 289, device=dev)
    tel = JsonlLogger(a.log_jsonl, meta={"tool": "train_gate", "config": a.config, "args": vars(a)}); tel_prev = (0, 0)
    best_key, best_saved = (-1.0, -1.0), False
    eval_every = a.eval_every if a.eval_every is not None else (30 if drc is not None else 0)
    fe = FreshEval(cfg.get("scenario", "mixed"), a.eval_episodes, seed=int(cfg.get("seed", 0)) + 424242) if eval_every > 0 else None
    ev_rate = None

    def save_gate(path, extra):
        torch.save({"model": gate.state_dict(), "steps": steps, "level": level, "specialists": paths,
                    "plr": plr.state_dict() if plr is not None else None, **extra}, path)
    start = time.time(); steps = 0; it = 0; tm = {'rollout': 0.0, 'plr': 0.0, 'update': 0.0}
    while (time.time() - start) / 60 < a.minutes:
        if plr is not None:
            seeds, levels = plr.sample(N, level, max_level); env.set_episode_samples(seeds, levels)
        gate.eval(); torch.cuda.synchronize(); _t0 = time.time()
        for t in range(T):
            obs = env.obs
            obs_b[t].copy_(obs)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = []
                for k, net in enumerate(experts):
                    lg, hs[k] = net.step(obs, hs[k]); logits.append(lg.float())
                el = torch.stack(logits, dim=1); expert_b[t].copy_(el)
                gl, val = gate(obs)
                weights = torch.softmax(gl.float(), dim=-1)
                mixed = (el * weights.unsqueeze(-1)).sum(1)
                actions, logp, _ = sample_actions(mixed)
                val_b[t].copy_(val.float()); act_b[t].copy_(actions)
                logp_b[t].copy_(logp); env.act.copy_(actions.int())
            env.step()
            rew_b[t].copy_(env.rew); term_b[t].copy_(env.term.float()); trunc_b[t].copy_(env.trunc.float())
            done = (env.term | env.trunc).bool()
            done_b[t].copy_(done.float()); fobs_b[t].copy_(env.fobs)
            keep = (1.0 - done.float()).unsqueeze(-1)
            for k in range(len(hs)): hs[k].mul_(keep)
        torch.cuda.synchronize(); tm['rollout'] += time.time() - _t0; _t0 = time.time()
        with torch.no_grad():
            _, nv = gate(env.obs)
            fv = gate(fobs_b.reshape(-1, 289))[1].reshape(T, N)
            next_v = torch.cat([val_b[1:], nv.float().unsqueeze(0)], dim=0)
            next_v = torch.where(trunc_b > 0, fv.float(), next_v)
            adv = torch.zeros_like(rew_b); last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                delta = rew_b[t] + gamma * next_v[t] * (1.0 - term_b[t]) - val_b[t]
                last = delta + gamma * lam * (1.0 - done_b[t]) * last
                adv[t] = last
            ret = adv + val_b
        if plr is not None:
            epi, _ = env.episode_info(); finished = epi[:, 0] != seen_episodes
            for ei in np.nonzero(finished)[0]:
                plr.observe(int(epi[ei, 1]) & 0xFFFFFFFF, int(epi[ei, 2]), bool(epi[ei, 3]))
            seen_episodes = epi[:, 0].copy()

        torch.cuda.synchronize(); tm['plr'] += time.time() - _t0; _t0 = time.time()
        gate.train(); flat_obs = obs_b.reshape(T * N, 289); flat_exp = expert_b.reshape(T * N, 5, 45)
        flat_act = act_b.reshape(T * N, 7); flat_lp = logp_b.reshape(-1)
        flat_adv = adv.reshape(-1); flat_ret = ret.reshape(-1)
        ent_last = torch.zeros((), device=dev); w_last = None
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=dev)
            for mb in perm.chunk(n_minibatches):                       # (was chunk(ceil(T*N/n)) = thousands of 4-sample minibatches)
                gl, v = gate(flat_obs[mb]); w = torch.softmax(gl.float(), -1)
                mix = (flat_exp[mb] * w.unsqueeze(-1)).sum(1)
                lp, ent = evaluate_actions(mix, flat_act[mb])
                ratio = (lp - flat_lp[mb]).exp()
                A = flat_adv[mb]; A = (A - A.mean()) / (A.std() + 1e-8)
                pg = -torch.minimum(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vl = 0.5 * (v.float() - flat_ret[mb]).square().mean()
                gate_ent = -(w * w.clamp_min(1e-8).log()).sum(-1).mean()
                loss = pg + vf_coef * vl - ent_coef * ent.mean() - 0.001 * gate_ent
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 0.5); opt.step()
                ent_last = gate_ent.detach(); w_last = w.detach(); kl_last = ((ratio - 1) - torch.log(ratio)).mean().detach(); ent_pol = ent.mean().detach()
        torch.cuda.synchronize(); tm['update'] += time.time() - _t0
        steps += N * T; it += 1
        if fe is not None and it % eval_every == 0:
            _t = time.time()
            def _ev_act(obs, hs_):
                lg_ = []
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    for k_, net_ in enumerate(experts):
                        l_, hs_[k_] = net_.step(obs, hs_[k_]); lg_.append(l_.float())
                    gl_, _ = gate(obs)
                    mixed_ = (torch.stack(lg_, 1) * torch.softmax(gl_.float(), -1).unsqueeze(-1)).sum(1)
                return sample_actions(mixed_, True)[0].int(), hs_
            def _ev_reset(hs_, dn):
                return [h_ * (1 - dn) for h_ in hs_]
            gate.eval()
            w_, d_, n_ = fe.run(lambda n: [e_.initial_state(n, dev) for e_ in experts], _ev_act, _ev_reset, level, drc.scale if drc is not None else 1.0, a.eval_steps)
            ev_rate = w_ / n_
            if drc is not None:
                drc.observe(n_, w_)
                if drc.episodes >= 500 and (drc.scale, drc.rate) > best_key:
                    best_key = (drc.scale, drc.rate); save_gate(out, {"best": {"dr_scale": drc.scale, "rate": drc.rate, "it": it, "gate": "fresh-seed eval"}}); best_saved = True
            print(f"  [fresh-seed eval] {w_}/{n_} wins ({ev_rate:.1%}, {d_} finished, lvl {level}) {time.time() - _t:.1f}s", flush=True)
        if it % a.log_every == 0 or it == 1:
            wins = env.log(); plr_txt = f" PLR {plr.size}/{plr.capacity}" if plr is not None else ""
            print(f"gate it {it:4d} steps {steps/1e6:.2f}M level {level} successes {wins[1]}{plr_txt} "
                  f"gate_entropy {ent_last.item():.3f} elapsed {(time.time()-start)/60:.1f} min | per-iter ms: rollout {tm['rollout']/it*1000:.0f} plr/gae {tm['plr']/it*1000:.0f} update {tm['update']/it*1000:.0f} | {steps/(time.time()-start)/1000:.0f}k steps/s", flush=True)
            if tel.f is not None:
                pe, ps = wins[0] - tel_prev[0], wins[1] - tel_prev[1]; tel_prev = (wins[0], wins[1])
                tel.log(it=it, steps=steps, elapsed_s=time.time() - start, sps=steps / max(time.time() - start, 1e-9), level=level,
                        dr_scale=drc.scale if drc is not None else None, succ_rate=ps / pe if pe > 0 else None, ent=ent_pol.item(), kl=kl_last.item(),
                        aux_loss=None, moe_bal_loss=None, lr=opt.param_groups[0]["lr"], plr_size=plr.size if plr is not None else None,
                        gate_entropy=ent_last.item(), route_gate=gate_summary(w_last))
            if drc is not None:
                if fe is None: drc.observe_cumulative(wins[0], wins[1])
                pre_rate = drc.rate; nd = drc.maybe_advance(it)
                if nd is not None:
                    env.set_dr_scale(nd)
                    if plr is not None: plr.decay_for_new_dr()
                    print(f"  >>> dr_scale -> {nd:.2f} (rolling success {pre_rate:.1%})", flush=True)
            total = max(1, wins[0]); rate = wins[1] / total
            if drc is not None and fe is None and drc.episodes >= 500 and (drc.scale, drc.rate) > best_key:
                best_key = (drc.scale, drc.rate); save_gate(out, {"best": {"dr_scale": drc.scale, "rate": drc.rate, "it": it, "gate": "training rollouts"}}); best_saved = True
            if total >= int(cfg.get("curriculum_min_episodes", 400)) and rate >= float(cfg.get("advance_success", 0.7)) and level < max_level:
                level += 1; env.set_curriculum(level)
    final_path = os.path.splitext(out)[0] + "_final.pt"
    save_gate(final_path, {"final": True})
    if not best_saved: save_gate(out, {"final": True})
    tel.close()
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()

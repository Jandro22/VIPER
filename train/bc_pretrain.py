"""bc_pretrain.py - Phase 1: behavioural-cloning warm start from the scripted C autopilot (viper_autopilot.c).

The autopilot labels every state; the behaviour policy may execute perturbed or student actions so the dataset
covers recovery states. BC uses contiguous recurrent windows with a no-gradient history burn-in and teacher labels.
usage: python train/bc_pretrain.py [--transitions 2000000] [--updates 4000] [--scenario traffic] [--level 2]
"""
import argparse
import os
import time

import numpy as np
import torch

from common import ViperVecEnv, ACT_BINS, ViperNet, device, evaluate, print_eval, ROOT
from models.entity_attention import bc_loss, split_logits, sample_actions, OWN_DIM


def collect(env, steps, rng, p_shift=0.25, p_random=0.02, student=None, student_prob=0.0, dev=None, levels=None):
    N = env.total_agents
    amp_enabled = dev is not None and dev.type == "cuda" and torch.cuda.is_bf16_supported()
    obs = np.empty((steps, N, env.observations.shape[1]), dtype=np.float16)
    lab = np.empty((steps, N, len(ACT_BINS)), dtype=np.uint8)
    don = np.zeros((steps, N), dtype=np.uint8)
    bins = np.array(ACT_BINS)
    env.reset()
    h = student.initial_state(N, dev) if student is not None and student_prob > 0.0 else None
    use_student = rng.random(N) < student_prob if h is not None else None
    for t in range(steps):
        if levels and t % 100 == 0:                  # mix curriculum levels (final length / traffic) across the dataset
            env.set_curriculum(int(rng.choice(levels)))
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
        if h is not None:
            with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                logits, h = student.step(torch.from_numpy(env.observations).to(dev), h)
                learner, _, _ = sample_actions(logits, deterministic=True)
            learner = learner.cpu().numpy().astype(np.int32)
            ex[use_student] = learner[use_student]
        _, _, te, tr = env.step(ex)
        don[t] = (te | tr)
        if h is not None and don[t].any():
            done_mask = torch.from_numpy(don[t].astype(bool)).to(dev)
            with torch.inference_mode():
                h[done_mask] = 0.0
            use_student[don[t].astype(bool)] = rng.random(int(don[t].sum())) < student_prob
    return obs, lab, don


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--burnin", type=int, default=16,
                    help="replay this many preceding steps to initialize each recurrent BC window")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scenario", default="traffic")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--init", default=None, help="initialize from a previous BC policy for DAgger collection")
    ap.add_argument("--student-prob", type=float, default=0.0, help="fraction of collector actions sampled from --init policy")
    ap.add_argument("--p-shift", type=float, default=0.25)
    ap.add_argument("--p-random", type=float, default=0.02)
    ap.add_argument("--low-alt-weight", type=float, default=4.0,
                    help="BC loss multiplier for landing states below 150 m AGL")
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "checkpoints", "bc.pt"))
    ap.add_argument("--levels", default="", help="comma list of curriculum levels to mix during collection, e.g. 0,1,2,3")
    ap.add_argument("--trigger-weight", type=float, default=2.0, help="extra CE weight on non-zero weapon/CM labels")
    ap.add_argument("--fast-net", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    dev = device()
    amp_enabled = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    env = ViperVecEnv(a.envs, 1, a.scenario, a.level, seed=a.seed + 1)
    steps = a.transitions // a.envs
    t0 = time.time()
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        net = ViperNet.from_state_dict(sd).to(dev)
        net.load_state_dict(sd)
    else:
        net = (ViperNet.fast() if a.fast_net else ViperNet()).to(dev)
        print("initialized from", a.init)
    net.eval()
    obs, lab, don = collect(env, steps, rng, p_shift=a.p_shift, p_random=a.p_random,
                            student=net if a.student_prob > 0.0 else None, student_prob=a.student_prob, dev=dev,
                            levels=[int(x) for x in a.levels.split(',') if x])
    env.close()
    print(f"collected {steps * a.envs:,} transitions in {time.time() - t0:.0f}s "
          f"({don.sum()} episode ends); obs {obs.nbytes / 1e9:.2f} GB")

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.updates, pct_start=0.1)
    S, N, T = steps, a.envs, a.seq
    if S <= T + a.burnin:
        raise ValueError("transitions/envs must leave room for both BC sequence and burn-in")
    t0 = time.time()
    net.train()
    for u in range(a.updates):
        ei = rng.integers(0, N, a.batch)
        si = rng.integers(a.burnin, S - T, a.batch)
        idx_pre = si[None, :] - a.burnin + np.arange(a.burnin)[:, None]
        idx_pre_env = np.broadcast_to(ei[None, :], idx_pre.shape)
        pre_o = torch.from_numpy(obs[idx_pre, idx_pre_env].astype(np.float32)).to(dev)
        pre_done = np.zeros((a.burnin, a.batch), dtype=np.float32)
        prior = idx_pre[0] - 1
        valid_prior = prior >= 0
        pre_done[0, valid_prior] = don[prior[valid_prior], ei[valid_prior]]
        if a.burnin > 1:
            pre_done[1:] = don[idx_pre[:-1], idx_pre_env[:-1]]
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _, _, h0 = net.unroll(pre_o, net.initial_state(a.batch, dev), torch.from_numpy(pre_done).to(dev))
        idx_t = si[None, :] + np.arange(T)[:, None]            # [T,B]
        idx_e = np.broadcast_to(ei[None, :], idx_t.shape)
        o = torch.from_numpy(obs[idx_t, idx_e].astype(np.float32)).to(dev)       # [T,B,289]
        y = torch.from_numpy(lab[idx_t, idx_e].astype(np.int64)).to(dev)
        dprev = np.zeros((T, a.batch), dtype=np.float32)
        dprev[0] = don[si - 1, ei]
        if T > 1:
            dprev[1:] = don[idx_t[:-1], idx_e[:-1]]
        dprev = torch.from_numpy(dprev).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits, _, _ = net.unroll(o, h0, dprev)
        # Final-approach control errors are rare in uniform timestep sampling but have
        # outsized consequences. Keep the same action labels while emphasizing these states.
        critical_land = (o[..., OWN_DIM + 1] > 0.5) & (o[..., 1] < 0.03)
        weights = torch.where(critical_land, a.low_alt_weight, 1.0)
        loss = bc_loss(logits, y, weights)
        # rare discrete triggers (weapon release, chaff/radar/cycle) are drowned out by unweighted CE: add focused terms
        for br in (5, 6):
            mk = y[..., br] != 0
            if mk.any():
                lg_b = split_logits(logits)[br][mk]
                loss = loss + a.trigger_weight * torch.nn.functional.cross_entropy(lg_b.float(), y[..., br][mk])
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

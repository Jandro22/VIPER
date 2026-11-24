"""distill_gpu.py - GPU-resident on-policy multi-task distillation into one unified --fast-net student.

Each specialist runs in its own scenario on the GPU env (viper_cuda_env.dll); the student runs alongside and its action
is executed with prob beta (0 for the first half of the budget, then ramped to 0.4: DAgger polish). Loss = KL(teacher ||
student) over the 7 action branches, several epochs of minibatches per rollout, cosine LR decay (3e-4 -> 3e-5).
usage: python train/distill_gpu.py --teachers stage1_gpu.pt:traffic:2,3,4,5 stage2_a2a_gpu.pt:a2a:1,2,3 ... --minutes 3
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from common import ViperNet, device, ROOT
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions, padded_logp


def load(path, dev):
    p = path if os.path.exists(path) else os.path.join(ROOT, "train", "checkpoints", path)
    ck = torch.load(p, map_location=dev, weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    net = ViperNet.from_state_dict(sd).to(dev)
    net.load_state_dict(sd)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "checkpoints", "unified_gpu.pt"))
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--envs", type=int, default=1024, help="envs per teacher")
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--levels", default="1,2,3")
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--crit-weight", type=float, default=8.0)
    ap.add_argument("--med-net", action="store_true", help="unified student ~165k params (trunk 192, gru 96)")
    ap.add_argument("--minibatches", type=int, default=2)
    ap.add_argument("--init", default=None, help="warm-start the student from this checkpoint")
    ap.add_argument("--lr-hi", type=float, default=3e-4)
    ap.add_argument("--lr-lo", type=float, default=3e-5)
    a = ap.parse_args()
    dev = device()
    rng = np.random.default_rng(0)
    T_ = []
    for k, spec in enumerate(a.teachers):
        parts = spec.split(":")
        lv = [int(x) for x in parts[2].split(",")] if len(parts) > 2 else [int(x) for x in a.levels.split(",")]
        net = load(parts[0], dev)
        env = GpuVecEnv(a.envs, parts[1], lv[0], seed=100 + k)
        T_.append(dict(name=spec, net=net, env=env, levels=lv, ht=net.initial_state(a.envs, dev), dp=torch.zeros(a.envs, device=dev)))
    if a.init:
        student = load(a.init, dev)
    elif a.med_net:
        student = ViperNet(hidden=96, d=32, ctx=64, trunk=192, priv=64).to(dev).eval()
    else:
        student = load(a.teachers[0].split(":")[0], dev)           # init from the first teacher (same preset)
    for t in T_:
        t["hs"] = student.initial_state(a.envs, dev)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr_hi, fused=True)
    H = a.horizon
    t0 = time.time(); it = 0; kl_run = 0.0
    while True:
        el = (time.time() - t0) / 60.0
        if el >= a.minutes: break
        frac = el / a.minutes
        for g in opt.param_groups: g["lr"] = (a.lr_lo + 0.5 * (a.lr_hi - a.lr_lo) * (1 + math.cos(math.pi * frac))) * min(1.0, (it + 1) / 20.0)   # 20-iter warmup (cold Adam)
        beta = 0.0 if frac < 0.5 else a.beta * min(1.0, (frac - 0.5) / 0.25)
        if it % 15 == 0:
            for t in T_: t["env"].set_curriculum(int(rng.choice(t["levels"])))
        batches = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t in T_:
                env, net = t["env"], t["net"]
                obs_b = torch.zeros(H, a.envs, 289, device=dev); dp_b = torch.zeros(H, a.envs, device=dev)
                tl_b = torch.zeros(H, a.envs, 45, device=dev); h0s = t["hs"].clone()
                use_s = (torch.rand(a.envs, device=dev) < (0.0 if env.scenario_name == "traffic" else beta)).unsqueeze(-1)   # traffic never rolls out the student
                for k in range(H):
                    obs_b[k] = env.obs; dp_b[k] = t["dp"]
                    t["ht"] = t["ht"] * (1 - t["dp"]).unsqueeze(-1); t["hs"] = t["hs"] * (1 - t["dp"]).unsqueeze(-1)
                    tl, t["ht"] = net.step(env.obs, t["ht"])
                    sl, t["hs"] = student.step(env.obs, t["hs"])
                    tl_b[k] = tl.float()
                    ta, _, _ = sample_actions(tl); sa, _, _ = sample_actions(sl)
                    env.act.copy_(torch.where(use_s, sa, ta).int())
                    env.step()
                    t["dp"] = ((env.term | env.trunc) > 0).float()
                batches.append((obs_b, tl_b, dp_b, h0s))
        student.train(); tot = 0.0; n_up = 0
        for ep in range(a.epochs):
            for obs_b, tl_b, dp_b, h0s in batches:
                for mb in torch.randperm(a.envs, device=dev).chunk(a.minibatches):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        sl, _, _ = student.unroll(obs_b[:, mb], h0s[mb], dp_b[:, mb], None, detach_value=True)
                        tp, sp = padded_logp(tl_b[:, mb]), padded_logp(sl.float())
                        kl = (tp.exp() * (tp - sp)).sum(-1).sum(-1)                  # [T,B]
                        crit = (tp[..., 5, :].argmax(-1) != 0) | (tp[..., 6, :].argmax(-1) != 0) | (tp[..., 0, :].argmax(-1) >= 7)
                        crit = crit | ((obs_b[:, mb, 17] > 0.0) & (obs_b[:, mb, 1] < 0.024))   # gear-down, <120 m AGL: approach/flare/touchdown
                        w = 1.0 + (a.crit_weight - 1.0) * crit.float()               # rare critical frames (weapon / CM / high-G break)
                        loss = (kl * w).sum() / w.sum()
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
                    tot += loss.item(); n_up += 1
        student.eval(); kl_run = tot / max(1, n_up); it += 1
        if it % 10 == 0:
            print(f"it {it:4d} KL {kl_run:.4f} beta {beta:.2f} [{(time.time()-t0)/60:.1f} min]", flush=True)
    torch.save({"model": student.state_dict(), "teachers": a.teachers, "iters": it, "kl": kl_run}, a.out)
    print("saved", a.out, f"({it} iterations, final KL {kl_run:.4f})", flush=True)


if __name__ == "__main__":
    main()

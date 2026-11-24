"""distill.py - on-policy multi-task distillation of specialists into ONE unified DeepSets+GRU student.

Each specialist (Stage-1 traffic, Stage-2A air-to-air, Stage-2B SEAD/CAS) is run in its own scenarios while the student
runs along in parallel (its action is executed with probability beta, the teacher's otherwise - DAgger-style mixing, so the
student is trained on the states it will actually visit). The loss is KL(teacher || student) on the 7 factorised
action-branch distributions, computed over contiguous recurrent sequences with the fused cuDNN GRU.

usage: python train/distill.py --teachers stage1_final.pt:traffic stage2_a2a.pt:a2a stage2_sead_cas.pt:sead_cas
                               --minutes 7 --out train/checkpoints/unified_distill.pt
"""
import argparse
import os
import time

import numpy as np
import torch

from common import ViperVecEnv, ViperNet, device, load_net, evaluate, print_eval, ROOT
from models.entity_attention import sample_actions, padded_logp


def kl_branches(t_logits, s_logits):
    """KL(teacher||student), summed over the 7 branches, mean over batch."""
    tp = padded_logp(t_logits)
    sp = padded_logp(s_logits)
    return (tp.exp() * (tp - sp)).sum(-1).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True, help="ckpt:scenario[:levels] e.g. stage1_final.pt:traffic:2,3,4,5")
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "checkpoints", "unified_distill.pt"))
    ap.add_argument("--init", default=None, help="optional student init (defaults to the first teacher's weights)")
    ap.add_argument("--minutes", type=float, default=7.0)
    ap.add_argument("--envs", type=int, default=192, help="envs per teacher")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--levels", default="1,2,3,4")
    ap.add_argument("--beta", type=float, default=0.4, help="(2nd half of the budget) prob. the student's own action is executed")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--eval-episodes", type=int, default=200)
    a = ap.parse_args()
    dev = device()
    amp = dev.type == "cuda"
    levels = [int(x) for x in a.levels.split(",")]
    rng = np.random.default_rng(0)

    T_ = []
    for spec in a.teachers:
        parts = spec.split(":")
        ck, sc = parts[0], parts[1]
        t_levels = [int(x) for x in parts[2].split(",")] if len(parts) > 2 else levels   # levels this specialist actually masters
        ck = ck if os.path.isabs(ck) or os.path.exists(ck) else os.path.join(ROOT, "train", "checkpoints", ck)
        net = load_net(ck, dev); net.eval()
        env = ViperVecEnv(a.envs, 1, sc, t_levels[0], seed=len(T_) + 31)
        env.reset()
        T_.append(dict(name=f"{os.path.basename(ck)}:{sc}", net=net, env=env, sc=sc, levels=t_levels,
                       ht=net.initial_state(a.envs, dev), hs=None, done_prev=torch.zeros(a.envs, device=dev)))
    student = ViperNet().to(dev)
    init = a.init or a.teachers[0].split(":")[0]
    ck = torch.load(init if os.path.exists(init) else os.path.join(ROOT, "train", "checkpoints", init), map_location=dev)
    student.load_state_dict(ck["model"] if "model" in ck else ck)
    for t in T_:
        t["hs"] = student.initial_state(a.envs, dev)
    student.eval()
    opt = torch.optim.Adam(student.parameters(), lr=a.lr, fused=(dev.type == "cuda"))
    H = a.horizon
    t0 = time.time(); it = 0
    while (time.time() - t0) / 60.0 < a.minutes:
        if it % 20 == 0:
            for t in T_:
                t["env"].set_curriculum(int(rng.choice(t["levels"])))
        elapsed = (time.time() - t0) / 60.0
        beta_now = 0.0 if elapsed < 0.5 * a.minutes else a.beta     # pure teacher rollouts first, DAgger mixing in the second half
        loss_acc = 0.0
        batches = []
        with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            for t in T_:
                env, net = t["env"], t["net"]
                obs_b = torch.zeros(H, a.envs, env.observations.shape[1], device=dev)
                tl_b = torch.zeros(H, a.envs, 45, device=dev)
                dp_b = torch.zeros(H, a.envs, device=dev)
                h0s = t["hs"].clone()
                use_student = torch.from_numpy(rng.random(a.envs) < beta_now).to(dev)
                for k in range(H):
                    obs = torch.from_numpy(env.observations).to(dev)
                    obs_b[k] = obs; dp_b[k] = t["done_prev"]
                    t["ht"] = t["ht"] * (1 - t["done_prev"]).unsqueeze(-1)
                    t["hs"] = t["hs"] * (1 - t["done_prev"]).unsqueeze(-1)
                    tl, t["ht"] = net.step(obs, t["ht"])
                    sl, t["hs"] = student.step(obs, t["hs"])
                    tl_b[k] = tl.float()
                    ta, _, _ = sample_actions(tl)
                    sa, _, _ = sample_actions(sl)
                    act = torch.where(use_student.unsqueeze(-1), sa, ta)
                    _, r, te, tr = env.step(act.cpu().numpy().astype(np.int32))
                    d = torch.from_numpy((te | tr).astype(np.float32)).to(dev)
                    t["done_prev"] = d
                batches.append((obs_b, tl_b, dp_b, h0s))
        student.train()
        loss_tot = 0.0
        n_up = 0
        for ep in range(a.epochs):                          # several optimizer steps per collected rollout
            for obs_b, tl_b, dp_b, h0s in batches:
                perm = torch.randperm(a.envs, device=dev)
                for mb in perm.chunk(a.minibatches):
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        sl, _, _ = student.unroll(obs_b[:, mb], h0s[mb], dp_b[:, mb], None, detach_value=True)
                        loss = kl_branches(tl_b[:, mb], sl.float())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()
                    loss_tot += loss.item(); n_up += 1
        loss_tot /= max(1, n_up)
        student.eval()
        it += 1
        if it % 20 == 0:
            print(f"it {it:4d} KL {loss_tot:.4f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    torch.save({"model": student.state_dict(), "teachers": a.teachers, "iters": it}, a.out)
    print("saved", a.out, f"({it} iterations)")
    for t in T_:
        t["env"].close()
    student.eval()
    for t in T_:
        res = evaluate(student, dev, t["sc"], 3, n_envs=96, episodes=a.eval_episodes)
        print(f"student on {t['sc']} (level 3):")
        print_eval(res)


if __name__ == "__main__":
    main()

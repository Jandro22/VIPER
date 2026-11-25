"""bc_gpu.py - fast GPU behaviour-cloning + DAgger warm-start trainer (30-60 s from scratch to a usable policy).

The GPU env's built-in autopilot teacher kernel (`GpuVecEnv.teacher_actions()`) labels every visited state; the student is trained with
cross-entropy over the 7 action branches. DAgger: the student's own action is executed with probability beta (ramped linearly
--beta-start -> --beta-end over the run, drawn per env per rollout) so the dataset covers the student's state distribution, while
the label always comes from the teacher. Critical frames (weapon / countermeasure release, high-G pitch break, gear-down at low AGL)
are up-weighted by --crit-weight (same rule as distill_gpu.py). Token-MoE students also get the auxiliary belief-head regression
(env.auxiliary() targets) and a small MoE balance loss. Cosine LR --lr-hi -> --lr-lo with a 10-iteration warm-up (the clock starts after the first iteration, so CUDA start-up is not billed).
usage: python train/bc_gpu.py --scenario traffic --level 2 --fast-net --minutes 0.5 --out train/checkpoints/bc_fast.pt
       python train/bc_gpu.py --scenario sead --dr-scale 0 1 --moe --fast-net --init prev.pt --log-jsonl runs/bc.jsonl
The output checkpoint is {"model": state_dict, "steps", "args", ...}: accepted by train_gpu_ppo.py --init, export_c99.py, merge_weights.py."""
import argparse
import math
import os
import time

import numpy as np
import torch

from common import ViperNet, device, ROOT
from models.entity_attention import padded_logp
from telemetry import JsonlLogger, probe_routing

BRANCH_NAMES = ("pitch", "roll", "thr", "?", "gear", "wpn", "cm")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="traffic", choices=["traffic", "bvr", "wvr", "sead", "cas", "mixed", "a2a", "sead_cas"])
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--dr-scale", type=float, nargs="+", default=[0.0], metavar="X",
                    help="domain-randomisation scale: one value (fixed) or two (LO HI: uniform per rollout)")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatches", type=int, default=2)
    ap.add_argument("--crit-weight", type=float, default=8.0)
    ap.add_argument("--beta-start", type=float, default=0.0, help="DAgger: probability the student's action is executed (start)")
    ap.add_argument("--beta-end", type=float, default=0.35)
    ap.add_argument("--lr-hi", type=float, default=5e-4)
    ap.add_argument("--lr-lo", type=float, default=5e-5)
    ap.add_argument("--aux-coef", type=float, default=0.05, help="belief-head MSE weight (token-MoE students)")
    ap.add_argument("--moe-balance-coef", type=float, default=0.01)
    ap.add_argument("--init", default=None, help="warm-start from this checkpoint (architecture is rebuilt from it)")
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "checkpoints", "bc_gpu.pt"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast-net", action="store_true", help="~100k-param preset (entity 32, trunk 128, GRU 64)")
    g.add_argument("--mlp-net", action="store_true", help="reactive fast preset without the GRU")
    ap.add_argument("--moe", action="store_true", help="token-MoE + Soft-MoE student (the default architecture; flag kept for explicitness)")
    ap.add_argument("--legacy-net", action="store_true", help="legacy DeepSets encoder (no MoE); with --init keeps a legacy checkpoint legacy")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--desync-steps", type=int, default=1200, help="teacher pre-roll with staggered resets before training, so the batch holds every mission phase at once "
                    "(all envs otherwise start together and a 90 s run sees ingress first, egress later, with the LR decaying) (0 = off)")
    ap.add_argument("--log-jsonl", default=None, help="append one JSON line per log interval (see train/telemetry.py)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if len(a.dr_scale) > 2: ap.error("--dr-scale takes one value or a LO HI range")
    if any(not 0.0 <= v <= 1.0 for v in a.dr_scale): ap.error("--dr-scale must be in [0, 1]")
    if len(a.dr_scale) == 2 and a.dr_scale[0] > a.dr_scale[1]: ap.error("--dr-scale LO must be <= HI")
    if a.moe and a.legacy_net: ap.error("--moe and --legacy-net are mutually exclusive")
    return a


def build_student(a, dev):
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        if a.legacy_net or "enc.token_embed.weight" not in sd:
            net = ViperNet.from_state_dict(sd).to(dev); net.load_state_dict(sd); return net
        return ViperNet.upgrade_from_state_dict(sd).to(dev)
    arch = "legacy" if a.legacy_net else "token_moe"
    if a.mlp_net: return ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64, use_gru=False, architecture=arch).to(dev)
    if a.fast_net: return ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64, architecture=arch).to(dev)
    return ViperNet(architecture=arch).to(dev)


def critical_mask(teach, obs):
    """frames where a wrong action is expensive: weapon / CM release, high-G pitch break, gear-down below ~120 m AGL"""
    crit = (teach[..., 5] != 0) | (teach[..., 6] != 0) | (teach[..., 0] >= 7)
    return crit | ((obs[..., 17] > 0.0) & (obs[..., 1] < 0.024))


def main(argv=None):
    a = parse_args(argv)
    from gpu_env import GpuVecEnv
    dev = device()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    N, H = a.envs, a.horizon
    env = GpuVecEnv(N, a.scenario, a.level, seed=a.seed + 11)
    lo, hi = a.dr_scale[0], a.dr_scale[-1]
    env.set_dr_scale(float(lo), reset=True)
    net = build_student(a, dev)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr_hi, eps=1e-5, fused=True)
    logger = JsonlLogger(a.log_jsonl, meta={"tool": "bc_gpu", "args": vars(a)})
    print(f"BC/DAgger: {N} envs x {H} = {N * H:,} frames/iter, student {n_params / 1e3:.0f}k params ({net.architecture}, gru={net.use_gru}), "
          f"scenario={a.scenario} level={a.level} dr_scale={lo if lo == hi else (lo, hi)} beta {a.beta_start}->{a.beta_end}", flush=True)

    f32 = dict(device=dev, dtype=torch.float32)
    obs_b = torch.zeros(H, N, 289, **f32); dp_b = torch.zeros(H, N, **f32); aux_b = torch.zeros(H, N, 6, **f32)
    teach_b = torch.zeros(H, N, 7, dtype=torch.long, device=dev)
    hs = net.initial_state(N, dev); dp = torch.zeros(N, **f32)
    has_aux = net.aux_head is not None
    if a.desync_steps > 0:
        slices = 32; width = N // slices; every = max(1, a.desync_steps // slices); net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(a.desync_steps):
                if k % every == 0 and k // every < slices:
                    env.set_dr_scale_slice((k // every) * width, width, float(rng.uniform(lo, hi)) if hi > lo else lo, reset=True)
                    hs[(k // every) * width:(k // every + 1) * width] = 0.0; dp[(k // every) * width:(k // every + 1) * width] = 0.0
                teach = env.teacher_actions()
                hs = hs * (1 - dp).unsqueeze(-1)
                _, hs = net.step(env.obs, hs)
                env.act.copy_(teach); env.step()
                dp = ((env.term | env.trunc) > 0).float()
        print(f"  pre-rolled {a.desync_steps} teacher steps with staggered resets (episode phases desynchronised)", flush=True)
    t0 = time.time(); it = 0; frames = 0
    last_log = env.log(); acc_run = ex_run = loss_run = None; hist = []
    while True:
        frac = (time.time() - t0) / (60.0 * a.minutes)
        if frac >= 1.0: break
        lr = (a.lr_lo + 0.5 * (a.lr_hi - a.lr_lo) * (1 + math.cos(math.pi * frac))) * min(1.0, (it + 1) / 10.0)
        for g in opt.param_groups: g["lr"] = lr
        beta = a.beta_start + (a.beta_end - a.beta_start) * frac
        dr = float(rng.uniform(lo, hi)) if hi > lo else lo
        if hi > lo or it == 0: env.set_dr_scale(dr)
        use_s = (torch.rand(N, device=dev) < beta).unsqueeze(-1)
        h0 = hs.clone()
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(H):
                obs_b[k] = env.obs; dp_b[k] = dp
                teach = env.teacher_actions().long(); teach_b[k] = teach
                if has_aux: aux_b[k] = env.auxiliary()
                hs = hs * (1 - dp).unsqueeze(-1)
                logits, hs = net.step(env.obs, hs)
                sa = padded_logp(logits.float()).argmax(-1)                  # greedy student action (DAgger executes it, labels stay the teacher's)
                env.act.copy_(torch.where(use_s, sa, teach).int())
                env.step()
                dp = ((env.term | env.trunc) > 0).float()
        frames += N * H
        net.train(); tot, n_up, acc, ex, accb = 0.0, 0, 0.0, 0.0, torch.zeros(7, device=dev)
        aux_l = bal_l = 0.0
        for ep in range(a.epochs):
            for mb in torch.randperm(N, device=dev).chunk(a.minibatches):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, _ = net.unroll(obs_b[:, mb], h0[mb], dp_b[:, mb], None, detach_value=True)
                    lp = padded_logp(logits.float())                                     # [T,B,7,11]
                    tgt = teach_b[:, mb]
                    nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(-1)       # [T,B]
                    w = 1.0 + (a.crit_weight - 1.0) * critical_mask(tgt, obs_b[:, mb]).float()
                    loss = (nll * w).sum() / w.sum()
                    if has_aux and net.last_aux_prediction is not None and a.aux_coef > 0:
                        al = (net.last_aux_prediction.float() - aux_b[:, mb]).square().mean(); loss = loss + a.aux_coef * al; aux_l += float(al.detach())
                    if net.last_balance_loss is not None and a.moe_balance_coef > 0:
                        loss = loss + a.moe_balance_coef * net.last_balance_loss; bal_l += float(net.last_balance_loss.detach())
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                with torch.no_grad():
                    hit = (lp.argmax(-1) == tgt)
                    accb += hit.float().mean((0, 1)); ex += float(hit.all(-1).float().mean()); acc += float(hit.float().mean())
                tot += float(loss); n_up += 1
        net.eval(); it += 1
        if it == 1: t0 = time.time(); frames = N * H            # budget excludes one-off CUDA/cuDNN start-up
        if not math.isfinite(tot):
            raise RuntimeError("non-finite BC loss")
        loss_run, acc_run, ex_run = tot / n_up, acc / n_up, ex / n_up
        if it % a.log_every == 0 or it == 1:
            cur = env.log(); dE, dS = cur[0] - last_log[0], cur[1] - last_log[1]; last_log = cur
            hist.append((dE, dS)); hist = hist[-6:]
            te, ts = sum(x[0] for x in hist), sum(x[1] for x in hist)
            el = time.time() - t0
            per = " ".join(f"{BRANCH_NAMES[i]}{float(accb[i]) / n_up:.2f}" for i in range(7) if i != 3)
            print(f"it {it:4d} loss {loss_run:.4f} acc {acc_run:.3f} exact7 {ex_run:.3f} [{per}] succ {ts / max(1, te):.2f} "
                  f"beta {beta:.2f} dr {dr:.2f} lr {lr:.1e} {frames / max(el, 1e-9) / 1e3:.0f}k fps [{el:.0f}s]", flush=True)
            logger.log(it=it, steps=frames, elapsed_s=el, sps=frames / max(el, 1e-9), level=a.level, dr_scale=dr, succ_rate=ts / max(1, te) if te else None,
                       ent=None, kl=None, aux_loss=aux_l / n_up if has_aux else None, moe_bal_loss=bal_l / n_up if net.architecture == "token_moe" else None,
                       lr=lr, plr_size=None, loss=loss_run, acc=acc_run, exact7=ex_run, beta=beta,
                       **probe_routing(net, obs_b[0]))
    el = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"model": net.state_dict(), "steps": frames, "args": vars(a), "bc": {"loss": loss_run, "acc": acc_run, "exact7": ex_run, "iters": it}}, a.out)
    # clean save/load check: rebuild from the file alone, strict load, identical logits
    ck = torch.load(a.out, map_location=dev, weights_only=False)
    chk = ViperNet.from_state_dict(ck["model"]).to(dev); chk.load_state_dict(ck["model"], strict=True); chk.eval()
    with torch.no_grad():
        l1, _ = net.step(obs_b[0], net.initial_state(N, dev)); l2, _ = chk.step(obs_b[0], chk.initial_state(N, dev))
    same = bool(torch.allclose(l1.float(), l2.float(), atol=1e-4))
    logger.close()
    print(f"saved {a.out} ({it} iters, {frames:,} frames in {el:.0f} s, final loss {loss_run:.4f}, acc {acc_run:.3f}, exact7 {ex_run:.3f}, reload {'OK' if same else 'MISMATCH'})", flush=True)
    if not same: raise SystemExit("checkpoint reload mismatch")


if __name__ == "__main__":
    main()

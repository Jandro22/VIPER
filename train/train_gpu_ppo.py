"""train_gpu_ppo.py - fully GPU-resident recurrent PPO (sim in VRAM via viper_cuda_env.dll).

Speed design: one rollout step (env kernel + bf16 actor + sampling + all buffer writes) is captured in a CUDA graph and
replayed T times; the KL-anchor reference logits are computed once per rollout; the teacher kernel only runs when the BC
anchor is on; the PPO update uses 1-2 large bf16 minibatches with fused Adam.
Stability recipe (verified earlier): branch-weighted entropy, target_kl early stop, KL anchor, value-only critic warm-up,
timeout bootstrapping from the saved final observation.
usage: python train/train_gpu_ppo.py --config train/configs/stage2_a2a.yaml --init bc.pt --fast-net --minutes 3
"""
import argparse
import os
import time

import torch

from common import ViperNet, load_config, device, ROOT
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions, evaluate_actions, bc_loss, padded_logp


def build_net(init, fast, dev, mlp=False):
    if init:
        ck = torch.load(init, map_location=dev)
        sd = ck["model"] if "model" in ck else ck
        net = ViperNet.from_state_dict(sd).to(dev)
        net.load_state_dict(sd)
        return net
    return (ViperNet.mlp() if mlp else ViperNet.fast() if fast else ViperNet()).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--total-steps", type=float, default=None)
    ap.add_argument("--fast-net", action="store_true")
    ap.add_argument("--mlp-net", action="store_true", help="reactive net without the GRU (flat [T,B] updates)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--ai-hz", type=int, default=10, choices=[5, 10], help="decision rate (5 = 20 physics ticks per decision)")
    ap.add_argument("--update-graph", action="store_true", help="capture the minibatch update + Adam step in a 2nd CUDA graph (reactive --mlp-net only; no target_kl / lr decay)")
    ap.add_argument("--kl-refresh-iters", type=int, default=0, help="move the KL anchor to the current policy every N iterations when the rolling win rate improved")
    ap.add_argument("--league", action="store_true", help="GPU-resident PFSP league: 50%% current, 30%% historical (VRAM slot), 20%% scripted exploiters")
    ap.add_argument("--critic-warmup-iters", type=int, default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    dev = device()
    if a.update_graph:
        main_stream = torch.cuda.Stream(); torch.cuda.set_stream(main_stream)     # autograd + both graphs on one non-default stream
    torch.manual_seed(int(c.get("seed", 0)))
    N, T = a.envs, a.horizon
    level = int(c.get("curriculum_start", 0)); max_level = int(c.get("curriculum_max", 6))
    env = GpuVecEnv(N, c.get("scenario", "traffic"), level, seed=int(c.get("seed", 0)) + 3)
    if a.ai_hz == 5: env.set_substeps(20)
    net = build_net(a.init, a.fast_net, dev, a.mlp_net)
    H = net.hidden
    kl_coef = float(c.get("kl_coef", 0.0))
    anchor = None
    if kl_coef > 0:
        anchor = ViperNet.from_state_dict(net.state_dict()).to(dev); anchor.load_state_dict(net.state_dict()); anchor.eval()
        for p_ in anchor.parameters(): p_.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=float(c.get("lr", 1e-4)), eps=1e-5, fused=True, capturable=bool(a.update_graph))
    ug = {"graph": None}
    gamma, lam = float(c.get("gamma", 0.995)), float(c.get("gae_lambda", 0.95))
    # value normalisation: the critic head predicts symlog(return); GAE runs on the decoded (real-unit) values, so a larger gamma
    # (0.997+) with long, sparse-reward episodes does not blow up the value gradients
    vsym = bool(c.get("value_symlog", False))
    sl = (lambda x: torch.sign(x) * torch.log1p(x.abs())) if vsym else (lambda x: x)
    se = (lambda x: torch.sign(x) * torch.expm1(x.abs())) if vsym else (lambda x: x)
    clip, ent_c, vf_c = float(c.get("clip", 0.2)), float(c.get("ent_coef", 0.0005)), float(c.get("vf_coef", 0.5))
    epochs, n_mb = int(c.get("epochs", 2)), int(c.get("minibatches", 2))
    bc0, bc_iters, bc_floor = float(c.get("bc_coef", 0.0)), int(c.get("bc_decay_iters", 1000)), float(c.get("bc_floor", 0.0))
    target_kl = float(c.get("target_kl", 0.0))
    warm = a.critic_warmup_iters if a.critic_warmup_iters is not None else int(c.get("critic_warmup_iters", 10))
    total = int(a.total_steps or c.get("total_steps", 1e9))
    up = float(c.get("advance_success", 0.9)); min_eps = int(c.get("curriculum_min_episodes", 400))
    out = a.out or os.path.join(ROOT, "train", "checkpoints", c.get("name", "gpu") + "_gpu.pt")
    lr0 = opt.param_groups[0]["lr"]
    use_teacher = bc0 > 0
    league = a.league or bool(c.get("league", False))
    nc, nh = int(0.5 * N), int(0.3 * N)
    if league:
        net_h = ViperNet.from_state_dict(net.state_dict()).to(dev); net_h.load_state_dict(net.state_dict()); net_h.eval()
        for p_ in net_h.parameters(): p_.requires_grad_(False)
        hr = torch.zeros(N, 4, net.hidden, device=dev); ra = torch.zeros(N, 4, 7, dtype=torch.int32, device=dev)
        ext = torch.zeros(N, dtype=torch.uint8, device=dev); ext[:nc + nh] = 1
        prof = torch.zeros(N, dtype=torch.uint8, device=dev)
        prof[nc + nh:] = (1 + (torch.arange(N - nc - nh, device=dev) * 3) // max(1, N - nc - nh)).to(torch.uint8)
        env.red_obs(); env.configure_red(ext, prof)
        archive = []

    f32 = dict(device=dev, dtype=torch.float32)
    obs_b = torch.zeros(T, N, 289, **f32); act_b = torch.zeros(T, N, 7, dtype=torch.long, device=dev)
    teach_b = torch.zeros(T, N, 7, dtype=torch.long, device=dev)
    logp_b = torch.zeros(T, N, **f32); rew_b = torch.zeros(T, N, **f32); done_b = torch.zeros(T, N, **f32)
    term_b = torch.zeros(T, N, **f32); trunc_b = torch.zeros(T, N, **f32); val_b = torch.zeros(T, N, **f32)
    priv_b = torch.zeros(T, N, 16, **f32); fobs_b = torch.zeros(T, N, 289, **f32); fpriv_b = torch.zeros(T, N, 16, **f32)
    hpost_b = torch.zeros(T, N, H, **f32); dprev_b = torch.zeros(T, N, **f32)
    hS = net.initial_state(N, dev); dpS = torch.zeros(N, **f32); idx = torch.zeros(1, dtype=torch.long, device=dev)

    def put(buf, x):
        buf.index_copy_(0, idx, x.unsqueeze(0).to(buf.dtype))

    def rollout_step():                      # fixed shapes, no host syncs -> CUDA-graph capturable
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            obs = env.obs
            put(obs_b, obs); put(dprev_b, dpS)
            hS.mul_((1 - dpS).unsqueeze(-1))
            logits, hn = net.step(obs, hS)
            hS.copy_(hn.float())
            pv = env.privileged(); put(priv_b, pv)
            put(val_b, se(net.value(hS, pv).float()))
            acts, logp, _ = sample_actions(logits)
            put(act_b, acts); put(logp_b, logp)
            env.act.copy_(acts.int())
            if league:
                ro = env.red_obs(); hr.mul_((1 - dpS).view(N, 1, 1))
                lc, hc = net.step(ro[:nc].reshape(-1, 289), hr[:nc].reshape(-1, H)); hr[:nc] = hc.float().view(nc, 4, H)
                ra[:nc] = sample_actions(lc)[0].view(nc, 4, 7).int()
                if nh:
                    lh, hh = net_h.step(ro[nc:nc + nh].reshape(-1, 289), hr[nc:nc + nh].reshape(-1, H)); hr[nc:nc + nh] = hh.float().view(nh, 4, H)
                    ra[nc:nc + nh] = sample_actions(lh)[0].view(nh, 4, 7).int()
                env.set_red_actions(ra)
            env.step()
            put(rew_b, env.rew); put(term_b, env.term.float()); put(trunc_b, env.trunc.float())
            put(fobs_b, env.fobs); put(fpriv_b, env.fpriv); put(hpost_b, hS)
            dpS.copy_(((env.term | env.trunc) > 0).float()); put(done_b, dpS)
            idx.add_(1)

    graph = None
    net.eval()
    if not a.no_graph and not use_teacher:
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3): rollout_step()
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                rollout_step()
            print("rollout step captured in a CUDA graph", flush=True)
        except Exception as e:                    # fall back cleanly, say why
            graph = None
            print("CUDA-graph capture failed, using eager rollout:", repr(e)[:300], flush=True)

    steps, it = 0, 0
    best_rate, cur_rate = 0.0, 0.0
    t_start = time.time(); last = env.log(); hist = []
    print(f"GPU PPO: {N} envs x {T} = {N*T:,} steps/iter, net {sum(p.numel() for p in net.parameters())/1e3:.0f}k params, "
          f"scenario={c.get('scenario')} level={level}", flush=True)

    while steps < total and (time.time() - t_start) / 60 < a.minutes:
        net.eval(); h0 = hS.clone(); idx.zero_()
        torch.cuda.synchronize(); t_r = time.time()
        for t in range(T):
            if graph is not None: graph.replay()
            else:
                if use_teacher and (it < bc_iters or bc_floor > 0): teach_b[t] = env.teacher_actions().long()
                rollout_step()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            nv = se(net.value(net.step(env.obs, hS * (1 - dpS).unsqueeze(-1))[1], env.privileged()).float())
            tmask = trunc_b > 0
            trunc_val = torch.zeros(T, N, device=dev)
            fh = net.step(fobs_b.view(-1, 289), hpost_b.view(-1, H))[1]          # all rows (fixed shape, no host sync)
            tv = se(net.value(fh, fpriv_b.view(-1, 16)).float()).view(T, N)
            trunc_val = torch.where(tmask, tv, trunc_val)
            ref_lp = None
            if anchor is not None and warm <= it + 1:
                ref_lp = torch.cat([padded_logp(anchor.unroll(obs_b[:, m], h0[m], dprev_b[:, m], None)[0].float())
                                    for m in torch.arange(N, device=dev).chunk(2)], dim=1)   # once per rollout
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
        if total < 1e9:
            for g in opt.param_groups: g["lr"] = lr0 * max(0.1, 1 - steps / total)
        pg_on = it >= warm
        bc_coef = max(bc_floor if bc0 > 0 else 0.0, bc0 * max(0.0, 1 - it / max(1, bc_iters)))
        stop = False
        if a.update_graph and not net.use_gru and pg_on and bc_coef == 0:
            if ug["graph"] is None:                    # build static buffers + capture once (first policy-gradient iteration)
                ug["mb"] = torch.zeros(N // n_mb, dtype=torch.long, device=dev)
                ug["adv"] = torch.zeros_like(adv); ug["ret"] = torch.zeros_like(ret)
                ug["h0"] = torch.zeros(N, H, device=dev)
                ug["ref"] = ref_lp.clone() if ref_lp is not None else None
                ug["adv"].copy_(adv); ug["ret"].copy_(ret)

                def upd():
                    mbx = ug["mb"]
                    A = ug["adv"][:, mbx]; A = (A - A.mean()) / (A.std() + 1e-8)
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        logits, v, _ = net.unroll(obs_b[:, mbx], ug["h0"][mbx], dprev_b[:, mbx], priv_b[:, mbx], detach_value=False)
                        nlp, ent_ = evaluate_actions(logits, act_b[:, mbx])
                        ratio = (nlp - logp_b[:, mbx]).exp()
                        pg = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                        vl = 0.5 * (v.float() - sl(ug["ret"][:, mbx])).pow(2).mean()
                        loss = vf_c * vl - ent_c * ent_.mean() + pg
                        if ug["ref"] is not None:
                            cp_ = padded_logp(logits.float()); rp = ug["ref"][:, mbx]
                            loss = loss + kl_coef * (rp.exp() * (rp - cp_)).sum(-1).sum(-1).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    return ent_
                ug["fn"] = upd
                ug["mb"].copy_(torch.arange(N // n_mb, device=dev))
                for _ in range(3):
                    opt.zero_grad(set_to_none=True); upd()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph(); opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(g, stream=main_stream):
                    ug["ent"] = upd()
                ug["graph"] = g
                print("  >>> update CUDA graph captured", flush=True)
            ug["adv"].copy_(adv); ug["ret"].copy_(ret)
            if ug["ref"] is not None and ref_lp is not None: ug["ref"].copy_(ref_lp)
            for ep in range(epochs):
                for mb in torch.randperm(N, device=dev).chunk(n_mb):
                    ug["mb"].copy_(mb); ug["graph"].replay()
            ent = ug["ent"]
            stop = True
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
                    vl = 0.5 * (v.float() - sl(ret[:, mb])).pow(2).mean()
                    if pg_on:
                        loss = vf_c * vl - ent_c * ent.mean() + pg
                        if bc_coef > 0: loss = loss + bc_coef * bc_loss(logits, teach_b[:, mb])
                        if ref_lp is not None:
                            cp_ = padded_logp(logits.float()); rp = ref_lp[:, mb]
                            loss = loss + kl_coef * (rp.exp() * (rp - cp_)).sum(-1).sum(-1).mean()
                    else:
                        loss = vf_c * vl
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                if pg_on and target_kl > 0 and ((ratio - 1) - torch.log(ratio)).mean().item() > 1.5 * target_kl:
                    stop = True; break
        torch.cuda.synchronize(); t_upd = time.time() - t_u
        steps += N * T; it += 1
        if anchor is not None and a.kl_refresh_iters and it % a.kl_refresh_iters == 0 and cur_rate > best_rate + 0.005:
            anchor.load_state_dict(net.state_dict()); best_rate = cur_rate
            print(f"  >>> KL anchor refreshed (rolling win rate {cur_rate:.1%})", flush=True)
        if league and it % 10 == 0:
            archive.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}); archive = archive[-64:]
            net_h.load_state_dict(archive[int(torch.randint(len(archive), (1,)))])        # rotate the historical VRAM slot
        if it % 10 == 0 or it == 1:
            cur = env.log(); dE, dS = cur[0] - last[0], cur[1] - last[1]; last = cur
            hist.append((dE, dS)); hist = hist[-6:]
            te, ts = sum(x[0] for x in hist), sum(x[1] for x in hist); rate = ts / max(1, te); cur_rate = rate
            print(f"it {it:4d} steps {steps/1e6:7.2f}M lvl {level} succ {rate:5.1%} (eps {te}) ent {ent.mean().item():.2f} "
                  f"rollout_ms {t_roll*1000:.0f} update_ms {t_upd*1000:.0f} end2end {N*T/(t_roll+t_upd)/1000:.0f}k SPS "
                  f"[{(time.time()-t_start)/60:.1f} min]", flush=True)
            if te >= min_eps and rate >= up and level < max_level:
                level += 1; env.set_curriculum(level); hist = []; print(f"  >>> curriculum -> level {level}", flush=True)
    torch.save({"model": net.state_dict(), "steps": steps, "level": level}, out)
    print("saved", out, f"{steps:,} steps in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

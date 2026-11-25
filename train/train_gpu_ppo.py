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

import numpy as np
from dr_curriculum import DrCurriculum, add_args as add_dr_args
import torch

from common import ViperNet, load_config, device, ROOT
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions, evaluate_actions, bc_loss, padded_logp
from plr import PrioritizedLevelReplay
from telemetry import JsonlLogger, probe_routing, inject_config_defaults
from fresh_eval import FreshEval
import critic_pretrain


def build_net(init, fast, dev, mlp=False, legacy=False, router_std=0.02, expert_noise=0.03):
    if init:
        ck = torch.load(init, map_location=dev, weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        if legacy:                                   # keep a legacy DeepSets checkpoint as legacy (no MoE upgrade)
            net = ViperNet.from_state_dict(sd).to(dev); net.load_state_dict(sd); return net
        return ViperNet.upgrade_from_state_dict(sd, router_std, expert_noise).to(dev)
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
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--minibatches", type=int, default=None)
    add_dr_args(ap)
    ap.add_argument("--kl-frac", type=float, default=0.25, help="fraction of envs per iteration on which the KL anchor is evaluated (1 = all)")
    ap.add_argument("--legacy-net", action="store_true", help="keep a legacy DeepSets checkpoint as legacy instead of upgrading it to the Soft-MoE architecture")
    ap.add_argument("--no-compact", action="store_true", help="disable the compact entity path in updates")
    ap.add_argument("--update-graph", action="store_true", help="capture the minibatch update + Adam step in a 2nd CUDA graph (reactive --mlp-net only; no target_kl / lr decay)")
    ap.add_argument("--kl-refresh-iters", type=int, default=0, help="move the KL anchor to the current policy every N iterations when the rolling win rate improved")
    ap.add_argument("--league", action="store_true", help="GPU-resident PFSP league: 50%% current, 30%% historical (VRAM slot), 20%% scripted exploiters")
    ap.add_argument("--critic-warmup-iters", type=int, default=None, help="value-only iterations after loading a (BC) checkpoint: the actor, encoder, MoE, GRU and aux head receive NO gradient "
                    "(no aux/balance/policy loss), only the critic + privileged encoder train, so advantages are meaningful before actor gradients turn on")
    ap.add_argument("--critic-mc-pretrain-secs", type=float, default=0.0, help="Monte-Carlo critic pre-training before PPO: the frozen actor plays COMPLETE episodes (80%% DR 1 / 20%% DR 0 envs), exact discounted returns, "
                    "critic + privileged encoder only, for this many seconds (see critic_pretrain.py); logs explained variance before/after")
    ap.add_argument("--critic-mc-dr0-frac", type=float, default=0.2, help="share of the MC pre-training envs at dr_scale 0")
    ap.add_argument("--critic-mc-envs", type=int, default=1024, help="envs collected for the MC pre-training (80%% at DR 1, 20%% at DR 0)")
    ap.add_argument("--critic-lr-mult", type=float, default=1.0, help="LR multiplier of the critic + privileged encoder (a cold critic needs a larger step than the BC-tuned actor)")
    ap.add_argument("--dr0-frac", type=float, default=0.0, help="share of the training envs held at dr_scale 0 (flat world) while the rest follow the curriculum / config dr_scale")
    ap.add_argument("--snp-every", type=int, default=None, help="shrink-and-perturb period in iterations (0 = off); default: config shrink_perturb_every")
    ap.add_argument("--no-plr", action="store_true", help="disable prioritized randomized episode replay (no replay at all: every episode is a fresh seed)")
    ap.add_argument("--plr-replay-prob", type=float, default=0.5, help="cap on the share of episodes that replay a stored seed (>= 1 - this are always fresh unseen seeds)")
    ap.add_argument("--eval-every", type=int, default=None, help="iterations between fresh-seed greedy evaluations that GATE the dr_scale/level curriculum and the best-checkpoint saver "
                    "(default 80 when a dr curriculum is active, else 0 = gate on training rollouts). 0 disables")
    ap.add_argument("--eval-episodes", type=int, default=256, help="envs (= first-episode evaluations) per fresh-seed evaluation")
    ap.add_argument("--eval-steps", type=int, default=3100, help="max decision steps per fresh-seed evaluation (unfinished episodes count as failures)")
    ap.add_argument("--router-lr-mult", type=float, default=1.0, help="LR multiplier for the token/task router weights (3 = unchain MoE specialisation)")
    ap.add_argument("--router-init-std", type=float, default=0.02, help="std of the router init when a legacy checkpoint is upgraded to Soft-MoE")
    ap.add_argument("--expert-noise", type=float, default=0.03, help="relative perturbation of the cloned token experts on upgrade (symmetry breaking)")
    ap.add_argument("--min-best-episodes", type=int, default=500, help="episodes in the rolling window before a (dr_scale, rate) best checkpoint may be saved")
    ap.add_argument("--log-jsonl", default=None, help="append one JSON line per log interval (routing/expert diagnostics included; see telemetry.py)")
    inject_config_defaults(ap)
    a = ap.parse_args()
    c = load_config(a.config)
    dev = device()
    if a.update_graph:
        main_stream = torch.cuda.Stream(); torch.cuda.set_stream(main_stream)     # autograd + both graphs on one non-default stream
    torch.manual_seed(int(c.get("seed", 0)))
    N, T = a.envs, a.horizon
    level = int(c.get("curriculum_start", 0)); max_level = int(c.get("curriculum_max", 6))
    env = GpuVecEnv(N, c.get("scenario", "traffic"), level, seed=int(c.get("seed", 0)) + 3)
    drc = DrCurriculum.from_args(a)
    eval_every = a.eval_every if a.eval_every is not None else (80 if drc is not None else 0)
    fe = FreshEval(c.get("scenario", "traffic"), a.eval_episodes, seed=int(c.get("seed", 0)) + 424242) if eval_every > 0 else None
    eval_hist = []; ev_rate = None
    if drc is not None:
        env.set_dr_scale(drc.scale, reset=True); env.set_dr_scale_slice(0, int(a.dr0_frac * N), 0.0, reset=True); print(f"dr_scale curriculum: {drc.scale:.2f} -> {drc.end:.2f} step {drc.step} (advance at >{drc.thresh:.0%} over {drc.window} episodes)", flush=True)
    if a.ai_hz == 5: env.set_substeps(20)
    use_plr = bool(c.get("plr", True)) and not a.no_plr
    plr = PrioritizedLevelReplay(int(c.get("plr_capacity", 8192)), max(float(c.get("plr_new_fraction", 0.4)), 1.0 - a.plr_replay_prob),
                                 int(c.get("seed", 0)) + 17, float(c.get("plr_solved_retest", 0.1))) if use_plr else None
    seen_episodes = env.episode_info()[0][:, 0].copy() if plr is not None else None
    if plr is not None and a.init:
        prior_ck = torch.load(a.init, map_location="cpu", weights_only=False)
        if prior_ck.get("plr") is not None: plr.load_state_dict(prior_ck["plr"])
    net = build_net(a.init, a.fast_net, dev, a.mlp_net, a.legacy_net, a.router_init_std, a.expert_noise)
    H = net.hidden
    kl_coef = float(c.get("kl_coef", 0.0))
    anchor = None
    if kl_coef > 0:
        anchor = ViperNet.from_state_dict(net.state_dict()).to(dev); anchor.load_state_dict(net.state_dict()); anchor.eval()
        for p_ in anchor.parameters(): p_.requires_grad_(False)
    base_lr = float(c.get("lr", 1e-4))
    r_params = [p_ for n_, p_ in net.named_parameters() if "router" in n_]
    k_params = [p_ for n_, p_ in net.named_parameters() if n_.startswith(("critic.", "priv."))]
    k_ids = {id(p_) for p_ in k_params}
    o_params = [p_ for n_, p_ in net.named_parameters() if "router" not in n_ and id(p_) not in k_ids]
    groups = [{"params": o_params, "lr": base_lr, "lr_mult": 1.0}] + ([{"params": r_params, "lr": base_lr * a.router_lr_mult, "lr_mult": a.router_lr_mult}] if r_params else []) \
             + [{"params": k_params, "lr": base_lr * a.critic_lr_mult, "lr_mult": a.critic_lr_mult}]
    opt = torch.optim.Adam(groups, lr=base_lr, eps=1e-5, fused=True, capturable=bool(a.update_graph))
    ug = {"graph": None}
    gamma, lam = float(c.get("gamma", 0.995)), float(c.get("gae_lambda", 0.95))
    boot = 1.0 if c.get("bootstrap_timeouts", True) else 0.0     # 0: a timeout is a real end of mission (its penalty is not diluted by V(final state))
    # value normalisation: the critic head predicts symlog(return); GAE runs on the decoded (real-unit) values, so a larger gamma
    # (0.997+) with long, sparse-reward episodes does not blow up the value gradients
    vsym = bool(c.get("value_symlog", False))
    sl = (lambda x: torch.sign(x) * torch.log1p(x.abs())) if vsym else (lambda x: x)
    se = (lambda x: torch.sign(x) * torch.expm1(x.abs())) if vsym else (lambda x: x)
    clip, ent_c, vf_c = float(c.get("clip", 0.2)), float(c.get("ent_coef", 0.0005)), float(c.get("vf_coef", 0.5))
    epochs, n_mb = a.epochs or int(c.get("epochs", 2)), a.minibatches or int(c.get("minibatches", 2))
    bc0, bc_iters, bc_floor = float(c.get("bc_coef", 0.0)), int(c.get("bc_decay_iters", 1000)), float(c.get("bc_floor", 0.0))
    target_kl = float(c.get("target_kl", 0.0))
    warm = a.critic_warmup_iters if a.critic_warmup_iters is not None else int(c.get("critic_warmup_iters", 10))
    total = int(a.total_steps or c.get("total_steps", 1e9))
    up = float(c.get("advance_success", 0.9)); min_eps = int(c.get("curriculum_min_episodes", 400))
    out = a.out or os.path.join(ROOT, "train", "checkpoints", c.get("name", "gpu") + "_gpu.pt")
    initial_weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    aux_coef = float(c.get("aux_coef", 0.02))
    moe_balance_coef = float(c.get("moe_balance_coef", 0.01))
    plasticity_every = a.snp_every if a.snp_every is not None else int(c.get("shrink_perturb_every", 250))
    plasticity_shrink = float(c.get("shrink_perturb", 0.001))
    plasticity_noise = float(c.get("perturb_std", 0.0001))
    lr0 = opt.param_groups[0]["lr"]
    tel = JsonlLogger(a.log_jsonl, meta={"tool": "train_gpu_ppo", "config": a.config, "args": vars(a), "net": net.architecture})
    aux_last = kl_last = clip_last = None; ev_first = None; ev_mc_first = None; ev_hist = []
    best_key, best_saved = (-1.0, -1.0), False

    def save_ckpt(path, extra):
        torch.save({"model": net.state_dict(), "steps": steps, "level": level, "plr": plr.state_dict() if plr is not None else None,
                    "dr_curriculum": drc.state_dict() if drc is not None else None, **extra}, path)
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
    aux_b = torch.zeros(T, N, 6, **f32)
    hpost_b = torch.zeros(T, N, H, **f32); dprev_b = torch.zeros(T, N, **f32)
    hS = net.initial_state(N, dev); dpS = torch.zeros(N, **f32); idx = torch.zeros(1, dtype=torch.long, device=dev); ct = [0]

    def put(buf, x):
        buf[ct[0]].copy_(x.to(buf.dtype))          # plain slice copy (t is a Python constant inside the captured whole-rollout graph)

    def rollout_step():                      # fixed shapes, no host syncs -> CUDA-graph capturable
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            obs = env.obs
            put(obs_b, obs); put(dprev_b, dpS)
            hS.mul_((1 - dpS).unsqueeze(-1))
            logits, hn = net.step(obs, hS)
            hS.copy_(hn.float())
            pv = env.privileged(); put(priv_b, pv)
            put(aux_b, env.auxiliary())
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

    def rollout_all():
        for t_ in range(T):
            ct[0] = t_
            rollout_step()

    net.eval()
    kc = {"cap": 16}                           # entity-slot cap: slots are priority-sorted with valid ones first -> slicing is exact when cap >= max valid

    def set_cap(c_):
        kc["cap"] = c_
        for m_ in (net, net_h if league else None, anchor):
            if m_ is not None: m_.enc.kcap = None if c_ >= 16 else c_

    def build_graph():
        if a.no_graph or use_teacher: return None
        try:
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                for _ in range(2): rollout_all()
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            g_ = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_):
                rollout_all()
            return g_
        except Exception as e:                    # fall back cleanly, say why
            print("CUDA-graph capture failed, using eager rollout:", repr(e)[:300], flush=True)
            return None

    graph = build_graph()
    if graph is not None: print("rollout step captured in a CUDA graph", flush=True)
    prof = {}
    pending_cap = None
    env.act.zero_(); torch.cuda.synchronize(); _t = time.time()
    for _ in range(T): env.step()
    torch.cuda.synchronize(); prof['env'] = (time.time() - _t) * 1000.0
    steps, it = 0, 0
    best_rate, cur_rate = 0.0, 0.0
    t_start = time.time(); last = env.log(); hist = []
    if a.critic_mc_pretrain_secs > 0:
        nd1 = a.critic_mc_envs - int(round(a.critic_mc_dr0_frac * a.critic_mc_envs))
        critic_pretrain.pretrain(net, c.get("scenario", "traffic"), level, gamma, sl, se, dev, train_secs=a.critic_mc_pretrain_secs, n_dr1=nd1, n_dr0=a.critic_mc_envs - nd1)
        net.train()
    print(f"GPU PPO: {N} envs x {T} = {N*T:,} steps/iter, net {sum(p.numel() for p in net.parameters())/1e3:.0f}k params, "
          f"scenario={c.get('scenario')} level={level}", flush=True)

    while steps < total and (time.time() - t_start) / 60 < a.minutes:
        if plr is not None:
            replay_seed, replay_level = plr.sample(N, level, max_level)
            env.set_episode_samples(replay_seed, replay_level)
        for m_ in (net, anchor):
            if m_ is not None: m_.enc.compact = False; m_.enc.kcap = None if kc['cap'] >= 16 else kc['cap']
        if pending_cap is not None:
            set_cap(pending_cap); pending_cap = None; idx.zero_(); graph = build_graph()
            if a.update_graph: ug['graph'] = None
        net.eval(); h0 = hS.clone(); idx.zero_()
        torch.cuda.synchronize(); t_r = time.time()
        if graph is not None: graph.replay()                                   # the whole T-step rollout is ONE graph launch
        else:
            for t in range(T):
                ct[0] = t
                if use_teacher and (it < bc_iters or bc_floor > 0): teach_b[t] = env.teacher_actions().long()
                rollout_step()
        torch.cuda.synchronize(); t_roll = time.time() - t_r                       # graph replay (env + policy inference + buffer writes) only
        if plr is not None:
            epi, _ = env.episode_info()
            finished = epi[:, 0] != seen_episodes
            for ei in np.nonzero(finished)[0]:
                seed = int(epi[ei, 1]) & 0xFFFFFFFF
                plr.observe(seed, int(epi[ei, 2]), bool(epi[ei, 3]))
            seen_episodes = epi[:, 0].copy()
        t_p = time.time()
        for m_ in (net, anchor):                                                    # post-rollout passes use the exact compact entity path
            if m_ is not None: m_.enc.kcap = None; m_.enc.compact = not a.no_compact
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            nv = se(net.value(net.step(env.obs, hS * (1 - dpS).unsqueeze(-1))[1], env.privileged()).float())
            trunc_val = torch.zeros(T, N, device=dev)
            ti = (trunc_b > 0).nonzero(as_tuple=True)                               # only truncated rows need a bootstrap value (~1%)
            if ti[0].numel() > 0:
                fh = net.step(fobs_b[ti], hpost_b[ti])[1]
                trunc_val[ti] = se(net.value(fh, fpriv_b[ti]).float())
            ref_lp = None; ref_mask = None
            if anchor is not None and warm <= it + 1:
                if a.kl_frac >= 1.0 or a.update_graph:
                    ref_lp = torch.cat([padded_logp(anchor.unroll(obs_b[:, m], h0[m], dprev_b[:, m], None)[0].float())
                                        for m in torch.arange(N, device=dev).chunk(2)], dim=1)   # once per rollout
                    ref_mask = None
                else:                                    # KL anchor on a rotating fraction of the envs: same regulariser, a fraction of the anchor forward pass
                    nk = max(1, int(N * a.kl_frac)); o0 = (it * nk) % N; o0 = min(o0, N - nk)
                    ref_lp = torch.zeros(T, N, 7, 11, device=dev); ref_mask = torch.zeros(N, device=dev)
                    sl_ = slice(o0, o0 + nk)
                    ref_lp[:, sl_] = padded_logp(anchor.unroll(obs_b[:, sl_], h0[sl_], dprev_b[:, sl_], None)[0].float()); ref_mask[sl_] = 1.0
        torch.cuda.synchronize(); t_post = time.time() - t_p
        cap_used = kc['cap']
        _cnt = (obs_b[:, :, 65::14] > 0.5).sum(-1); kmax = int(_cnt.max().item())
        want = min(16, max(4, kmax + 3))
        if want > kc['cap'] or want < kc['cap'] - 2: pending_cap = want          # applied at the top of the next iteration (buffers are rewritten then)
        for m_ in (net, anchor):                                      # updates use the exact compact entity path (valid slots only)
            if m_ is not None: m_.enc.kcap = None; m_.enc.compact = not a.no_compact

        torch.cuda.synchronize(); t_g = time.time()
        adv = torch.zeros(T, N, device=dev); last_a = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nxt = nv if t == T - 1 else val_b[t + 1]
            nxt = torch.where(trunc_b[t] > 0, trunc_val[t] * boot, nxt)
            delta = rew_b[t] + gamma * nxt * (1 - term_b[t]) - val_b[t]
            last_a = delta + gamma * lam * (1 - done_b[t]) * last_a
            adv[t] = last_a
        ret = adv + val_b
        ev_t = 1.0 - (ret - val_b).var() / ret.var().clamp_min(1e-8)          # SB3-style EV vs the GAE target (target contains the critic's own values: optimistic)
        # bias-free critic check: exact Monte-Carlo discounted return for every step whose episode TERMINATES inside this rollout (no bootstrap, no truncation)
        g_mc = torch.zeros_like(rew_b); ok_mc = torch.zeros_like(rew_b, dtype=torch.bool)
        for t_ in reversed(range(T)):
            tm_ = term_b[t_] > 0
            nxt_g = g_mc[t_ + 1] if t_ + 1 < T else torch.zeros(N, device=dev); nxt_ok = ok_mc[t_ + 1] if t_ + 1 < T else torch.zeros(N, dtype=torch.bool, device=dev)
            cont = (done_b[t_] <= 0)
            g_mc[t_] = rew_b[t_] + torch.where(cont, gamma * nxt_g, torch.zeros_like(nxt_g))
            ok_mc[t_] = tm_ | (cont & nxt_ok)
        if bool(ok_mc.any()):
            gm, vm = g_mc[ok_mc], val_b[ok_mc]
            ev_mc_t = 1.0 - (gm - vm).var() / gm.var().clamp_min(1e-8); n_mc = int(ok_mc.sum())
        else:
            ev_mc_t = torch.zeros(()); n_mc = 0
        if it == 0: ev_first = float(ev_t); ev_mc_first = float(ev_mc_t)
        torch.cuda.synchronize(); t_gae = time.time() - t_g

        t_u = time.time(); net.train()
        if total < 1e9:
            for g in opt.param_groups: g["lr"] = lr0 * g.get("lr_mult", 1.0) * max(0.1, 1 - steps / total)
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
                        if net.last_aux_prediction is not None:
                            loss = loss + aux_coef * (net.last_aux_prediction.float() - aux_b[:, mbx]).square().mean()
                        if net.last_balance_loss is not None:
                            loss = loss + moe_balance_coef * net.last_balance_loss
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
                            kl_t = (rp.exp() * (rp - cp_)).sum(-1).sum(-1)
                            if ref_mask is None: loss = loss + kl_coef * kl_t.mean()
                            else:
                                mk = ref_mask[mb].unsqueeze(0)
                                loss = loss + kl_coef * (kl_t * mk).sum() / (mk.sum() * kl_t.shape[0]).clamp(min=1.0)
                    else:
                        loss = vf_c * vl
                    if pg_on and net.last_aux_prediction is not None:
                        aux_l_ = (net.last_aux_prediction.float() - aux_b[:, mb]).square().mean(); aux_last = aux_l_.detach()
                        loss = loss + aux_coef * aux_l_
                    kl_last = ((ratio - 1) - torch.log(ratio)).mean().detach()
                    clip_last = ((ratio - 1).abs() > clip).float().mean().detach()
                    if pg_on and net.last_balance_loss is not None:
                        loss = loss + moe_balance_coef * net.last_balance_loss
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                if pg_on and target_kl > 0 and ((ratio - 1) - torch.log(ratio)).mean().item() > 1.5 * target_kl:
                    stop = True; break
        torch.cuda.synchronize(); t_upd = time.time() - t_u
        steps += N * T; it += 1
        if warm > 0 and it == warm:
            print(f"  [critic warm-up done after {warm} value-only iterations] explained variance: Monte-Carlo (terminating segments, n={n_mc}) {ev_mc_first:.3f} (iteration 1) -> {float(ev_mc_t):.3f}; GAE-target EV {ev_first:.3f} -> {float(ev_t):.3f}; actor gradients on from the next iteration", flush=True)
        if plasticity_every > 0 and it % plasticity_every == 0 and (plasticity_shrink > 0.0 or plasticity_noise > 0.0):
            with torch.no_grad():
                for name, p in net.named_parameters():
                    if name not in initial_weights: continue
                    p.mul_(1.0 - plasticity_shrink).add_(initial_weights[name], alpha=plasticity_shrink)
                    if plasticity_noise > 0.0:
                        p.add_(torch.randn_like(p), alpha=plasticity_noise)
                    state = opt.state.get(p, {})
                    if "exp_avg" in state: state["exp_avg"].mul_(1.0 - plasticity_shrink)
                    if "exp_avg_sq" in state: state["exp_avg_sq"].mul_(1.0 - plasticity_shrink)
            print(f"  >>> shrink-and-perturb applied at iteration {it}", flush=True)
        if anchor is not None and a.kl_refresh_iters and it % a.kl_refresh_iters == 0 and cur_rate > best_rate + 0.005:
            anchor.load_state_dict(net.state_dict()); best_rate = cur_rate
            print(f"  >>> KL anchor refreshed (rolling win rate {cur_rate:.1%})", flush=True)
        if league and it % 10 == 0:
            archive.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}); archive = archive[-64:]
            net_h.load_state_dict(archive[int(torch.randint(len(archive), (1,)))])        # rotate the historical VRAM slot
        if fe is not None and it % eval_every == 0:
            _t = time.time(); _bal, _aux = net.last_balance_loss, net.last_aux_prediction
            def _ev_act(obs, h):
                with torch.autocast("cuda", dtype=torch.bfloat16): lg_, h_ = net.step(obs, h)
                return sample_actions(lg_, True)[0].int(), h_
            w_, d_, n_ = fe.run_net(net, level, drc.scale if drc is not None else 1.0, a.eval_steps)
            net.last_balance_loss, net.last_aux_prediction = _bal, _aux
            eval_hist.append((n_, w_)); eval_hist = eval_hist[-2:]; ev_rate = w_ / n_
            if drc is not None:
                drc.observe(n_, w_)
                if drc.episodes >= a.min_best_episodes and (drc.scale, drc.rate) > best_key:       # BEFORE maybe_advance() clears the window
                    best_key = (drc.scale, drc.rate); save_ckpt(out, {"best": {"dr_scale": drc.scale, "rate": drc.rate, "it": it, "gate": "fresh-seed eval"}}); best_saved = True
            print(f"  [fresh-seed eval] {w_}/{n_} wins ({ev_rate:.1%}, {d_} finished, lvl {level}{f', dr {drc.scale:.2f}' if drc is not None else ''}) {time.time() - _t:.1f}s", flush=True)
        if it % 10 == 0 or it == 1:
            cur = env.log(); dE, dS = cur[0] - last[0], cur[1] - last[1]; last = cur
            hist.append((dE, dS)); hist = hist[-6:]
            te, ts = sum(x[0] for x in hist), sum(x[1] for x in hist); rate = ts / max(1, te); cur_rate = rate
            if drc is not None:
                if fe is None: drc.observe(dE, dS)          # with a fresh-seed eval the curriculum never reads PLR-biased training rollouts
                pre_rate = drc.rate; nd = drc.maybe_advance(it)
                if nd is not None:
                    env.set_dr_scale(nd); env.set_dr_scale_slice(0, int(a.dr0_frac * N), 0.0); best_rate = 0.0          # new frontier: the KL-anchor "best rate" restarts (harder DR worlds have lower raw win rates)
                    if plr is not None: plr.decay_for_new_dr()
                    print(f"  >>> dr_scale -> {nd:.2f} (rolling success {pre_rate:.1%}); PLR priorities of older seeds decayed", flush=True)
            torch.cuda.synchronize(); _t = time.time()
            for _ in range(T): env.step()          # profile only: env cost under the current (maneuvering) states
            torch.cuda.synchronize(); prof['env'] = (time.time() - _t) * 1000.0
            tot = t_roll + t_post + t_gae + t_upd
            plr_txt = f" PLR {plr.size}/{plr.capacity}" if plr is not None else ""
            print(f"it {it:4d} steps {steps/1e6:7.2f}M lvl {level} succ {rate:5.1%} (eps {te}) ev {float(ev_t):.2f}/mc {float(ev_mc_t):.2f} ent {ent.mean().item():.2f}{plr_txt}{f' dr {drc.scale:.2f}' if drc is not None else ''} "
                  f"env_ms {prof.get('env', 0):.0f} rollout_infer_ms {max(0.0, t_roll*1000 - prof.get('env', 0)):.0f} (rollout total {t_roll*1000:.0f}) post_ms {t_post*1000:.0f} gae_ms {t_gae*1000:.0f} "
                  f"update_ms {t_upd*1000:.0f} total_ms {tot*1000:.0f} sps {N*T/tot/1000:.0f}k [{(time.time()-t_start)/60:.1f} min]", flush=True)
            if tel.f is not None:
                tel.log(it=it, steps=steps, elapsed_s=time.time() - t_start, sps=N * T / max(tot, 1e-9), level=level, dr_scale=drc.scale if drc is not None else None,
                        succ_rate=rate, ent=ent.mean().item(), kl=None if kl_last is None else kl_last.item(),
                        aux_loss=None if aux_last is None else aux_last.item(),
                        moe_bal_loss=None if net.last_balance_loss is None or net.architecture != "token_moe" else float(net.last_balance_loss.detach()),
                        lr=opt.param_groups[0]["lr"], plr_size=plr.size if plr is not None else None, episodes=te, eval_rate=ev_rate, clipfrac=None if clip_last is None else clip_last.item(), explained_var=float(ev_t), explained_var_mc=float(ev_mc_t),
                        **probe_routing(net, obs_b[0]))
            g_eps, g_rate = (sum(x[0] for x in eval_hist), sum(x[1] for x in eval_hist) / max(1, sum(x[0] for x in eval_hist))) if fe is not None else (te, rate)
            if drc is not None and fe is None and te >= a.min_best_episodes and (drc.scale, rate) > best_key:
                best_key = (drc.scale, rate); save_ckpt(out, {"best": {"dr_scale": drc.scale, "rate": rate, "it": it, "gate": "training rollouts"}}); best_saved = True
            if g_eps >= min(min_eps, 512 if fe is not None else min_eps) and g_rate >= up and level < max_level:
                level += 1; env.set_curriculum(level); hist = []; eval_hist = []; best_rate = 0.0; print(f"  >>> curriculum -> level {level}", flush=True)
    final_path = os.path.splitext(out)[0] + "_final.pt"
    save_ckpt(final_path, {"final": True})
    if not best_saved: save_ckpt(out, {"final": True})             # no curriculum / never enough episodes: --out is the final policy (unchanged behaviour)
    tel.close()
    print("saved", out, f"(best by (dr_scale, rate): {best_key[0]:.2f}, {best_key[1]:.1%})" if best_saved else "(final)", "and", final_path, f"{steps:,} steps in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""train_gpu_ppo.py - GPU-resident recurrent PPO on the v2 interface (design doc section 8).

* actor sees only observation + masks; the critic is asymmetric (privileged truth) and never exported; value targets are
  symlog-transformed (no PopArt);
* gamma and lambda are given as horizons in SECONDS (--tau-h, --tau-lambda), so 5 Hz and 10 Hz train the same problem;
* the rollout stores the masks; PPO ratio and entropy use the same masked distribution that sampled the action;
* truncated BPTT over --horizon ticks with stored hidden states and --burn-in ticks excluded from the loss;
* optional scripted-tactician prior (--teacher-coef, decaying; --bc-iters behaviour cloning with DAgger mixing) - only
  legal when student and script share the v2 observation (Ablation 1b onwards);
* Monte-Carlo critic pre-training (--critic-pretrain-iters, initialisation only), PLR with a regret proxy, DR curriculum,
  mixed-threat arenas (--mixed-frac), PFSP league with scripted archetypes (--league) and exploiter training (--opponent).
* --resume <out>_resume.pt continues a stopped run (learner, optimiser, counters, curricula, league; see resume.py).  The
  file is written every --save-every-minutes, on SIGTERM / SIGUSR1, after --session-iters iterations and at the end;
* amendment 6 (all off by default): --hidden-size / --blocks (larger GRU, residual pre-norm blocks before the heads),
  --sysid-coef (the GRU state predicts the hidden domain-randomisation values), --mission-values (one critic value head per
  --mix block), --dr-per-mission (each block's dr_scale climbs on its own success), --imitate-student-end (the student's share
  of an imitation block's episodes ramps up over the run) and --imitate-rl-from (from that fraction of the run the imitation
  blocks get the policy gradient too, the student flies all their episodes, and --imitate-rl-teacher anchors them to the script).
* ablation options (all off by default, each independent):
  ground attack     --cas-offaxis, --cas-inside, --cas-eye-lo (training starts, not used by the selection evaluation);
                    --prev-dropout (share of the chosen blocks' episodes in which the previous-choice inputs the student sees
                    are zeroed; the script still sees them); --change-weight (teacher-loss weight of the decisions where the
                    script's target, weapon or steering reference changes)
  actor             --self-attn, --film (mission conditioning, needs --ext), --ln-gru (layer-normalised GRU)
  critic            --value-bins (HL-Gauss distributional value), --priv-ext (the privileged extension as extra inputs)

usage: python train/train_gpu_ppo.py --config train/configs/v2_sead.yaml --out train/checkpoints/run.pt --minutes 20
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from common import load_config, device, discount, ROOT
from iface import (OBS_DIM, BASE_OBS_DIM, MASK_DIM, NB, PRIV_DIM, PRIVX_DIM, AUX_DIM, SCHEMA_HASH, METRIC_NAMES, OWN_DIM, ENT_DIM,
                   N_SLOTS, LEVELS, PREV_INPUTS, A_TGT, A_WPN, A_REF)
from gpu_env import GpuVecEnv
from models.entity_attention import ViperPolicy, Critic, symlog, symexp, save_policy, load_policy, table_kl, widen_for_ext, SYSID_IDX
from plr import PrioritizedLevelReplay
from dr_curriculum import DrCurriculum, MissionDrCurriculum, add_args as add_dr_args
from fresh_eval import FreshEval
from telemetry import JsonlLogger
from fast import Recorded, no_cache_autocast
import resume


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="flat yaml with any of the long option names (underscores)")
    ap.add_argument("--scenario", default="sead")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--arch", default="brain", choices=["brain", "legacy"])
    ap.add_argument("--obs-mode", default="v2", choices=["v2", "legacy"])
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--self-attn", type=int, default=0)
    ap.add_argument("--hidden-size", type=int, default=0, help="GRU width (0 = 128 x width); the C99 runtime allows up to 512")
    ap.add_argument("--blocks", type=int, default=0, help="residual pre-norm MLP blocks between the GRU and the heads (0-4)")
    ap.add_argument("--ext", type=int, default=0, help="brain: also read the observation extension (mission, CAS release geometry); "
                    "with --init, a brain without it is widened with zero weights")
    ap.add_argument("--film", type=int, default=0, help="brain: mission conditioning of the GRU output (needs --ext 1)")
    ap.add_argument("--ln-gru", type=int, default=0, help="brain: layer-normalised GRU")
    ap.add_argument("--value-bins", type=int, default=0, help="> 0: HL-Gauss distributional critic with this many cells of symlog value")
    ap.add_argument("--value-vmax", type=float, default=4.0, help="with --value-bins: the cells cover symlog values in [-vmax, vmax]")
    ap.add_argument("--priv-ext", type=int, default=0, help="the critic also reads the privileged extension (training only)")
    ap.add_argument("--cas-offaxis", type=float, default=0.0, help="ground attack: start headings up to this many degrees off the run-in")
    ap.add_argument("--cas-inside", type=float, default=0.0, help="ground attack: share of starts inside the release distance")
    ap.add_argument("--cas-eye-lo", type=float, default=0.0, help="ground attack: > 0 draws each episode's visual range from this..1 times normal")
    ap.add_argument("--prev-dropout", type=float, default=0.0, help="share of episodes in which the student sees the previous-choice inputs zeroed")
    ap.add_argument("--prev-dropout-inputs", default="steer", choices=sorted(PREV_INPUTS), help="which previous-choice inputs are dropped")
    ap.add_argument("--prev-dropout-blocks", default="cas", help="with --mix: the blocks it applies to (comma separated, or all)")
    ap.add_argument("--change-weight", type=float, default=1.0, help="teacher-loss weight where the script changes target, weapon or reference")
    ap.add_argument("--sysid-coef", type=float, default=0.0, help="> 0: train the GRU to predict the hidden DR values (training-only head)")
    ap.add_argument("--mission-values", type=int, default=0, help="with --mix: one critic value head per mission block")
    ap.add_argument("--dr-per-mission", type=int, default=0, help="with --mix: a separate dr_scale curriculum per block (uses --dr-* settings)")
    ap.add_argument("--dr-force-by", type=float, default=-1.0, help="with --dr-per-mission: fraction of the run by which every block is put at --dr-end")
    ap.add_argument("--imitate-student-end", type=float, default=-1.0, help=">= 0: the student's episode share ramps linearly to this")
    ap.add_argument("--imitate-rl-from", type=float, default=-1.0, help="fraction of the run after which imitation blocks also get the policy gradient")
    ap.add_argument("--imitate-rl-teacher", type=float, default=0.3, help="teacher weight kept on imitation blocks once they get the policy gradient")
    ap.add_argument("--hz", type=int, default=5, choices=[5, 10])
    ap.add_argument("--frame", type=int, default=1, help="0 LIFT, 1 HORIZON_BLEND (Sprint 1 winner)")
    ap.add_argument("--smooth-tau", type=float, default=0.0, help="command smoothing time constant, s (Ablation 1c)")
    ap.add_argument("--commit-head", type=int, default=0, help="Ablation 1d")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--total-steps", type=float, default=0.0, help="agent decisions; 0 = limited by --minutes only")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--tau-h", type=float, default=40.0, help="discount horizon, seconds")
    ap.add_argument("--tau-lambda", type=float, default=5.0, help="GAE horizon, seconds")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--aux-coef", type=float, default=0.05)
    ap.add_argument("--balance-coef", type=float, default=0.005)
    ap.add_argument("--teacher-coef", type=float, default=0.0, help="weight of -log pi(tactician action), decayed linearly")
    ap.add_argument("--teacher-decay-iters", type=int, default=200)
    ap.add_argument("--teacher-floor", default=None, help="with --mix: scenario:weight,... the teacher weight of those blocks never falls below this")
    ap.add_argument("--imitate", default=None, help="with --mix: scenarios,... learnt from the teacher only: no policy gradient there, and the "
                    "teacher keeps flying 1 - --imitate-student of their episodes")
    ap.add_argument("--imitate-student", type=float, default=0.35)
    ap.add_argument("--lr-drops", default=None, help="fraction:multiplier,...  e.g. 0.6:0.4,0.85:0.15 of --total-steps (both learning rates)")
    ap.add_argument("--bc-iters", type=int, default=0, help="leading iterations of behaviour cloning (DAgger mixing)")
    ap.add_argument("--bc-beta-end", type=float, default=0.3, help="share of student actions executed at the end of BC")
    ap.add_argument("--bc-only", type=int, default=0)
    ap.add_argument("--critic-pretrain-iters", type=int, default=0, help="value-only iterations on Monte-Carlo returns before PPO")
    ap.add_argument("--bootstrap-timeouts", type=int, default=1)
    ap.add_argument("--plr", type=int, default=1)
    ap.add_argument("--mixed-frac", type=float, default=0.0, help="share of mixed-threat arena envs (0.2-0.3 from Ablation 2)")
    ap.add_argument("--dr-scale", type=float, default=1.0, help="fixed dr_scale when no curriculum is given")
    ap.add_argument("--dr0-frac", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0, help="Ablation 4: scale of the FCC sensor / track error hooks")
    ap.add_argument("--league", type=int, default=0, help="Ablation 3/4: 40%% self-play, 30%% PFSP history, 30%% scripted archetypes")
    ap.add_argument("--opponent", default=None, help="frozen red checkpoint (trains a main exploiter against it)")
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--mix", default=None, help="multi-mission training, e.g. a2a:0.3,sead:0.2,...  (each at its protocol level; replaces --scenario; "
                    "with --league the self-play / history / archetype opponents fly in the a2a block, which must come first)")
    ap.add_argument("--eval-scenarios", default=None, help="with --mix: scenarios of the selection evaluation (score = mean success over them)")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-envs", type=int, default=512)
    ap.add_argument("--patience", type=int, default=0, help="> 0 (development runs): evaluate only once PPO has started and stop after this "
                    "many evaluations in a row that gain less than --min-gain on the best one")
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--graphs", type=int, default=1, help="record the per-decision network work as a CUDA graph (fast.py)")
    ap.add_argument("--log-jsonl", default=None)
    ap.add_argument("--resume", default=None, help="continue the run saved in this <out>_resume.pt (same options)")
    ap.add_argument("--save-every-minutes", type=float, default=10.0, help="how often the resume file is rewritten (0: only on stop and at the end)")
    ap.add_argument("--session-iters", type=int, default=0, help="> 0: save and stop after this many iterations of this session")
    add_dr_args(ap)
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        cfg = load_config(pre.config)
        known = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - known - {"name"})
        if unknown:
            raise SystemExit(f"unknown keys in {pre.config}: {unknown}")
        ap.set_defaults(**{k: v for k, v in cfg.items() if k in known})
    a = ap.parse_args(argv)
    if a.film and not a.ext:
        raise SystemExit("--film reads the mission from the observation extension: add --ext 1")
    if not 0.0 <= a.prev_dropout <= 1.0 or a.change_weight <= 0.0:
        raise SystemExit("--prev-dropout is a share (0 to 1) and --change-weight must be positive")
    if a.obs_mode == "legacy" and (a.teacher_coef > 0 or a.bc_iters > 0):
        raise SystemExit("script-from-obs gate: the tactician reads the v2 observation; it is not a legal teacher for the legacy observation (1a)")
    return a


def main(argv=None):
    a = parse_args(argv)
    dev = device()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    N, T = a.envs, a.horizon
    dt = 1.0 / a.hz
    gamma, lam = discount(dt, a.tau_h), discount(dt, a.tau_lambda)
    mix = [(s, float(w), LEVELS[s]) for s, w in (part.split(":") for part in a.mix.split(","))] if a.mix else None
    if mix and (a.plr or a.mixed_frac > 0 or (a.league and mix[0][0] != "a2a")):
        raise SystemExit("--mix: set plr 0 and mixed_frac 0, and with --league put the a2a block first")
    saved = None
    if a.resume:
        if a.init:
            raise SystemExit("--resume continues a run, --init starts a new one from a policy: give one of them")
        saved = resume.load(a.resume, SCHEMA_HASH)
        for line in resume.check_args(saved["args"], vars(a)):
            print(f"  --resume: changed since the saved run: {line}", flush=True)
    stop_request = resume.StopRequest()
    # a resumed session flies new episode seeds, not the ones the first session started on
    env_seed = a.seed * 7 + 3 + (saved["it"] * 104729 if saved else 0)
    env = GpuVecEnv(N, a.scenario, a.level, seed=env_seed, obs_mode=a.obs_mode, hz=a.hz, frame=a.frame, mixed_frac=a.mixed_frac, mix=mix)
    env.configure(frame=a.frame, obs_mode=a.obs_mode, commit=bool(a.commit_head), smooth_tau=a.smooth_tau, reward_tau=a.tau_h)
    if a.noise > 0:
        env.set_noise(wind=3.0 * a.noise, mass=0.05 * a.noise, pos_per_km=8.0 * a.noise, vel=6.0 * a.noise, gimbal_drop=0.05 * a.noise,
                      latency=min(2, int(round(2 * a.noise))))
    if a.dr_per_mission and not mix:
        raise SystemExit("--dr-per-mission needs --mix")
    mdr = MissionDrCurriculum.from_args(a, env.blocks) if mix else None
    drc = None if mdr is not None else DrCurriculum.from_args(a)
    if saved:
        if mdr is not None:
            mdr.load_state_dict(saved["mission_curricula"])
        if drc is not None:
            drc.load_state_dict(saved["curriculum"])
    dr = drc.scale if drc is not None else a.dr_scale
    if a.priv_ext:
        env.enable_privx()
    if a.cas_offaxis > 0 or a.cas_inside > 0 or a.cas_eye_lo > 0:      # training starts only: the selection evaluation is unchanged
        env.set_cas_start(a.cas_offaxis, a.cas_inside, a.cas_eye_lo)
    env.set_dr_scale(dr, reset=True)
    env.set_dr_scale_slice(0, int(a.dr0_frac * N), 0.0, reset=True)
    if mdr is not None:
        for (name, _, lo, hi), c in zip(env.blocks, mdr.cur):
            env.set_dr_scale_slice(lo, hi - lo, c.scale, reset=True)
        dr = a.dr_end                                               # the selection evaluation flies at the target randomisation
    mission_env = torch.zeros(N, dtype=torch.long, device=dev)      # each env's --mix block (critic value head)
    for k, (_, _, lo, hi) in enumerate(env.blocks if mix else []):
        mission_env[lo:hi] = k
    heads = len(env.blocks) if (mix and a.mission_values) else 1

    def new_critic(own_dim):
        return Critic(own_dim, heads=heads, bins=a.value_bins, vmax=a.value_vmax, priv_extra=PRIVX_DIM if a.priv_ext else 0).to(dev)

    if saved:
        net = ViperPolicy.from_config(saved["config"]).to(dev)
        net.load_state_dict(saved["model"])
        net.radar_head = saved["radar_head"]
        critic = new_critic(net.own_dim)
        critic.load_state_dict(saved["critic"])
    elif a.init:
        net, ck = load_policy(a.init, dev)
        if a.ext and not net.ext:
            net = widen_for_ext(net)                                # the new inputs start with zero weights
        if a.ln_gru and not net.ln_gru:
            raise SystemExit("--init: a warm start cannot switch to the layer-normalised GRU (it would change what the pilot does)")
        if ((a.blocks and not net.blocks) or (a.sysid_coef > 0 and not net.sysid) or (a.film and net.film is None)
                or (a.self_attn and not net.self_attn)):
            if a.hidden_size and a.hidden_size != net.hidden:
                raise SystemExit("--init: the hidden size of a warm start cannot change")
            cfg = {**net.config(), "blocks": max(a.blocks, net.blocks), "sysid": a.sysid_coef > 0 or net.sysid,
                   "film": bool(a.film) or net.film is not None, "self_attn": bool(a.self_attn) or net.self_attn}
            grown = ViperPolicy.from_config(cfg).to(dev)
            missing, unexpected = grown.load_state_dict(net.state_dict(), strict=False)
            added = ("trunk_blocks.", "sysid_head.", "film.", "sq.", "sk.", "sv.", "so.")
            assert not unexpected and all(k.startswith(added) for k in missing), (missing, unexpected)
            grown.radar_head, grown.commit_head = net.radar_head, net.commit_head
            net = grown                                 # new blocks, conditioning and self-attention all start as the identity
        critic = new_critic(net.own_dim)
        if ck.get("critic") is not None:
            critic.load_from(ck["critic"])
    else:
        net = ViperPolicy(a.arch, a.obs_mode, width=a.width, self_attn=bool(a.self_attn), hidden_size=a.hidden_size or None,
                          blocks=a.blocks, sysid=a.sysid_coef > 0, ext=bool(a.ext), film=bool(a.film), ln_gru=bool(a.ln_gru)).to(dev)
        critic = new_critic(net.own_dim)
    net.commit_head = bool(a.commit_head)
    H = net.hidden
    # The brain's update has fixed shapes, so it is recorded too; the legacy one skips empty entity slots (data-dependent).
    graph_update = bool(a.graphs) and net.arch == "brain" and N % a.minibatches == 0
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": a.lr}, {"params": critic.parameters(), "lr": a.critic_lr}], eps=1e-5, fused=True,
                           capturable=graph_update)
    if saved:
        opt.load_state_dict(saved["optimiser"])
        for group in opt.param_groups:                              # how this session runs the step, not the saved one
            group["fused"], group["capturable"] = True, graph_update
    plr = PrioritizedLevelReplay(8192, 0.5, a.seed + 17, 0.1) if a.plr else None
    if saved and plr is not None:
        plr.load_state_dict(saved["replay"]); plr.rng.bit_generator.state = saved["replay_rng"]
    seen = env.episode_info()[0][:, 0].copy() if plr is not None else None
    eval_mix = a.eval_scenarios.split(",") if mix and a.eval_scenarios else None
    if mix and a.eval_every > 0 and not eval_mix:
        raise SystemExit("--mix needs --eval-scenarios (or --eval-every 0)")
    fe = (FreshEval(eval_mix[0] if eval_mix else a.scenario, a.eval_envs, seed=a.seed + 424242, obs_mode=a.obs_mode, hz=a.hz, frame=a.frame,
                    level=None if eval_mix else a.level, mix=eval_mix) if a.eval_every > 0 else None)
    tel = JsonlLogger(a.log_jsonl, meta={"tool": "train_gpu_ppo", "args": vars(a), "schema": SCHEMA_HASH, "params": sum(p.numel() for p in net.parameters())})
    out = a.out or os.path.join(ROOT, "train", "checkpoints", f"v2_{a.scenario}_{a.arch}_s{a.seed}.pt")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    # ---- opponents -------------------------------------------------------------------------------------------------------
    use_red = bool(a.league or a.opponent)
    if use_red:
        air = env.blocks[0][3] if mix else N                          # envs with an external or archetype red force
        if a.opponent:
            opp, _ = load_policy(a.opponent, dev); opp.eval()
            n_self, n_hist = 0, air
        else:
            opp, _ = ViperPolicy.from_config(net.config()).to(dev), None
            opp.load_state_dict(net.state_dict()); opp.eval()
            n_self, n_hist = int(0.4 * air), int(0.3 * air)        # remaining >= 30 %: scripted archetypes
        if opp.obs_mode != "v2":
            raise SystemExit("red policies fly on their own v2 sensor view")
        ext = torch.zeros(N, dtype=torch.uint8, device=dev); ext[:n_self + n_hist] = 1
        prof = torch.zeros(N, dtype=torch.uint8, device=dev)
        rest = air - n_self - n_hist
        if rest:
            prof[n_self + n_hist:air] = (1 + (torch.arange(rest, device=dev) * 3) // rest).to(torch.uint8)
        env.configure_red(ext, prof)
        h_red_self = net.initial_state(max(1, n_self * 4), dev); h_red_hist = opp.initial_state(max(1, n_hist * 4), dev)
        archive, arch_wins, arch_games, cur_opp = [], [], [], -1
        if saved:
            lg = saved["league"]
            opp.load_state_dict(lg["opponent"])
            archive, arch_wins, arch_games, cur_opp = list(lg["archive"]), list(lg["wins"]), list(lg["games"]), lg["current"]

    # ---- buffers ---------------------------------------------------------------------------------------------------------
    D = env.obs_dim
    obs_b = torch.zeros(T, N, D, device=dev, dtype=torch.float16)
    mask_b = torch.zeros(T, N, MASK_DIM, device=dev, dtype=torch.uint8)
    priv_b = torch.zeros(T, N, PRIV_DIM + (PRIVX_DIM if a.priv_ext else 0), device=dev, dtype=torch.float16)
    aux_b = torch.zeros(T, N, AUX_DIM, device=dev, dtype=torch.float16)
    act_b = torch.zeros(T, N, NB, device=dev, dtype=torch.long)
    teach_b = torch.zeros(T, N, NB, device=dev, dtype=torch.long)
    logp_b, rew_b, val_b, term_b, trunc_b, done_b, dprev_b, tval_b = (torch.zeros(T, N, device=dev) for _ in range(8))
    h = net.initial_state(N, dev)
    dp = torch.ones(N, device=dev)
    steps, it, t0 = 0, 0, time.time()
    last_log = env.log()
    best, succ_hist = -1.0, []
    plateau, flat = 0.0, 0                                          # early stop: last real gain, evaluations since
    n_params = sum(p.numel() for p in net.parameters())
    print(f"PPO v2: {N} envs x {T} ({a.hz} Hz, gamma {gamma:.5f} = {a.tau_h:g} s, lambda {lam:.4f}), {a.arch}/{a.obs_mode} {n_params / 1e3:.0f}k params, "
          f"scenario {a.scenario} level {a.level} dr {dr:g}", flush=True)

    def critic_value(o, p, px):
        return symexp(critic(o, torch.cat([p, px], dim=-1) if a.priv_ext else p, mission_env).float())

    def critic_state():
        """refresh the critic-only state of the current step; returns what priv_b stores"""
        env.privileged()
        if not a.priv_ext:
            return env.priv
        env.privileged_ext()
        return torch.cat([env.priv, env.privx], dim=-1)

    # per-decision network work, recorded once and replayed (fast.py): it reads the env's buffers, h and dp, all fixed tensors
    out_act = torch.zeros(N, NB, dtype=torch.long, device=dev)
    out_logp, out_val, boot_val = (torch.zeros(N, device=dev) for _ in range(3))

    def policy_work():
        with torch.no_grad(), no_cache_autocast():
            core, hn = net.step(env.obs, h * (1.0 - dp).unsqueeze(-1))
            h.copy_(hn.float())
            acts, logp = net.act(core, env.mask)
            out_act.copy_(acts); out_logp.copy_(logp); out_val.copy_(critic_value(env.obs, env.priv, env.privx if a.priv_ext else None))
        net.balance = None

    def boot_work():
        with torch.no_grad(), no_cache_autocast():
            boot_val.copy_(critic_value(env.fobs, env.fpriv, env.fprivx if a.priv_ext else None))

    policy = Recorded(policy_work, state=[h], enabled=a.graphs)
    boot = Recorded(boot_work, enabled=a.graphs)
    red_policies = []                                                # self-play and history opponents, recorded the same way
    if use_red:
        red_o, red_m = env.red_obs()                                 # fixed env buffers, refreshed by every red_obs() call
        red_a = torch.zeros(N, 4, NB, dtype=torch.long, device=dev)
        for (lo, cnt, pol, hred) in ((0, n_self, net, h_red_self), (n_self, n_hist, opp, h_red_hist)):
            if cnt == 0:
                continue

            def red_work(lo=lo, cnt=cnt, pol=pol, hred=hred):
                with torch.no_grad(), no_cache_autocast():
                    cr, hr = pol.step(red_o[lo:lo + cnt].reshape(-1, OBS_DIM), hred * (1.0 - dp[lo:lo + cnt]).repeat_interleave(4).unsqueeze(-1))
                    hred.copy_(hr.float())
                    red_a[lo:lo + cnt] = pol.act(cr, red_m[lo:lo + cnt].reshape(-1, MASK_DIM))[0].view(cnt, 4, NB)
                pol.balance = None
            red_policies.append(Recorded(red_work, state=[hred], enabled=a.graphs))

    # ---- one optimiser step on a minibatch of envs --------------------------------------------------------------------
    ret_b, adv_b = (torch.zeros(T, N, device=dev) for _ in range(2))
    h0_b = torch.zeros(N, H, device=dev)
    teach_env = torch.zeros(N, device=dev)                           # weight of the teacher term, per env
    floors = torch.zeros(N, device=dev)
    if a.teacher_floor:
        if not mix:
            raise SystemExit("--teacher-floor needs --mix")
        for name, w_ in (part.split(":") for part in a.teacher_floor.split(",")):
            block = [b for b in env.blocks if b[0] == name]
            if not block:
                raise SystemExit(f"--teacher-floor: no block {name} in --mix")
            floors[block[0][2]:block[0][3]] = float(w_)
    any_floor = bool((floors > 0).any())
    lr_drops = sorted((float(f), float(m_)) for f, m_ in (part.split(":") for part in a.lr_drops.split(","))) if a.lr_drops else []
    lr_mult = 1.0
    student = torch.zeros(N, dtype=torch.bool, device=dev)           # imitation: envs the student flies for the whole episode
    imit = torch.zeros(N, dtype=torch.bool, device=dev)
    if a.imitate:
        if not mix:
            raise SystemExit("--imitate needs --mix")
        for name in a.imitate.split(","):
            block = [b for b in env.blocks if b[0] == name]
            if not block:
                raise SystemExit(f"--imitate: no block {name} in --mix")
            imit[block[0][2]:block[0][3]] = True
    any_imit = bool(imit.any())
    reinforce = (~imit).float()                                      # 1 where the policy gradient applies
    burn = torch.ones(T, 1, device=dev); burn[:min(a.burn_in, T - 1)] = 0.0
    change_b = torch.ones(T, N, device=dev)                          # --change-weight: teacher-loss weight per decision
    switch_heads = torch.tensor([A_TGT, A_WPN, A_REF], device=dev)
    drop = torch.zeros(N, dtype=torch.bool, device=dev)              # --prev-dropout: episodes flown without those inputs
    droppable = torch.zeros(N, dtype=torch.bool, device=dev)
    drop_lo, drop_hi = PREV_INPUTS[a.prev_dropout_inputs]
    if a.prev_dropout > 0:
        if not mix or a.prev_dropout_blocks == "all":
            droppable[:] = True
        else:
            for name in a.prev_dropout_blocks.split(","):
                block = [b for b in env.blocks if b[0] == name]
                if not block:
                    raise SystemExit(f"--prev-dropout-blocks: no block {name} in --mix")
                droppable[block[0][2]:block[0][3]] = True
    st = {k: torch.zeros((), device=dev) for k in ("vl", "pg", "ent", "kl", "clipfrac", "bc", "aux", "sysid")}
    sysid_idx = torch.tensor(SYSID_IDX, device=dev)
    rl_on = False                                                   # --imitate-rl-from has switched the imitation blocks to RL

    def update_work(mb, value_only, bc_phase, use_teacher):
        B = len(mb)
        w = burn.expand(T, B).reshape(-1)
        wsum = w.sum()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=not graph_update):
            o = obs_b[:, mb].float()
            Hs, E = net.unroll(o, h0_b[mb], dprev_b[:, mb])
            flat = Hs.reshape(T * B, H)
            mk = mask_b[:, mb].reshape(T * B, MASK_DIM)
            each = critic.loss(o, priv_b[:, mb].float(), mission_env[mb].expand(T, B), symlog(ret_b[:, mb])).reshape(-1)
            vl = (w * each).sum() / wsum
            loss = 0.5 * vl
            st["vl"].copy_(vl.detach())
            if not value_only:
                if not bc_phase:
                    logp, ent, _ = net.evaluate((flat, E), mk, act_b[:, mb].reshape(T * B, NB))
                    A = adv_b[:, mb].reshape(-1)
                    wp = w * reinforce[mb].expand(T, B).reshape(-1)                  # imitation-only envs take no policy gradient
                    psum = wp.sum().clamp_min(1.0)
                    A = (A - (A * wp).sum() / psum) / (((A - (A * wp).sum() / psum).square() * wp).sum().div(psum).sqrt() + 1e-6)
                    ratio = (logp - logp_b[:, mb].reshape(-1)).exp()
                    pg = -(wp * torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A)).sum() / psum
                    em = (wp * ent).sum() / psum
                    loss = loss + pg - a.ent_coef * em
                    with torch.no_grad():
                        st["pg"].copy_(pg); st["ent"].copy_(em)
                        st["kl"].copy_((wp * ((ratio - 1) - torch.log(ratio.clamp_min(1e-9)))).sum() / psum)
                        st["clipfrac"].copy_((wp * ((ratio - 1).abs() > a.clip)).sum() / psum)
                if use_teacher:
                    tlp, _, _ = net.evaluate((flat, E), mk, teach_b[:, mb].reshape(T * B, NB))
                    wt = w * change_b[:, mb].reshape(-1)                               # all ones unless --change-weight
                    tsum = wt.sum()
                    bc = -(wt * tlp).sum() / tsum
                    loss = loss - (wt * teach_env[mb].expand(T, B).reshape(-1) * tlp).sum() / tsum
                    st["bc"].copy_(bc.detach())
                aux = net.aux_head(flat).float()
                al = (w.unsqueeze(-1) * (aux - aux_b[:, mb].reshape(T * B, AUX_DIM).float()).square()).sum() / (wsum * AUX_DIM)
                loss = loss + a.aux_coef * al
                st["aux"].copy_(al.detach())
                if net.sysid and a.sysid_coef > 0:                   # online system identification of the hidden DR values
                    sid = net.sysid_head(flat).float()
                    tgt = priv_b[:, mb].reshape(T * B, -1).index_select(-1, sysid_idx).float()
                    sl = (w.unsqueeze(-1) * (sid - tgt).square()).sum() / (wsum * len(SYSID_IDX))
                    loss = loss + a.sysid_coef * sl
                    st["sysid"].copy_(sl.detach())
                if net.balance is not None:
                    loss = loss + a.balance_coef * net.balance
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt.step()
        net.balance = None

    recorded = {}                                                    # variant -> (minibatch index buffer, recorded step)
    # The brain computes occupied entity slots only.  A recorded step needs fixed shapes, so the slot indices go into a
    # buffer of fixed capacity, a quarter above the rollout's average per minibatch; it is re-recorded if that drifts.
    slots = {"capacity": 0, "buffer": None}

    def fit_slot_buffer():
        """after each rollout: (re)size the occupied-slot buffer, dropping recordings made for the old size."""
        mean = float((obs_b[:, :, OWN_DIM:BASE_OBS_DIM:ENT_DIM] > 0.5).sum()) / a.minibatches    # the entity slots' valid flags
        if not 1.08 * mean <= slots["capacity"] <= 1.5 * mean:
            cap = min(T * (N // a.minibatches) * N_SLOTS, (int(1.25 * mean) // 4096 + 1) * 4096)
            if cap != slots["capacity"]:
                recorded.clear()
                slots.update(capacity=cap, buffer=torch.zeros(cap, dtype=torch.long, device=dev))

    def occupied(mb):
        """fill the buffer with this minibatch's occupied slots; False if there are more of them than it holds."""
        valid = (obs_b[:, mb, OWN_DIM:BASE_OBS_DIM:ENT_DIM] > 0.5).reshape(-1)
        found = torch.nonzero(valid).squeeze(1)
        if found.numel() > slots["capacity"]:
            return False
        slots["buffer"].fill_(valid.numel())                         # padding points one past the last slot
        slots["buffer"][:found.numel()] = found
        return True

    def update_step(mb, variant):
        if not graph_update:
            update_work(mb, *variant)
            return
        if not occupied(mb):                                         # unusually crowded minibatch: every slot, unrecorded
            update_work(mb, *variant)
            return
        net.occupied = slots["buffer"]
        if variant not in recorded:                                  # first step of a kind runs plainly (creates optimiser state)
            update_work(mb, *variant)
            idx = mb.clone()
            recorded[variant] = (idx, Recorded(lambda idx=idx, v=variant: update_work(idx, *v), warmup=0))
        else:
            idx, step = recorded[variant]
            idx.copy_(mb)
            step()
        net.occupied = None

    resume_path = os.path.splitext(out)[0] + "_resume.pt"
    if saved:                                                       # counters, schedules and generators as they were
        steps, it = saved["steps"], saved["it"]
        t0 = time.time() - saved["elapsed_s"]                       # --minutes and the schedules count training time over all sessions
        best, succ_hist, plateau, flat = saved["best"], list(saved["succ_hist"]), saved["plateau"], saved["flat"]
        lr_mult, rl_on = saved["lr_mult"], saved["rl_on"]
        if rl_on:
            reinforce.fill_(1.0)
        resume.set_rng_state(saved["rng"])
        print(f"resumed {a.resume}: iteration {it}, {steps:,} decisions, {saved['elapsed_s'] / 60:.1f} min of training so far", flush=True)
        saved = None

    def save_resume():
        resume.save(resume_path, {
            "schema": SCHEMA_HASH, "args": vars(a), "config": net.config(), "model": net.state_dict(), "critic": critic.state_dict(),
            "radar_head": net.radar_head, "optimiser": opt.state_dict(), "it": it, "steps": steps, "elapsed_s": time.time() - t0,
            "best": best, "succ_hist": succ_hist, "plateau": plateau, "flat": flat, "lr_mult": lr_mult, "rl_on": rl_on,
            "curriculum": drc.state_dict() if drc is not None else None,
            "mission_curricula": mdr.state_dict() if mdr is not None else None,
            "replay": plr.state_dict() if plr is not None else None,
            "replay_rng": plr.rng.bit_generator.state if plr is not None else None,
            "league": {"opponent": opp.state_dict(), "archive": archive, "wins": arch_wins, "games": arch_games, "current": cur_opp}
            if use_red else None,
            "rng": resume.rng_state()})

    session_start, session_it, last_save, stopped = time.time(), it, time.time(), None
    while (time.time() - t0) / 60.0 < a.minutes and (a.total_steps <= 0 or steps < a.total_steps):
        bc_phase = it < a.bc_iters or bool(a.bc_only)
        value_only = not bc_phase and it < a.bc_iters + a.critic_pretrain_iters
        need_teacher = bc_phase or any_floor or any_imit or a.teacher_coef * max(0.0, 1.0 - it / max(1, a.teacher_decay_iters)) > 0
        mult = 1.0                                                   # progress = whichever limit is closer: decisions or time
        progress = max(steps / a.total_steps if a.total_steps > 0 else 0.0, (time.time() - t0) / 60.0 / a.minutes)
        for frac, m_ in lr_drops:
            if progress >= frac:
                mult = m_
        if mult != lr_mult:                                          # recorded updates hold the old rate: record again
            lr_mult = mult
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * mult, a.critic_lr * mult
            recorded.clear()
            print(f"  >>> learning rates x {mult:g}", flush=True)
        beta = min(a.bc_beta_end, a.bc_beta_end * it / max(1, a.bc_iters)) if bc_phase else 1.0
        share = a.imitate_student if a.imitate_student_end < 0 else a.imitate_student + (a.imitate_student_end - a.imitate_student) * min(1.0, progress)
        if any_imit and not rl_on and 0 <= a.imitate_rl_from <= progress:
            rl_on = True                                           # the imitation blocks join the policy gradient
            reinforce.fill_(1.0)
            print(f"  >>> imitation blocks now also learn from reward (teacher weight {a.imitate_rl_teacher:g})", flush=True)
        if plr is not None:
            seeds, levels = plr.sample(N, a.level, a.level)
            env.set_episode_samples(seeds, levels)
        h0 = h.clone()
        net.eval(); torch.cuda.synchronize(); t_r = time.time()
        with torch.no_grad():
            for t in range(T):
                if need_teacher:
                    teach_b[t].copy_(env.teacher_actions())          # before any dropout: the script sees every input
                if a.prev_dropout > 0:                               # drawn per episode; the student's view only
                    drop.copy_(torch.where(dp > 0, (torch.rand(N, device=dev) < a.prev_dropout) & droppable, drop))
                    env.obs[:, drop_lo:drop_hi].mul_((~drop).unsqueeze(-1))
                obs_b[t].copy_(env.obs); mask_b[t].copy_(env.mask); dprev_b[t] = dp
                priv_b[t].copy_(critic_state()); aux_b[t].copy_(env.auxiliary())
                policy()
                val_b[t] = out_val; act_b[t] = out_act; logp_b[t] = out_logp
                if bc_phase or (any_imit and not rl_on):  # DAgger: the teacher flies except for a share of whole student episodes
                    flip = beta if bc_phase else share                                                 # (mixing single decisions
                    student = torch.where(dp > 0, torch.rand(N, device=dev) < flip, student)          # broke multi-step weapon runs)
                    flown = student if bc_phase else student | ~imit
                    env.act.copy_(torch.where(flown.unsqueeze(-1), out_act, teach_b[t]).int())
                else:
                    env.act.copy_(out_act.int())
                if use_red:
                    env.red_obs()
                    for red in red_policies:
                        red()
                    env.set_red_actions(red_a.int())
                env.step()
                rew_b[t] = env.rew; term_b[t] = env.term.float(); trunc_b[t] = env.trunc.float()
                if a.bootstrap_timeouts:                          # used only on truncated rows
                    boot()
                    tval_b[t] = boot_val
                dp.copy_(((env.term | env.trunc) > 0).float()); done_b[t] = dp
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o_last = env.obs
                if a.prev_dropout > 0:                               # a copy: the script reads env.obs at the next step
                    o_last = env.obs.clone()
                    o_last[:, drop_lo:drop_hi].mul_((~(drop & (dp <= 0))).unsqueeze(-1))
                critic_state()
                last_val = critic_value(o_last, env.priv, env.privx if a.priv_ext else None)
        torch.cuda.synchronize(); t_roll = time.time() - t_r

        # ---- GAE --------------------------------------------------------------------------------------------------------
        adv = torch.zeros(T, N, device=dev); last = torch.zeros(N, device=dev)
        mc = torch.zeros(T, N, device=dev); ok_mc = torch.zeros(T, N, dtype=torch.bool, device=dev)
        for t in range(T - 1, -1, -1):
            nxt = last_val if t == T - 1 else val_b[t + 1]
            nxt = torch.where(trunc_b[t] > 0, tval_b[t], nxt)
            delta = rew_b[t] + gamma * nxt * (1.0 - term_b[t]) - val_b[t]
            last = delta + gamma * lam * (1.0 - done_b[t]) * last
            adv[t] = last
            cont = done_b[t] <= 0
            g_next = mc[t + 1] if t + 1 < T else torch.zeros(N, device=dev)
            ok_next = ok_mc[t + 1] if t + 1 < T else torch.zeros(N, dtype=torch.bool, device=dev)
            mc[t] = rew_b[t] + torch.where(cont, gamma * g_next, torch.zeros_like(g_next))
            ok_mc[t] = (term_b[t] > 0) | (cont & ok_next)
        if a.change_weight != 1.0 and need_teacher:                  # the script's switches within an episode
            heads_t = teach_b.index_select(-1, switch_heads)
            switched = torch.zeros(T, N, dtype=torch.bool, device=dev)
            switched[1:] = (heads_t[1:] != heads_t[:-1]).any(-1) & (dprev_b[1:] <= 0)
            change_b.copy_(torch.where(switched, a.change_weight, 1.0))
        ret = adv + val_b
        if value_only:
            ret = torch.where(ok_mc, mc, ret)                      # Monte-Carlo targets on complete segments (initialisation only)
        ev = float(1.0 - (ret - val_b).var() / ret.var().clamp_min(1e-8))

        # ---- PLR bookkeeping with the regret proxy (value loss + positive return gap) ----------------------------------
        if plr is not None:
            epi, _ = env.episode_info()
            fin = np.nonzero(epi[:, 0] != seen)[0]
            if len(fin):
                regret = (adv.abs().mean(0) + (ret - val_b).clamp_min(0).mean(0)).cpu().numpy()
                for ei in fin:
                    plr.observe(int(epi[ei, 1]) & 0xFFFFFFFF, int(epi[ei, 2]), bool(epi[ei, 3]), float(regret[ei]))
            seen = epi[:, 0].copy()

        # ---- update -----------------------------------------------------------------------------------------------------
        net.train(); t_u = time.time()
        teach_w = 1.0 if bc_phase else a.teacher_coef * max(0.0, 1.0 - it / max(1, a.teacher_decay_iters))
        teach_env.fill_(teach_w)
        if not bc_phase:
            torch.maximum(teach_env, floors, out=teach_env)
        taught = teach_w > 0 or (any_floor and not bc_phase)
        if any_imit and not bc_phase:
            torch.maximum(teach_env, imit.float() * (a.imitate_rl_teacher if rl_on else 1.0), out=teach_env); taught = True
        ret_b.copy_(ret); adv_b.copy_(adv); h0_b.copy_(h0)
        variant = (value_only, bc_phase, taught)                     # which loss terms exist: one recorded graph per variant
        terms = ["vl"] + ([] if value_only else (["aux"] + (["sysid"] if net.sysid and a.sysid_coef > 0 else []) + (["bc"] if taught else [])
                                                 + ([] if bc_phase else ["pg", "ent", "kl", "clipfrac"])))
        stop = False
        if graph_update:
            fit_slot_buffer()
        for ep in range(a.epochs):
            if stop:
                break
            for mb in torch.randperm(N, device=dev).chunk(a.minibatches):
                update_step(mb, variant)
                if not bc_phase and not value_only and a.target_kl > 0 and float(st["kl"]) > 1.5 * a.target_kl:
                    stop = True
                    break
        stats = {k: float(st[k]) for k in terms}
        torch.cuda.synchronize(); t_upd = time.time() - t_u
        if not all(math.isfinite(v) for v in stats.values()):    # a non-finite observation would otherwise poison the weights silently
            raise SystemExit(f"non-finite loss at iteration {it}: {stats}")
        steps += N * T; it += 1

        # ---- league bookkeeping ----------------------------------------------------------------------------------------
        if use_red and a.league and not a.opponent:
            lo, hi = n_self, n_self + n_hist
            if cur_opp >= 0:
                d = done_b[:, lo:hi] > 0
                won = d & (rew_b[:, lo:hi] > 0.5)
                arch_games[cur_opp] += int(d.sum()); arch_wins[cur_opp] += int(won.sum())
            if it % a.snapshot_every == 0:
                archive.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}); arch_wins.append(0); arch_games.append(0)
                if len(archive) > 48:
                    archive.pop(0); arch_wins.pop(0); arch_games.pop(0); cur_opp = -1
                wr = np.array([(w_ + 1.0) / (g_ + 2.0) for w_, g_ in zip(arch_wins, arch_games)])
                p = (1.0 - wr) ** 2 + 0.02; p /= p.sum()            # PFSP: prefer the opponents we lose to
                cur_opp = int(np.random.choice(len(archive), p=p))
                opp.load_state_dict(archive[cur_opp]); h_red_hist.zero_()

        # ---- logging, curriculum, evaluation, checkpoints ---------------------------------------------------------------
        cur = env.log(); dE, dS = cur[0] - last_log[0], cur[1] - last_log[1]; last_log = cur
        succ_hist = (succ_hist + [(dE, dS)])[-8:]
        rate = sum(s for _, s in succ_hist) / max(1, sum(e for e, _ in succ_hist))
        ev_rate = None
        if drc is not None and fe is None:
            drc.observe(dE, dS)
        if mdr is not None:                                          # per-mission randomisation curriculum
            mdr.observe(env.episode_info()[0])
            for name, lo, cnt, nd in mdr.maybe_advance(it):
                env.set_dr_scale_slice(lo, cnt, nd)
                print(f"  >>> {name} dr_scale -> {nd:.2f}", flush=True)
            if 0 <= a.dr_force_by <= progress:                     # deadline: the gates are measured at full randomisation
                for (name, _, lo, hi), c in zip(env.blocks, mdr.cur):
                    if c.scale < a.dr_end - 1e-9:
                        c.scale = a.dr_end; env.set_dr_scale_slice(lo, hi - lo, c.scale)
                        print(f"  >>> {name} dr_scale -> {c.scale:.2f} (deadline)", flush=True)
        if fe is not None and it % a.eval_every == 0 and (a.patience <= 0 or it > a.bc_iters + a.critic_pretrain_iters):
            at_dr = drc.scale if drc is not None else a.dr_scale
            if eval_mix:
                rates = fe.run_blocks(net, at_dr)
                ev_rate = sum(rates.values()) / len(rates); n, wins = fe.n, int(round(ev_rate * fe.n))
                print(f"  [fresh-seed eval] mean {ev_rate:.1%} (dr {at_dr:g}) | " + " ".join(f"{k} {v:.1%}" for k, v in rates.items()), flush=True)
            else:
                wins, fin, n = fe.run_net(net, at_dr)
                ev_rate = wins / n
                print(f"  [fresh-seed eval] {wins}/{n} = {ev_rate:.1%} (dr {at_dr:g})", flush=True)
            if drc is not None:
                drc.observe(n, wins)
            flat = 0 if ev_rate >= plateau + a.min_gain else flat + 1
            plateau = max(plateau, ev_rate) if flat == 0 else plateau
            save_policy(os.path.splitext(out)[0] + "_last.pt", net, critic, schema=SCHEMA_HASH, steps=steps, it=it, eval_rate=ev_rate, args=vars(a))
            if ev_rate > best:
                best = ev_rate
                save_policy(out, net, critic, schema=SCHEMA_HASH, steps=steps, it=it, eval_rate=ev_rate, args=vars(a))
        if drc is not None:
            nd = drc.maybe_advance(it)
            if nd is not None:
                env.set_dr_scale(nd); env.set_dr_scale_slice(0, int(a.dr0_frac * N), 0.0); best = -1.0
                if plr is not None:
                    plr.decay_for_new_dr()
                print(f"  >>> dr_scale -> {nd:.2f}", flush=True)
        if it % 5 == 0 or it == 1:
            m = env.metrics().cpu().numpy()
            gcas = float(m[:, METRIC_NAMES.index("gcas")].mean()); waste = float(m[:, METRIC_NAMES.index("waste")].mean())
            phase = "BC" if bc_phase else ("critic-init" if value_only else "PPO")
            print(f"it {it:4d} {phase:11s} steps {steps / 1e6:7.2f}M succ {rate:5.1%} (eps {sum(e for e, _ in succ_hist)}) ev {ev:.2f} "
                  + " ".join(f"{k} {v:.3g}" for k, v in stats.items())
                  + f" gcas/ep {gcas:.2f} waste/ep {waste:.2f} roll_s {t_roll:.2f} upd_s {t_upd:.2f} sps {N * T / (t_roll + t_upd) / 1000:.0f}k"
                  + f" [{(time.time() - t0) / 60:.1f} min]", flush=True)
            if tel.f is not None:
                tel.log(it=it, steps=steps, elapsed_s=time.time() - t0, sps=N * T / (t_roll + t_upd), level=a.level, dr_scale=drc.scale if drc else a.dr_scale,
                        succ_rate=rate, ent=stats.get("ent"), kl=stats.get("kl"), aux_loss=stats.get("aux"), lr=a.lr,
                        plr_size=plr.size if plr else None, eval_rate=ev_rate, explained_var=ev, sysid_loss=stats.get("sysid"),
                        mission_dr=mdr.scales() if mdr else None, imitation_student_share=share if any_imit else None, imitation_rl=rl_on)
        if a.patience > 0 and flat >= a.patience:
            print(f"early stop at iteration {it} ({steps / 1e6:.2f}M decisions): {flat} evaluations without a gain of {a.min_gain:.0%}", flush=True)
            break
        if stop_request.reason or (a.session_iters > 0 and it - session_it >= a.session_iters):
            stopped = stop_request.reason or f"--session-iters {a.session_iters}"
            break
        if a.save_every_minutes > 0 and time.time() - last_save >= 60.0 * a.save_every_minutes:
            save_resume(); last_save = time.time()

    save_resume()
    stop_request.restore()
    if stopped:                                                     # not the end of the run: no _final.pt
        tel.close()
        print(f"stopped ({stopped}) at iteration {it}, {steps:,} decisions, after {(time.time() - session_start) / 60:.1f} min this session."
              f"\nto continue: the same options plus --resume {resume_path}", flush=True)
        return resume_path
    final = os.path.splitext(out)[0] + "_final.pt"
    save_policy(final, net, critic, schema=SCHEMA_HASH, steps=steps, it=it, args=vars(a))
    if best < 0:
        save_policy(out, net, critic, schema=SCHEMA_HASH, steps=steps, it=it, args=vars(a))
    tel.close()
    print(f"saved {out} and {final}: {steps:,} decisions in {(time.time() - t0) / 60:.1f} min", flush=True)
    return final


if __name__ == "__main__":
    main()

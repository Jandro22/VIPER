"""train_sam.py - PPO for the ground-defence operator (models/sam_policy.py) on the GPU environment, Stage 6.

Every site of every environment is an agent that decides once a second; the aircraft keep their 5 Hz and are flown by the
scripted tactician, by the shipped neural pilot (frozen), or a mix of the two (one block of envs each).  --scenario strike
(default): ground-attack episodes whose convoy the sites defend; sead: the sites are the target.  A site's reward is the
damage its interceptors do and the aircraft it brings down, minus its own loss, a small cost per interceptor and its share
of the convoy destroyed (core/include/viper_sam.h).  The share is a team result, so a destroyed site keeps receiving it:
its later steps train the critic and the advantages of its earlier decisions, but not the policy.  The first --bc-iters
iterations imitate the scripted doctrine said in the same actions.  The sites use the longer-reach interceptor,
coast-and-reacquire, multi-site handoff, an optical tracker and the sensor physics, with the aircraft's noise jammers on in
a share of the envs.

Writes <out> (checkpoint), <out stem>.bin (the C99 file, float16) and <out stem>_resume.pt.  SIGTERM / SIGUSR1 save and
stop; --resume continues (new episodes, cleared memory).
usage: python train/train_sam.py --config train/configs/sam_ew.yaml [--seed 0] [--out sam_ew.pt] [--resume file]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, discount, ROOT  # noqa: E402
from iface import (NB as PILOT_NB, SAM_SCHEMA_HASH, SAM_AGENTS, SAM_OBS_DIM, SAM_MASK_DIM, SAM_ACT_BINS, SAM_O_ALIVE,  # noqa: E402
                   METRIC_NAMES)
from gpu_env import GpuVecEnv  # noqa: E402
from models.entity_attention import load_policy, symlog, symexp  # noqa: E402
from models.sam_policy import SamPolicy, SamCritic, save_sam, load_sam  # noqa: E402
from export_c99 import export  # noqa: E402
import resume  # noqa: E402

NB = len(SAM_ACT_BINS)
O_RADAR_OFF, O_MISSILES = 0, 4                      # ownship inputs: radar-off flag, interceptors left / 8
SUB = 5                                             # simulator steps (5 Hz) per operator decision (1 Hz)
CONVOY = 4.0                                        # armoured vehicles in a ground-attack convoy (viper_scenarios.c)
# options that fix the shape or meaning of a saved run: --resume must repeat them
FIXED = ("hidden", "blocks", "self_attn", "ln_gru", "envs", "horizon", "scenario", "level", "def_sites", "harms", "optics_km",
         "blue", "blue_neural_frac", "blue_brain", "doctrine", "rf", "jam_w", "jam_frac", "tau_h", "seed")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="flat yaml with any of the long option names (underscores)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sam_ew.pt")
    ap.add_argument("--init", default=None, help="start from this operator checkpoint's weights")
    ap.add_argument("--resume", default=None, help="continue the run saved in this <out stem>_resume.pt (same options)")
    ap.add_argument("--log-jsonl", default=None)
    # network
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--self-attn", type=int, default=0)
    ap.add_argument("--ln-gru", type=int, default=0)
    # simulator and opponents
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--scenario", choices=("strike", "sead"), default="strike")
    ap.add_argument("--level", type=int, default=4, help="curriculum level of the scenario")
    ap.add_argument("--def-sites", type=int, default=3, help="strike: most sites around the convoy")
    ap.add_argument("--harms", type=int, default=2, help="strike: anti-radiation missiles each bomber also carries")
    ap.add_argument("--optics-km", type=float, default=20.0, help="range of the sites' optical tracker (0: none)")
    ap.add_argument("--blue", choices=("scripted", "neural", "mix"), default="mix", help="who flies the attacking aircraft")
    ap.add_argument("--blue-neural-frac", type=float, default=0.5, help="--blue mix: share of envs with the neural pilot")
    ap.add_argument("--blue-brain", default="train/checkpoints/final/viper_pilot.pt")
    ap.add_argument("--doctrine", type=int, default=14, help="VIPER_SAM_* bits: 2 coast, 4 handoff, 8 longer reach")
    ap.add_argument("--rf", type=int, default=15, help="VIPER_RF_* bits (0 the original sensors)")
    ap.add_argument("--jam-w", type=float, default=1000.0, help="aircraft noise-jammer power, W, in the jamming envs")
    ap.add_argument("--jam-frac", type=float, default=0.5, help="share of envs whose aircraft jam")
    # learning
    ap.add_argument("--horizon", type=int, default=64, help="operator decisions (seconds) per iteration")
    ap.add_argument("--iters", type=int, default=0, help="> 0: stop after this many iterations in total")
    ap.add_argument("--total-decisions", type=float, default=0.0, help="> 0: stop after this many living-site decisions in total")
    ap.add_argument("--minutes", type=float, default=0.0, help="> 0: stop after this much training time in total")
    ap.add_argument("--session-iters", type=int, default=0, help="> 0: save and stop after this many iterations of this session")
    ap.add_argument("--save-every-minutes", type=float, default=10.0)
    ap.add_argument("--bc-iters", type=int, default=40, help="leading iterations that imitate the scripted doctrine")
    ap.add_argument("--bc-beta-end", type=float, default=0.5, help="share of the student's own actions executed at the end of imitation")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic-lr", type=float, default=6e-4)
    ap.add_argument("--tau-h", type=float, default=120.0, help="discount horizon, seconds")
    ap.add_argument("--tau-lambda", type=float, default=20.0, help="GAE horizon, seconds")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        cfg = load_config(pre.config)
        known = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - known - {"name"})
        if unknown:
            raise SystemExit(f"unknown keys in {pre.config}: {unknown}")
        ap.set_defaults(**{k: v for k, v in cfg.items() if k in known})
    a = ap.parse_args(argv)
    if not (a.iters or a.total_decisions or a.minutes or a.session_iters):
        raise SystemExit("give a limit: --iters, --total-decisions, --minutes or --session-iters")
    return a


class BluePilots:
    """the attacking aircraft: the scripted tactician, with the frozen neural pilot (greedy) on the first `neural` envs"""

    def __init__(self, env, a):
        share = {"scripted": 0.0, "neural": 1.0, "mix": a.blue_neural_frac}[a.blue]
        self.env, self.n = env, int(round(share * env.n))
        if self.n:
            path = a.blue_brain if os.path.isabs(a.blue_brain) else os.path.join(ROOT, a.blue_brain)
            self.net = load_policy(path, "cuda")[0].eval()
            self.h = self.net.initial_state(self.n, "cuda")

    @torch.no_grad()
    def step(self):
        act = self.env.teacher_actions().clone()
        if self.n:
            core, self.h = self.net.step(self.env.obs_full[:self.n], self.h)
            act[:self.n] = self.net.act(core, self.env.mask[:self.n], deterministic=True)[0].to(act.dtype)
        self.env.act.copy_(act)
        self.env.step()
        ended = (self.env.term | self.env.trunc) > 0
        if self.n:
            self.h *= (~ended[:self.n]).unsqueeze(-1).float()
        return ended


# ---- who learns from which step.  A site slot is a MEMBER of an episode from the moment it is first seen alive until the
# episode ends; its decisions are VALID while it lives.  A lost site takes no further decisions, so those steps train no
# policy; its share of the convoy still arrives, so they stay in the returns and train the critic.  (Ending a site's returns
# at its destruction instead would let a lone site escape up to 3 of convoy penalty by dying, which costs it 1.)
def site_returns(rew, value, last_value, over, gamma, lam):
    """generalised advantage estimation per site slot in reward units: rew, value, over [T,N,S] (over: the episode ended
    at this step), last_value [N,S] -> advantages [T,N,S].  A site's own destruction does not end its returns."""
    adv = torch.zeros_like(rew)
    g = torch.zeros_like(last_value)
    nxt = last_value
    for t in range(rew.shape[0] - 1, -1, -1):
        keep = 1.0 - over[t]
        g = rew[t] + gamma * nxt * keep - value[t] + gamma * lam * keep * g
        adv[t] = g
        nxt = value[t]
    return adv


def policy_loss(logp, old_logp, adv, valid, clip):
    """clipped PPO loss over the decisions of living sites (valid 1.0, else 0)"""
    ratio = torch.exp(logp - old_logp)
    return -(valid * torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)).sum() / valid.sum().clamp_min(1.0)


def value_loss(value, target, member):
    """squared error over every step of a site of the episode, living or not"""
    return (member * (value - target).square()).sum() / member.sum().clamp_min(1.0)


def episode_tally(env, ended, tally):
    """add the metrics of the episodes that just finished (the aircraft's side of the story)"""
    if not bool(ended.any()):
        return
    m = env.metrics()[ended]
    col = lambda k: m[:, METRIC_NAMES.index(k)]
    # share of the convoy destroyed (the armor_kills metric also counts the two flak units, see eval_sam.py)
    asset = torch.where(col("armor_total") > 0, 1.0 - (col("armor_total") - col("armor_kills")) / CONVOY, 0.0)
    tally += torch.stack([torch.tensor(float(m.shape[0]), device=m.device), (col("blue_lost") > 0).float().sum(),
                          col("sam_kills").sum(), col("sam_total").sum(), (col("success") > 0).float().sum(), asset.sum()])


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    N, T, S = a.envs, a.horizon, SAM_AGENTS
    gamma, lam = discount(1.0, a.tau_h), discount(1.0, a.tau_lambda)
    stem = os.path.splitext(a.out)[0]
    saved = None
    if a.resume:
        if a.init:
            raise SystemExit("--resume continues a run, --init starts a new one from weights: give one of them")
        saved = resume.load(a.resume, SAM_SCHEMA_HASH)
        differ = [k for k in FIXED if saved["args"].get(k) != vars(a).get(k)]
        if differ:
            raise SystemExit("--resume: these options differ from the saved run and cannot change: "
                             + ", ".join(f"{k} {saved['args'].get(k)!r} -> {vars(a).get(k)!r}" for k in differ))
    stop_request = resume.StopRequest()

    strike = a.scenario == "strike"
    env = GpuVecEnv(N, "cas" if strike else "sead", a.level, seed=a.seed * 11 + 5 + (saved["it"] * 104729 if saved else 0))
    env.set_sam_doctrine(a.doctrine)
    env.set_sam_setup(a.def_sites if strike else 0, a.harms if strike else 0, 1000.0 * a.optics_km)     # from the reset below
    if a.rf:
        # the jamming envs are spread over both blue-pilot blocks: every other block of 8 envs, by --jam-frac
        env.set_rf(a.rf)
        period = 64
        on = int(round(a.jam_frac * period))
        for lo in range(0, N, period):
            env.set_rf(a.rf, jam_blue_w=a.jam_w, start=lo, count=min(on, N - lo))
    env.set_sam_external(True)
    env.enable_privx()
    env.set_dr_scale(1.0, reset=True)
    blue = BluePilots(env, a)

    if saved:
        net = SamPolicy(**saved["config"]).to(dev); net.load_state_dict(saved["model"])
    elif a.init:
        net = load_sam(a.init, dev)[0]
    else:
        net = SamPolicy(hidden_size=a.hidden, blocks=a.blocks, self_attn=bool(a.self_attn), ln_gru=bool(a.ln_gru)).to(dev)
    critic = SamCritic().to(dev)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": a.lr}, {"params": critic.parameters(), "lr": a.critic_lr}], eps=1e-5)
    it, decisions, minutes = 0, 0.0, 0.0
    if saved:
        critic.load_state_dict(saved["critic"]); opt.load_state_dict(saved["optimizer"])
        resume.set_rng_state(saved["rng"])
        it, decisions, minutes = saved["it"], saved["decisions"], saved["minutes"]
        print(f"resumed at iteration {it}, {decisions / 1e6:.2f} M site decisions, {minutes:.1f} min", flush=True)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"operator {n_params:,} weights; {N} {a.scenario} envs x {S} site slots; blue: {a.blue} ({blue.n} envs neural); "
          f"doctrine {a.doctrine}, rf {a.rf}, jammers in {a.jam_frac:.0%}", flush=True)

    site_id = torch.eye(S, device=dev).expand(N, S, S)
    o_buf = torch.zeros(T, N, S, SAM_OBS_DIM, device=dev, dtype=torch.float16)
    m_buf = torch.zeros(T, N, S, SAM_MASK_DIM, device=dev, dtype=torch.uint8)
    p_buf = torch.zeros(T, N, env.priv.shape[1] + env.privx.shape[1], device=dev, dtype=torch.float16)
    act_buf = torch.zeros(T, N, S, NB, device=dev, dtype=torch.long)
    teach_buf = torch.zeros_like(act_buf)
    logp_buf, val_buf, rew_buf, off_buf = (torch.zeros(T, N, S, device=dev) for _ in range(4))
    done_prev = torch.zeros(T, N, S, device=dev)
    done_buf = torch.zeros(T, N, S, device=dev)
    valid = torch.zeros(T, N, S, device=dev, dtype=torch.bool)       # a living site decides: trains the policy
    member = torch.zeros_like(valid)                                 # a site of this episode, living or not: trains the critic
    present = torch.zeros(N, S, device=dev, dtype=torch.bool)
    h = net.initial_state(N * S, dev)
    prev_done = torch.zeros(N, S, device=dev)

    def values(obs, priv):
        """critic on obs [N,S,obs], priv [N,P]"""
        return critic(obs, priv.unsqueeze(1).expand(-1, S, -1), site_id)

    def observe():
        obs, mask = env.sam_obs()
        env.privileged(); env.privileged_ext()
        return obs, mask, torch.cat([env.priv, env.privx], dim=-1)

    def save_all(tag):
        save_sam(a.out, net, critic, args=vars(a), it=it, decisions=decisions)
        export(net, stem + ".bin", fp16=True)
        resume.save(stem + "_resume.pt", {"schema": SAM_SCHEMA_HASH, "args": vars(a), "config": net.config(), "model": net.state_dict(),
                                          "critic": critic.state_dict(), "optimizer": opt.state_dict(), "rng": resume.rng_state(),
                                          "it": it, "decisions": decisions, "minutes": minutes})
        print(f"  saved {a.out}, {stem}.bin and {stem}_resume.pt ({tag})", flush=True)

    env.sam_rewards()                                              # drop anything from the set-up resets
    session, last_save = 0, time.time()
    while True:
        t0 = time.time()
        bc = it < a.bc_iters
        student = a.bc_beta_end * it / max(1, a.bc_iters - 1) if bc else 1.0
        tally = torch.zeros(6, device=dev)
        launches = torch.zeros((), device=dev)
        h0 = h.clone()
        with torch.no_grad():
            obs, mask, priv = observe()
            for t in range(T):
                o, m = obs.half().float(), mask.clone()            # decide on exactly what the update will see
                alive = o[..., SAM_O_ALIVE] > 0.5
                present |= alive
                o_buf[t], m_buf[t], p_buf[t], valid[t], member[t], done_prev[t] = o, m, priv, alive, present, prev_done
                h = h * (1.0 - prev_done.reshape(-1, 1))
                core, h = net.step(o.reshape(N * S, -1), h)
                act, _ = net.act(core, m.reshape(N * S, -1))
                act = act.reshape(N, S, NB)
                teach = env.sam_teacher().long().clone()
                if bc:                                             # DAgger: mostly the doctrine's actions at first
                    use_teacher = torch.rand(N, S, device=dev) >= student
                    act = torch.where(use_teacher.unsqueeze(-1), teach, act)
                val_buf[t] = values(o, p_buf[t].float())
                logp_buf[t] = net.evaluate(core, m.reshape(N * S, -1), act.reshape(N * S, NB))[0].reshape(N, S)
                act_buf[t], teach_buf[t] = act, teach
                env.set_sam_actions(act.to(torch.int32))
                ended = torch.zeros(N, dtype=torch.bool, device=dev)
                for _ in range(SUB):
                    e = blue.step()
                    episode_tally(env, e, tally)
                    ended |= e
                rew_buf[t] = env.sam_rewards()
                obs, mask, priv = observe()
                alive_next = obs[..., SAM_O_ALIVE] > 0.5
                off_buf[t] = (alive_next & (obs[..., O_RADAR_OFF] > 0.5)).float()      # silent at the end of the second
                over = ended.unsqueeze(1).expand(-1, S)
                done_buf[t] = over.float()                 # the episode ends a site's returns, its own destruction does not
                prev_done = over.float()                   # memory restarts with a new episode
                present &= ~over
                fired = alive & alive_next & ~over & (obs[..., O_MISSILES] < o[..., O_MISSILES] - 0.06)
                launches += fired.sum()
            last_val = values(obs, priv)
            # returns in reward units (the critic predicts symlog values)
            v = symexp(val_buf)
            adv = site_returns(rew_buf, v, symexp(last_val), done_buf, gamma, lam)
            ret = adv + v
        weight = valid.float()
        n_valid = weight.sum().clamp_min(1.0)
        mean_adv = (adv * weight).sum() / n_valid
        std_adv = torch.sqrt(((adv - mean_adv).square() * weight).sum() / n_valid)
        adv_n = (adv - mean_adv) / (std_adv + 1e-5)

        # whole sequences (env, site) that hold at least one decision of a site of its episode
        cols = torch.nonzero(member.any(0).reshape(-1)).squeeze(1)
        stats = torch.zeros(4, device=dev)
        n_updates = 0
        flat = lambda x: x.reshape(T, N * S, *x.shape[3:])
        o_f, m_f, a_f, tch_f = flat(o_buf), flat(m_buf), flat(act_buf), flat(teach_buf)
        w_f, d_f, mem_f = flat(weight), flat(done_prev), flat(member.float())
        site_f = torch.arange(N * S, device=dev) % S
        for _ in range(a.epochs):
            perm = cols[torch.randperm(cols.numel(), device=dev)]
            for idx in perm.chunk(a.minibatches):
                if not idx.numel():
                    continue
                B = idx.numel()
                ob = o_f[:, idx].float()
                H, E = net.unroll(ob, h0[idx], d_f[:, idx])
                core = (H.reshape(T * B, -1), E)
                mk = m_f[:, idx].reshape(T * B, -1)
                w = w_f[:, idx].reshape(-1)
                ws = w.sum().clamp_min(1.0)
                if bc:
                    logp = net.evaluate(core, mk, tch_f[:, idx].reshape(T * B, NB))[0]
                    pg = -(logp * w).sum() / ws
                    ent = torch.zeros((), device=dev); kl = pg.detach()
                    loss_pi = pg
                else:
                    logp, entropy = net.evaluate(core, mk, a_f[:, idx].reshape(T * B, NB))
                    old = logp_buf.reshape(T, N * S)[:, idx].reshape(-1)
                    A = adv_n.reshape(T, N * S)[:, idx].reshape(-1)
                    ratio = torch.exp(logp - old)
                    pg = policy_loss(logp, old, A, w, a.clip)
                    ent = (entropy * w).sum() / ws
                    kl = (w * ((ratio - 1) - torch.log(ratio.clamp_min(1e-9)))).sum().detach() / ws
                    loss_pi = pg - a.ent_coef * ent
                env_of = idx // S
                priv_b = p_buf[:, env_of].float()
                value = critic(ob, priv_b, torch.eye(S, device=dev)[site_f[idx]].expand(T, B, S)).reshape(-1)
                target = symlog(ret.reshape(T, N * S)[:, idx].reshape(-1))
                vloss = value_loss(value, target, mem_f[:, idx].reshape(-1))
                loss = loss_pi + a.vf_coef * vloss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad_norm)
                opt.step()
                stats += torch.stack([pg.detach(), vloss.detach(), ent.detach(), kl])
                n_updates += 1
        torch.cuda.synchronize()
        it += 1; session += 1
        decisions += float(n_valid)
        dt = time.time() - t0
        minutes += dt / 60.0
        agree = ((act_buf == teach_buf).all(-1) & valid).sum().float() / n_valid
        pg, vloss, ent, kl = (stats / max(1, n_updates)).tolist()
        ep, lost, kills, sites, ok, asset = tally.tolist()
        row = {"it": it, "phase": "bc" if bc else "ppo", "decisions": decisions, "minutes": minutes, "sps": float(n_valid) / dt,
               # every reward that reaches a site of the episode, per living decision
               "rew_per_decision": float((rew_buf * member).sum() / n_valid), "launch_rate": float(launches) / float(n_valid),
               "asset_destroyed": asset / max(1.0, ep),
               "radar_on": 1.0 - float((off_buf * weight).sum() / n_valid),
               "pg": pg, "vloss": vloss, "entropy": ent, "kl": kl, "agree_teacher": float(agree), "episodes": ep,
               "blue_lost_rate": lost / max(1.0, ep), "sites_lost_share": kills / max(1.0, sites), "blue_success": ok / max(1.0, ep)}
        print(f"it {it:5d} {row['phase']} {decisions / 1e6:8.3f} M  {row['sps']:7.0f}/s  rew {row['rew_per_decision']:+.4f}  "
              f"asset {row['asset_destroyed']:.3f}  blue lost {row['blue_lost_rate']:.3f}  sites lost {row['sites_lost_share']:.3f}  "
              f"radar on {row['radar_on']:.2f}  "
              f"launch {row['launch_rate']:.4f}  "
              f"agree {row['agree_teacher']:.3f}  pg {pg:+.4f} v {vloss:.4f} ent {ent:.3f} kl {kl:.4f}  ep {int(ep)}", flush=True)
        if a.log_jsonl:
            with open(a.log_jsonl, "a") as f:
                f.write(json.dumps(row) + "\n")
        if not np.isfinite([pg, vloss, ent, kl]).all():
            raise SystemExit("non-finite loss: stopping without overwriting the saved files")
        done_run = (a.iters and it >= a.iters) or (a.total_decisions and decisions >= a.total_decisions) or (a.minutes and minutes >= a.minutes)
        if done_run:
            save_all("finished"); break
        if stop_request.reason or (a.session_iters and session >= a.session_iters):
            save_all(stop_request.reason or "session limit"); break
        if a.save_every_minutes and time.time() - last_save >= 60.0 * a.save_every_minutes:
            save_all("periodic"); last_save = time.time()
    stop_request.restore()


if __name__ == "__main__":
    main()

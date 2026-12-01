"""train_helo.py - PPO for the anti-armour helicopter pilot (models/helo_policy.py) on the GPU mission.

One decision every 0.2 s per environment.  The first --bc-iters iterations imitate the scripted nap-of-the-earth pop-up
attack (optional: --bc-iters 0 starts from scratch), executing a growing share of the student's own actions (DAgger); PPO
follows.  The critic also sees the true state of the air defence.  Both ends of an episode (destroyed, out of missiles,
out of time: the observation carries the clock) end its returns.  --levels mixes defence levels, one equal block of
environments each.

Writes <out> (checkpoint), <out stem>.bin (the C99 file, float16) and <out stem>_resume.pt.  SIGTERM / SIGUSR1 save and
stop; --resume continues (new episodes, cleared memory).
usage: python train/train_helo.py --config train/configs/helo.yaml [--seed 0] [--out helo.pt] [--resume file]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, discount  # noqa: E402
from iface import HELO_SCHEMA_HASH, HELO_OBS_DIM, HELO_MASK_DIM, HELO_ACT_BINS  # noqa: E402
from gpu_helo import HeloGpuEnv, RESULTS  # noqa: E402
from models.entity_attention import symlog, symexp  # noqa: E402
from models.helo_policy import HeloPolicy, HeloCritic, HELO_PRIV_DIM, save_helo, load_helo  # noqa: E402
from export_c99 import export  # noqa: E402
import resume  # noqa: E402

NB = len(HELO_ACT_BINS)
DECISION_S = 0.2
POPUP = 2                                            # viper_helo_env.h HELO_SCRIPT_POPUP
END_SHOT, END_CRASH = 1, 2
# options that fix the shape or meaning of a saved run: --resume must repeat them
FIXED = ("hidden", "blocks", "self_attn", "ln_gru", "envs", "horizon", "levels", "island", "tau_h", "seed")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="flat yaml with any of the long option names (underscores)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="helo.pt")
    ap.add_argument("--init", default=None, help="start from this pilot checkpoint's weights")
    ap.add_argument("--resume", default=None, help="continue the run saved in this <out stem>_resume.pt (same options)")
    ap.add_argument("--log-jsonl", default=None)
    # network
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--self-attn", type=int, default=0)
    ap.add_argument("--ln-gru", type=int, default=1)
    # mission
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--levels", default="2", help="air-defence levels 0..3, comma separated: one block of envs each")
    ap.add_argument("--island", type=int, default=1, help="1 the Isle of Man, 0 flat ground")
    # learning
    ap.add_argument("--horizon", type=int, default=128, help="decisions (0.2 s) per iteration")
    ap.add_argument("--iters", type=int, default=0, help="> 0: stop after this many iterations in total")
    ap.add_argument("--total-decisions", type=float, default=0.0, help="> 0: stop after this many decisions in total")
    ap.add_argument("--minutes", type=float, default=0.0, help="> 0: stop after this much training time in total")
    ap.add_argument("--session-iters", type=int, default=0, help="> 0: save and stop after this many iterations of this session")
    ap.add_argument("--save-every-minutes", type=float, default=10.0)
    ap.add_argument("--bc-iters", type=int, default=40, help="leading iterations that imitate the scripted pop-up attack")
    ap.add_argument("--bc-beta-end", type=float, default=0.5, help="share of the student's own actions executed at the end of imitation")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic-lr", type=float, default=6e-4)
    ap.add_argument("--tau-h", type=float, default=90.0, help="discount horizon, seconds")
    ap.add_argument("--tau-lambda", type=float, default=10.0, help="GAE horizon, seconds")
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
    a.levels = str(a.levels)
    if not (a.iters or a.total_decisions or a.minutes or a.session_iters):
        raise SystemExit("give a limit: --iters, --total-decisions, --minutes or --session-iters")
    return a


class Mission:
    """the environments of every defence level, side by side behind one set of tensors"""

    def __init__(self, n, levels, island, seed):
        each = n // len(levels)
        self.blocks = [HeloGpuEnv(each + (n - each * len(levels) if k == 0 else 0), level, bool(island), seed + 1000003 * k)
                       for k, level in enumerate(levels)]
        self.n = sum(b.n for b in self.blocks)

    def read(self):
        """-> obs, mask, privileged of every env (copies)"""
        return (torch.cat([b.obs for b in self.blocks]), torch.cat([b.mask for b in self.blocks]),
                torch.cat([b.privileged() for b in self.blocks]))

    def teacher(self):
        return torch.cat([b.script(POPUP) for b in self.blocks])

    def step(self, act):
        """act [n, heads] -> reward, ended"""
        lo = 0
        for b in self.blocks:
            b.act.copy_(act[lo:lo + b.n]); lo += b.n
            b.step()
        return torch.cat([b.rew for b in self.blocks]), torch.cat([(b.term | b.trunc) > 0 for b in self.blocks])

    def results(self):
        pairs = [b.results() for b in self.blocks]
        return torch.cat([r for r, _ in pairs]), torch.cat([n for _, n in pairs])


def returns(rew, value, last_value, over, gamma, lam):
    """generalised advantage estimation: rew, value, over [T,N] (over: the episode ended at this step), last_value [N]"""
    adv = torch.zeros_like(rew)
    g = torch.zeros_like(last_value)
    nxt = last_value
    for t in range(rew.shape[0] - 1, -1, -1):
        keep = 1.0 - over[t]
        g = rew[t] + gamma * nxt * keep - value[t] + gamma * lam * keep * g
        adv[t] = g
        nxt = value[t]
    return adv


def tally(results):
    """sums over the finished episodes in results [K, 11] (RESULTS order)"""
    col = lambda k: results[:, RESULTS.index(k)]
    one = torch.ones(results.shape[0], device=results.device)
    return torch.stack([one.sum(), col("ret").sum(), col("armour").sum(), col("success").sum(), (col("end") == END_SHOT).float().sum(),
                        (col("end") == END_CRASH).float().sum(), col("fired").sum(), col("teams").sum(), col("exposed_s").sum(),
                        col("time_s").sum()])


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    T = a.horizon
    gamma, lam = discount(DECISION_S, a.tau_h), discount(DECISION_S, a.tau_lambda)
    stem = os.path.splitext(a.out)[0]
    saved = None
    if a.resume:
        if a.init:
            raise SystemExit("--resume continues a run, --init starts a new one from weights: give one of them")
        saved = resume.load(a.resume, HELO_SCHEMA_HASH)
        differ = [k for k in FIXED if saved["args"].get(k) != vars(a).get(k)]
        if differ:
            raise SystemExit("--resume: these options differ from the saved run and cannot change: "
                             + ", ".join(f"{k} {saved['args'].get(k)!r} -> {vars(a).get(k)!r}" for k in differ))
    stop_request = resume.StopRequest()

    levels = [int(x) for x in a.levels.split(",")]
    env = Mission(a.envs, levels, a.island, a.seed * 11 + 5 + (saved["it"] * 104729 if saved else 0))
    N = env.n
    if saved:
        net = HeloPolicy(**saved["config"]).to(dev); net.load_state_dict(saved["model"])
    elif a.init:
        net = load_helo(a.init, dev)[0]
    else:
        net = HeloPolicy(hidden_size=a.hidden, blocks=a.blocks, self_attn=bool(a.self_attn), ln_gru=bool(a.ln_gru)).to(dev)
    critic = HeloCritic().to(dev)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": a.lr}, {"params": critic.parameters(), "lr": a.critic_lr}], eps=1e-5)
    it, decisions, minutes = 0, 0.0, 0.0
    if saved:
        critic.load_state_dict(saved["critic"]); opt.load_state_dict(saved["optimizer"])
        resume.set_rng_state(saved["rng"])
        it, decisions, minutes = saved["it"], saved["decisions"], saved["minutes"]
        print(f"resumed at iteration {it}, {decisions / 1e6:.2f} M decisions, {minutes:.1f} min", flush=True)
    print(f"pilot {sum(p.numel() for p in net.parameters()):,} weights; {N} envs, defence levels {levels}, "
          f"{'Isle of Man' if a.island else 'flat ground'}", flush=True)

    o_buf = torch.zeros(T, N, HELO_OBS_DIM, device=dev, dtype=torch.float16)
    m_buf = torch.zeros(T, N, HELO_MASK_DIM, device=dev, dtype=torch.uint8)
    p_buf = torch.zeros(T, N, HELO_PRIV_DIM, device=dev, dtype=torch.float16)
    act_buf = torch.zeros(T, N, NB, device=dev, dtype=torch.long)
    teach_buf = torch.zeros_like(act_buf)
    logp_buf, val_buf, rew_buf, done_prev, done_buf = (torch.zeros(T, N, device=dev) for _ in range(5))
    h = net.initial_state(N, dev)
    prev_done = torch.zeros(N, device=dev)
    _, seen = env.results()
    seen = seen.clone()

    def save_all(tag):
        save_helo(a.out, net, critic, args=vars(a), it=it, decisions=decisions)
        export(net, stem + ".bin", fp16=True)
        resume.save(stem + "_resume.pt", {"schema": HELO_SCHEMA_HASH, "args": vars(a), "config": net.config(),
                                          "model": net.state_dict(), "critic": critic.state_dict(), "optimizer": opt.state_dict(),
                                          "rng": resume.rng_state(), "it": it, "decisions": decisions, "minutes": minutes})
        print(f"  saved {a.out}, {stem}.bin and {stem}_resume.pt ({tag})", flush=True)

    session, last_save = 0, time.time()
    while True:
        t0 = time.time()
        bc = it < a.bc_iters
        student = a.bc_beta_end * it / max(1, a.bc_iters - 1) if bc else 1.0
        total = torch.zeros(10, device=dev)
        h0 = h.clone()
        with torch.no_grad():
            obs, mask, priv = env.read()
            for t in range(T):
                o, m = obs.half().float(), mask                  # decide on exactly what the update will see
                o_buf[t], m_buf[t], p_buf[t], done_prev[t] = o, m, priv, prev_done
                h = h * (1.0 - prev_done.unsqueeze(-1))
                core, h = net.step(o, h)
                act, _ = net.act(core, m)
                if bc:                                           # DAgger: mostly the script's actions at first
                    teach = env.teacher().long()
                    teach_buf[t] = teach
                    act = torch.where((torch.rand(N, device=dev) >= student).unsqueeze(-1), teach, act)
                val_buf[t] = critic(o, p_buf[t].float())
                logp_buf[t] = net.evaluate(core, m, act)[0]
                act_buf[t] = act
                rew, ended = env.step(act.to(torch.int32))
                rew_buf[t] = rew
                done_buf[t] = ended.float()
                prev_done = ended.float()
                obs, mask, priv = env.read()
                res, count = env.results()
                fresh = count != seen
                if bool(fresh.any()):
                    total += tally(res[fresh]); seen = count.clone()
            last_val = critic(obs.half().float(), priv.half().float())
            v = symexp(val_buf)                                  # the critic predicts symlog values
            adv = returns(rew_buf, v, symexp(last_val), done_buf, gamma, lam)
            ret = adv + v
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-5)

        stats = torch.zeros(4, device=dev)
        n_updates = 0
        for _ in range(a.epochs):
            for idx in torch.randperm(N, device=dev).chunk(a.minibatches):
                B = idx.numel()
                ob = o_buf[:, idx].float()
                H, E = net.unroll(ob, h0[idx], done_prev[:, idx])
                core = (H.reshape(T * B, -1), E)
                mk = m_buf[:, idx].reshape(T * B, -1)
                if bc:
                    pg = -net.evaluate(core, mk, teach_buf[:, idx].reshape(T * B, NB))[0].mean()
                    ent = torch.zeros((), device=dev); kl = pg.detach()
                    loss_pi = pg
                else:
                    logp, entropy = net.evaluate(core, mk, act_buf[:, idx].reshape(T * B, NB))
                    old = logp_buf[:, idx].reshape(-1)
                    A = adv_n[:, idx].reshape(-1)
                    ratio = torch.exp(logp - old)
                    pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                    ent = entropy.mean()
                    kl = ((ratio - 1) - torch.log(ratio.clamp_min(1e-9))).mean().detach()
                    loss_pi = pg - a.ent_coef * ent
                value = critic(ob, p_buf[:, idx].float()).reshape(-1)
                vloss = (value - symlog(ret[:, idx].reshape(-1))).square().mean()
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
        decisions += float(T * N)
        dt = time.time() - t0
        minutes += dt / 60.0
        agree = float((act_buf == teach_buf).all(-1).float().mean()) if bc else float("nan")
        pg, vloss, ent, kl = (stats / max(1, n_updates)).tolist()
        ep, ret_sum, armour, success, shot, crash, fired, teams, exposed, seconds = total.tolist()
        per = max(1.0, ep)
        row = {"it": it, "phase": "bc" if bc else "ppo", "decisions": decisions, "minutes": minutes, "sps": T * N / dt,
               "rew_per_decision": float(rew_buf.mean()), "episodes": ep, "reward": ret_sum / per, "armour": armour / per,
               "success": success / per, "shot_down": shot / per, "crashed": crash / per, "fired": fired / per, "teams": teams / per,
               "exposed_s": exposed / per, "seconds": seconds / per, "pg": pg, "vloss": vloss, "entropy": ent, "kl": kl,
               "agree_teacher": agree if bc else None}
        print(f"it {it:5d} {row['phase']} {decisions / 1e6:8.3f} M  {row['sps']:7.0f}/s  rew/decision {row['rew_per_decision']:+.5f}  "
              f"episodes {int(ep):5d}: reward {row['reward']:+.2f}  armour {row['armour']:.2f}  success {row['success']:.3f}  "
              f"shot down {row['shot_down']:.3f}  crashed {row['crashed']:.3f}  fired {row['fired']:.2f}  "
              f"{'agree %.3f  ' % agree if bc else ''}pg {pg:+.4f} v {vloss:.4f} ent {ent:.3f} kl {kl:.4f}", flush=True)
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

"""critic_pretrain.py - full-episode Monte-Carlo critic pre-training for the BC -> PPO hand-off.

PPO's 16-32 step windows give a cold critic almost no supervised signal (SEAD missile flights and ridge climbs take 5-30 s): after 30 value-only PPO
iterations the Monte-Carlo explained variance was 0.05. Here the (frozen) behaviour-cloned actor plays COMPLETE episodes on dedicated GPU envs, the exact
discounted return G_t = sum_k gamma^k r_{t+k} of every step is computed per episode (no bootstrapping; steps of the unfinished tail are discarded), and only
`critic.*` + `priv.*` are trained to regress it (actor, encoder, MoE, GRU and aux head get no gradient: the critic reads the detached GRU state).
Explained variance (1 - Var(G - V)/Var(G), real return units) is measured on held-out ENVS before and after. Typical cost: ~50 s collection + `train_secs`."""
import time

import torch

from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions


@torch.no_grad()
def collect(net, scenario, level, dr, n_envs, steps, gamma, seed, dev):
    """roll n_envs complete episodes; returns (H [n,steps,hid], priv [n,steps,16], G [n,steps], valid [n,steps])"""
    env = GpuVecEnv(n_envs, scenario, level, seed=seed); env.set_dr_scale(float(dr), reset=True)
    h = net.initial_state(n_envs, dev)
    Hs = torch.zeros(n_envs, steps, h.shape[1], device=dev); Ps = torch.zeros(n_envs, steps, 16, device=dev)
    R = torch.zeros(n_envs, steps, device=dev); D = torch.zeros(n_envs, steps, device=dev)
    net.eval()
    for t in range(steps):
        priv = env.privileged()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, h = net.step(env.obs, h)
        Hs[:, t] = h.float(); Ps[:, t] = priv
        env.act.copy_(sample_actions(lg)[0].int()); env.step()
        R[:, t] = env.rew; d = ((env.term | env.trunc) > 0).float(); D[:, t] = d
        h = h * (1.0 - d).unsqueeze(-1)
    G = torch.zeros_like(R); nxt = torch.zeros(n_envs, device=dev); seen_end = torch.zeros(n_envs, dtype=torch.bool, device=dev); valid = torch.zeros_like(R, dtype=torch.bool)
    for t in reversed(range(steps)):
        nxt = R[:, t] + gamma * (1.0 - D[:, t]) * nxt
        G[:, t] = nxt
        seen_end = seen_end | (D[:, t] > 0)
        valid[:, t] = seen_end                                   # the step belongs to an episode that finished inside the buffer
    del env
    return Hs, Ps, G, valid


def explained_variance(net, Hs, Ps, G, valid, se):
    with torch.no_grad():
        m = valid
        v = se(net.value(Hs[m], Ps[m]).float()); g = G[m]
    return float(1.0 - (g - v).var() / g.var().clamp_min(1e-8)), int(m.sum())


def pretrain(net, scenario, level, gamma, sl, se, dev, train_secs=45.0, steps=3100, n_dr1=800, n_dr0=224, lr=1e-3, seed=2024, log=print):
    t0 = time.time()
    parts = []
    for n, dr, sd in ((n_dr1, 1.0, seed), (n_dr0, 0.0, seed + 1)):
        if n > 0: parts.append(collect(net, scenario, level, dr, n, steps, gamma, sd, dev))
    Hs = torch.cat([p[0] for p in parts]); Ps = torch.cat([p[1] for p in parts]); G = torch.cat([p[2] for p in parts]); valid = torch.cat([p[3] for p in parts])
    n_env = Hs.shape[0]; g = torch.Generator(device="cpu"); g.manual_seed(seed)
    perm = torch.randperm(n_env, generator=g).to(dev); hold = perm[: max(1, n_env // 5)]; tr = perm[max(1, n_env // 5):]
    ev0, nh = explained_variance(net, Hs[hold], Ps[hold], G[hold], valid[hold], se)
    log(f"  [MC critic pre-train] collected {n_env} complete-episode envs x {steps} steps in {time.time() - t0:.0f}s; {int(valid.sum())} valid steps, held-out {nh}; return mean {float(G[valid].mean()):+.3f} std {float(G[valid].std()):.3f}")
    ks = [p for n, p in net.named_parameters() if n.startswith(("critic.", "priv."))]
    for n, p in net.named_parameters(): p.requires_grad_(n.startswith(("critic.", "priv.")))
    opt = torch.optim.Adam(ks, lr=lr, eps=1e-5)
    Ht, Pt, Gt, Vt = Hs[tr][valid[tr]], Ps[tr][valid[tr]], G[tr][valid[tr]], None
    N = Ht.shape[0]; it = 0; t1 = time.time(); last = 0.0
    while time.time() - t1 < train_secs:
        idx = torch.randint(0, N, (16384,), device=dev)
        loss = 0.5 * (net.value(Ht[idx], Pt[idx]).float() - sl(Gt[idx])).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ks, 1.0); opt.step(); it += 1; last = float(loss)
    for p in net.parameters(): p.requires_grad_(True)
    ev1, _ = explained_variance(net, Hs[hold], Ps[hold], G[hold], valid[hold], se)
    log(f"  [MC critic pre-train] {it} critic updates in {time.time() - t1:.0f}s (final loss {last:.4f}); Monte-Carlo explained variance on held-out episodes {ev0:.3f} -> {ev1:.3f}")
    del Hs, Ps, G, valid, Ht, Pt, Gt
    torch.cuda.empty_cache()
    return ev0, ev1

"""league.py - league evaluation (design doc 8.6): Elo against a FROZEN anchor set, a held-out exploiter, and a
non-transitivity check on the payoff matrix.  Training-side PFSP lives in train_gpu_ppo.py (--league); main exploiters are
trained with train_gpu_ppo.py --opponent main.pt.

Players: `scripted:K` (tactician profile K = 0 default, 1 sniper, 2 terrain hugger, 3 knife fighter) or a .pt checkpoint.
Red flies the same FCC + FPEC stack with its own sensor view.

usage: python train/league.py --anchors scripted:0 scripted:1 scripted:2 scripted:3 --players ck_a.pt ck_b.pt [--holdout x.pt]"""
import argparse
import itertools

import numpy as np
import torch

from common import wilson
from iface import OBS_DIM, MASK_DIM, NB
from gpu_env import GpuVecEnv
from models.entity_attention import load_policy
from fast import Recorded, no_cache_autocast

ANCHOR_RATING = 1000.0


def match(blue, red, n=512, scenario="a2a", level=2, seed=909, dr=1.0, max_seconds=620.0, keep_sides=False):
    """first-episode match; returns (blue wins, blue losses, draws).  A scripted blue against a trained red is flown with
    the sides swapped (so that the script's profile applies) unless keep_sides: then the default scripted tactician flies
    blue and the checkpoint flies the red jets, as a game opponent does."""
    if blue.startswith("scripted") and not red.startswith("scripted") and not keep_sides:
        w, l, d = match(red, blue, n, scenario, level, seed, dr, max_seconds)
        return l, w, d
    env = GpuVecEnv(n, scenario, level, seed=seed)
    dev = env.obs.device
    seeds = ((np.arange(n, dtype=np.uint64) * 7919 + seed) % 0x00FFFFFF + 1).astype(np.uint32)
    bnet = None if blue.startswith("scripted") else load_policy(blue, dev)[0].eval()
    rnet = None if red.startswith("scripted") else load_policy(red, dev)[0].eval()
    ext = torch.full((n,), 0 if rnet is None else 1, dtype=torch.uint8, device=dev)
    prof = torch.full((n,), int(red.split(":")[1]) if rnet is None else 0, dtype=torch.uint8, device=dev)
    ro, rm = env.red_obs()
    env.configure_red(ext, prof)
    env.set_episode_samples(seeds, np.full(n, level, np.int32))
    env.set_dr_scale(dr, reset=True)
    base = env.log_tensor().clone()
    done = torch.zeros(n, dtype=torch.bool, device=dev); win = torch.zeros_like(done); loss = torch.zeros_like(done)
    ended = torch.zeros(n, device=dev)
    ra = torch.zeros(n, 4, NB, dtype=torch.long, device=dev)
    pilots = []                                                      # recorded network steps (fast.py)
    if bnet is not None:
        hb = bnet.initial_state(n, dev)

        def blue_work():
            with torch.no_grad(), no_cache_autocast():
                core, h2 = bnet.step(env.obs, hb * (1.0 - ended).unsqueeze(-1))
                hb.copy_(h2.float()); env.act.copy_(bnet.act(core, env.mask, deterministic=True)[0].int())
            bnet.balance = None
        pilots.append(Recorded(blue_work, state=[hb]))
    if rnet is not None:
        hr = rnet.initial_state(n * 4, dev)

        def red_work():
            with torch.no_grad(), no_cache_autocast():
                core, h2 = rnet.step(ro.reshape(-1, OBS_DIM), hr * (1.0 - ended).repeat_interleave(4).unsqueeze(-1))
                hr.copy_(h2.float()); ra.copy_(rnet.act(core, rm.reshape(-1, MASK_DIM), deterministic=True)[0].view(n, 4, NB))
            rnet.balance = None
        pilots.append(Recorded(red_work, state=[hr]))
    hz = 5
    for k in range(int(max_seconds * hz)):
        if bnet is None:
            env.act.copy_(env.teacher_actions())
        if rnet is not None:
            env.red_obs()
        for pilot in pilots:
            pilot()
        if rnet is not None:
            env.set_red_actions(ra.int())
        env.step()
        cur = env.log_tensor()
        fin = (cur[:, 0] > base[:, 0]) & ~done
        win |= fin & (cur[:, 1] > base[:, 1])
        loss |= fin & (cur[:, 2] > base[:, 2])
        done |= fin
        ended.copy_(((env.term | env.trunc) > 0).float())
        if k % 25 == 24 and bool(done.all()):
            break
    w, l = int(win.sum()), int(loss.sum())
    return w, l, n - w - l


def fit_elo(players, anchors, results, iters=3000, lr=4.0):
    """ratings by logistic fit; anchor ratings are fitted once among themselves and then frozen."""
    r = {p: ANCHOR_RATING for p in anchors + players}

    def fit(free, pairs):
        for _ in range(iters):
            g = {p: 0.0 for p in free}
            for (a, b), (w, l, d) in pairs.items():
                n = w + l + d
                s = (w + 0.5 * d) / n
                e = 1.0 / (1.0 + 10 ** ((r[b] - r[a]) / 400.0))
                if a in g:
                    g[a] += s - e
                if b in g:
                    g[b] -= s - e
            for p in free:
                r[p] += lr * g[p]

    anchor_pairs = {k: v for k, v in results.items() if k[0] in anchors and k[1] in anchors}
    fit(anchors[1:], anchor_pairs)                    # the first anchor pins the scale
    fit(players, {k: v for k, v in results.items() if k[0] in players or k[1] in players})
    return r


def intransitive_cycles(names, results):
    beats = {}
    for (a, b), (w, l, d) in results.items():
        if w > l:
            beats[(a, b)] = True
        elif l > w:
            beats[(b, a)] = True
    return [(a, b, c) for a, b, c in itertools.permutations(names, 3) if a == min(a, b, c) and beats.get((a, b)) and beats.get((b, c)) and beats.get((c, a))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--anchors", nargs="+", default=["scripted:0", "scripted:1", "scripted:2", "scripted:3"])
    ap.add_argument("--holdout", default=None, help="exploiter never used in training; evaluated against the last player")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--scenario", default="a2a", choices=["a2a", "bvr", "wvr", "mixed"])
    a = ap.parse_args()
    names = a.anchors + a.players
    results = {}
    for x, y in itertools.combinations(names, 2):
        if x.startswith("scripted") and y.startswith("scripted"):
            # both scripted: blue = profile of x is only the default tactician on the blue side
            if x != "scripted:0":
                continue
        results[(x, y)] = match(x, y, a.n, a.scenario)
        w, l, d = results[(x, y)]
        p, lo, hi = wilson(w, w + l + d)
        print(f"  {x[-32:]:32s} vs {y[-32:]:32s}: W {w} L {l} D {d}  win {p:.1%} [{lo:.1%}, {hi:.1%}]", flush=True)
    ratings = fit_elo(a.players, a.anchors, results)
    print("\nElo (frozen anchors):")
    for p in names:
        print(f"  {p[-48:]:48s} {ratings[p]:7.1f}{'  (anchor)' if p in a.anchors else ''}")
    cyc = intransitive_cycles(a.players, results)
    print(f"non-transitive triples among players: {len(cyc)}" + (f" e.g. {cyc[0]}" if cyc else ""))
    if a.holdout:
        w, l, d = match(a.holdout, a.players[-1], a.n, a.scenario)
        print(f"held-out exploiter vs {a.players[-1]}: exploiter wins {w}/{w + l + d} ({w / (w + l + d):.1%}) -> {'PASS' if w < l else 'FAIL'}")


if __name__ == "__main__":
    main()

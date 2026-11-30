"""probe_attention.py - specialisation probe and knock-out ablation of the brain's cross-attention heads (design doc 7.3).

Probe: per-head attention mass by entity type on held-out seeds.  Pass if every head's top type holds >= 40 % of its mass and
at least two different top types appear across the heads.  Knock-out: zero one head's context and measure the success drop per
scenario (the drop should appear where the head's claimed type matters).
usage: python train/probe_attention.py ckpt.pt [--scenarios sead mixed bvr] [--n 512]"""
import argparse

import numpy as np
import torch

from iface import OWN_DIM, BASE_OBS_DIM, ENT_DIM, N_SLOTS, E_VALID, E_TYPE, N_TYPES
from fresh_eval import FreshEval
from models.entity_attention import load_policy

TYPES = ("HOSTILE_AIR", "FRIEND_AIR", "MISSILE_IN", "MISSILE_OWN", "SAM", "GROUND", "WAYPOINT", "RUNWAY")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--scenarios", nargs="+", default=["sead", "mixed", "bvr", "cas"])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--dr", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=31337001, help="held-out seed base (never used for training or gating)")
    a = ap.parse_args()
    net, _ = load_policy(a.ckpt, "cuda")
    net.eval()
    if net.arch != "brain":
        raise SystemExit("the probe applies to the typed-entity brain")
    mass = torch.zeros(4, N_TYPES, device="cuda")
    base_rate = {}
    for sc in a.scenarios:
        fe = FreshEval(sc, a.n, seed=a.seed)
        net.knockout_head = None
        actor = fe.policy_actor(net, record=False)                       # the probe reads the attention weights of every step

        def probe(env, done_prev):
            actor(env, done_prev)
            x = env.obs[:, OWN_DIM:BASE_OBS_DIM].reshape(-1, N_SLOTS, ENT_DIM)
            typ = torch.nn.functional.one_hot(x[..., E_TYPE:E_TYPE + N_TYPES].argmax(-1), N_TYPES).float() * (x[..., E_VALID:E_VALID + 1] > 0.5)
            mass.add_(torch.einsum("bhs,bst->ht", net.last_attention.float(), typ))
        r = fe.run(probe, a.dr, collect=False)
        base_rate[sc] = r["win"].mean()
        for h in range(4):
            net.knockout_head = h
            r = fe.run(fe.policy_actor(net), a.dr, collect=False)
            print(f"  {sc:8s} head {h} knocked out: success {100 * r['win'].mean():5.1f}% (intact {100 * base_rate[sc]:5.1f}%, drop {100 * (base_rate[sc] - r['win'].mean()):+5.1f})", flush=True)
        net.knockout_head = None
    p = (mass / mass.sum(1, keepdim=True).clamp_min(1e-9)).cpu().numpy()
    print("\nattention mass by entity type:")
    print("  head " + " ".join(f"{t[:11]:>11s}" for t in TYPES))
    for h in range(4):
        print(f"  {h:4d} " + " ".join(f"{100 * v:10.1f}%" for v in p[h]))
    tops = p.argmax(1)
    ok = bool((p.max(1) >= 0.4).all() and len(set(tops.tolist())) >= 2)
    print(f"top types: {[TYPES[t] for t in tops]}, top masses {np.round(p.max(1), 3).tolist()}")
    print("SPECIALISATION PROBE:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()

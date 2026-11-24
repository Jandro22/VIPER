"""merge_weights.py - same-parent ViperNet checkpoint merging (no simulator needed).

  linear:  merged = (1-a)*A + a*B                         python train/merge_weights.py A.pt B.pt --alpha 0.3 --out m.pt
  TIES:    task vectors t_i = theta_i - theta_base, trim to the top --density by magnitude (per tensor), elect the sign with the larger
           summed mass, keep only entries agreeing with it, disjoint-mean them, theta = base + lambda*merged
           python train/merge_weights.py A.pt B.pt [C.pt ...] --ties --base PARENT.pt --density 0.2 --lam 1.0 --out m.pt
Merging only makes sense between checkpoints that share a parent (aligned neurons): the tool refuses mismatching names/shapes.
Integer tensors are copied from the first checkpoint. The output keeps the usual {"model": state_dict, ...} layout so every loader
(`ViperNet.from_state_dict`, export_c99.py, train_gpu_ppo.py --init) accepts it unchanged."""
import argparse
import os
import sys

import torch


def load_sd(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return (ck["model"] if isinstance(ck, dict) and "model" in ck else ck), ck


def _check_compatible(sds, names):
    ref = sds[0]
    for n, sd in zip(names[1:], sds[1:]):
        if list(sd.keys()) != list(ref.keys()):
            raise ValueError(f"{n}: parameter names differ from {names[0]} - not the same architecture")
        for k in ref:
            if sd[k].shape != ref[k].shape:
                raise ValueError(f"{n}: tensor {k} has shape {tuple(sd[k].shape)} vs {tuple(ref[k].shape)} in {names[0]}")


def linear_merge(a, b, alpha):
    out = {}
    for k, ta in a.items():
        if ta.is_floating_point():
            out[k] = ((1.0 - alpha) * ta.double() + alpha * b[k].double()).to(ta.dtype)
        else:
            out[k] = ta.clone()
    return out


def ties_merge(base, others, density=0.2, lam=1.0):
    """TIES-merging (trim, elect sign, disjoint mean) of several fine-tunes of `base`."""
    out = {}
    for k, tb in base.items():
        if not tb.is_floating_point():
            out[k] = tb.clone(); continue
        tvs = torch.stack([(o[k].double() - tb.double()) for o in others])           # [M, ...]
        flat = tvs.reshape(len(others), -1)
        keep_n = max(1, int(round(density * flat.shape[1])))
        if keep_n < flat.shape[1]:
            thresh = flat.abs().kthvalue(flat.shape[1] - keep_n + 1, dim=1).values.unsqueeze(1)    # per-checkpoint magnitude cut (top `density`)
            flat = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
        elected = torch.sign(flat.sum(0))                                           # sign with the larger total mass
        agree = (torch.sign(flat) == elected.unsqueeze(0)) & (flat != 0)
        cnt = agree.sum(0).clamp(min=1)
        merged = (flat * agree).sum(0) / cnt                                        # disjoint mean over agreeing entries
        out[k] = (tb.double() + lam * merged.reshape(tb.shape)).to(tb.dtype)
    return out


def save(sd, path, meta):
    torch.save({"model": sd, "merged_from": meta}, path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="two (linear) or more (TIES) same-parent checkpoints")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.5, help="linear: weight of the second checkpoint")
    ap.add_argument("--ties", action="store_true")
    ap.add_argument("--base", help="TIES: the common parent checkpoint")
    ap.add_argument("--density", type=float, default=0.2, help="TIES: fraction of largest task-vector entries kept per tensor")
    ap.add_argument("--lam", type=float, default=1.0, help="TIES: scale applied to the merged task vector")
    a = ap.parse_args()
    sds = [load_sd(p)[0] for p in a.checkpoints]
    if a.ties:
        if not a.base: ap.error("--ties needs --base (the common parent)")
        base = load_sd(a.base)[0]
        _check_compatible([base] + sds, [a.base] + a.checkpoints)
        merged = ties_merge(base, sds, a.density, a.lam)
        meta = {"method": "ties", "base": a.base, "inputs": a.checkpoints, "density": a.density, "lam": a.lam}
    else:
        if len(sds) != 2: ap.error("linear interpolation takes exactly two checkpoints")
        _check_compatible(sds, a.checkpoints)
        merged = linear_merge(sds[0], sds[1], a.alpha)
        meta = {"method": "linear", "inputs": a.checkpoints, "alpha": a.alpha}
    print("wrote", save(merged, a.out, meta), f"({len(merged)} tensors, {meta['method']})")


if __name__ == "__main__":
    main()

"""Pure-PyTorch unit test for merge_weights.py (no simulator DLLs): linear + TIES merges load strictly, stay finite and obey their algebra."""
import os, sys, tempfile
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from models.entity_attention import ViperNet
import merge_weights as mw

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


torch.manual_seed(0)
cfg = dict(hidden=64, d=32, ctx=64, trunk=128, priv=64)
parent = ViperNet(**cfg).eval()
psd = {k: v.clone() for k, v in parent.state_dict().items()}


def child(scale, seed):
    torch.manual_seed(seed)
    n = ViperNet(**cfg).eval(); n.load_state_dict(psd)
    for p in n.parameters(): p.data += scale * torch.randn_like(p)
    return {k: v.clone() for k, v in n.state_dict().items()}


A, B, C = child(0.02, 1), child(0.02, 2), child(0.02, 3)
check("linear alpha=0 returns A exactly", all(torch.equal(mw.linear_merge(A, B, 0.0)[k], A[k]) for k in A))
check("linear alpha=1 returns B exactly", all(torch.equal(mw.linear_merge(A, B, 1.0)[k], B[k]) for k in A))
m = mw.linear_merge(A, B, 0.5)
check("linear alpha=0.5 is the mean", all(torch.allclose(m[k], 0.5 * (A[k] + B[k]), atol=1e-6) for k in A if A[k].is_floating_point()))
t = mw.ties_merge(psd, [A, B, C], density=0.3, lam=1.0)
check("TIES merge finite", all(torch.isfinite(v).all() for v in t.values() if v.is_floating_point()))
# algebra: where all three task vectors agree in sign (and survive trimming at density 1.0) TIES returns base + their mean
t1 = mw.ties_merge(psd, [A, B, C], density=1.0, lam=1.0)
k = "fuse.0.weight"; tv = torch.stack([A[k] - psd[k], B[k] - psd[k], C[k] - psd[k]])
agree = (tv.sign() == tv[0].sign()).all(0)
check("TIES (density 1) = base + mean task vector where all signs agree", torch.allclose(t1[k][agree], (psd[k] + tv.mean(0))[agree], atol=1e-6))
# sign conflict: the elected sign wins, dissenting entries are dropped
tc = mw.ties_merge({"w": torch.zeros(4)}, [{"w": torch.tensor([1.0, 1.0, -1.0, 0.5])}, {"w": torch.tensor([1.0, -0.2, -1.0, 0.5])}, {"w": torch.tensor([-0.1, 1.0, -1.0, 0.0])}], density=1.0)["w"]
check("TIES elects signs and disjoint-means the agreeing entries", torch.allclose(tc, torch.tensor([1.0, 1.0, -1.0, 0.5])), f"(got {tc.tolist()})")
# trimming keeps only the top-density fraction per task vector
tt = mw.ties_merge({"w": torch.zeros(10)}, [{"w": torch.arange(1.0, 11.0)}], density=0.3)["w"]
check("TIES trim keeps the top 30% magnitudes", int((tt != 0).sum()) == 3 and float(tt[-1]) == 10.0)
# round-trip through the CLI file format and strict loading
with tempfile.TemporaryDirectory() as d:
    pa, pb, pp, po = (os.path.join(d, n) for n in ("a.pt", "b.pt", "p.pt", "o.pt"))
    torch.save({"model": A}, pa); torch.save({"model": B}, pb); torch.save({"model": psd}, pp)
    sys.argv = ["merge_weights.py", pa, pb, "--alpha", "0.3", "--out", po]; mw.main()
    sd, _ = mw.load_sd(po)
    net = ViperNet.from_state_dict(sd); net.load_state_dict(sd, strict=True)
    with torch.no_grad(): lg, h = net.step(torch.randn(8, 289) * 0.1, net.initial_state(8, torch.device("cpu")))
    check("merged checkpoint loads strictly and produces finite logits", bool(torch.isfinite(lg).all() and torch.isfinite(h).all()))
    sys.argv = ["merge_weights.py", pa, pb, "--ties", "--base", pp, "--density", "0.25", "--out", po]; mw.main()
    sd, _ = mw.load_sd(po); net.load_state_dict(sd, strict=True)
    with torch.no_grad(): lg, _ = net.step(torch.randn(8, 289) * 0.1, net.initial_state(8, torch.device("cpu")))
    check("TIES checkpoint loads strictly and produces finite logits", bool(torch.isfinite(lg).all()))
bad = dict(A); bad["extra"] = torch.zeros(1)
try:
    mw._check_compatible([A, bad], ["a", "bad"]); rejected = False
except ValueError:
    rejected = True
check("refuses checkpoints with different parameter names", rejected)
print("MERGE UNIT TESTS:", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

"""test_policy_fast.py - the fast training paths against the plain ones (needs CUDA).

* fused training sequence (cuDNN for the legacy arch, models/brain_recur.py for the brain; occupied entity slots only):
  same hidden states and same gradients as the step-by-step autograd loop over every slot;
* act(): its log-probability equals evaluate() on the actions it chose; greedy actions are the per-head argmax; sampled
  frequencies follow the masked distribution; illegal choices never occur;
* a recorded (CUDA graph) policy step gives the greedy actions of the plain one and still samples randomly."""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import torch

from fast import Recorded, no_cache_autocast
from iface import ACT_BINS, MASK_DIM, NB, LEGACY_BASE_DIM, OWN_DIM, BASE_OBS_DIM, ENT_DIM, A_TGT, A_WPN, A_REF
from models.entity_attention import ViperPolicy, head_mask

warnings.filterwarnings("ignore")
fails = []


def check(name, value, limit):
    ok = value <= limit
    print(f"[{'PASS' if ok else 'FAIL'}] {name:62s} {value:.2e} <= {limit:g}")
    if not ok:
        fails.append(name)


def rel(x, y):
    return ((x - y).abs().max() / x.abs().max().clamp_min(1e-6)).item()


def make(arch, om, **kw):
    net = ViperPolicy(arch, om, **kw).cuda()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net


def inputs(net, T, B, occupancy):
    obs = torch.randn(T, B, net.obs_dim, device="cuda") * 0.4
    chance = torch.rand(T, B, 1, device="cuda") ** occupancy                 # per-observation share of occupied slots
    if net.obs_mode == "legacy":
        obs[..., LEGACY_BASE_DIM:] = (torch.rand_like(obs[..., LEGACY_BASE_DIM:]) < 0.6).float()
        obs[..., 65:65 + 15 * 14:14] = (torch.rand(T, B, 15, device="cuda") < chance).float()
    else:
        obs[..., OWN_DIM:BASE_OBS_DIM:ENT_DIM] = (torch.rand(T, B, 16, device="cuda") < chance).float()
    mask = (torch.rand(B, MASK_DIM, device="cuda") < 0.5).to(torch.uint8)
    mask[:, 0] = 1; mask[:, 17:119:6] = 1; mask[:, 119:306:11] = 1; mask[:, 306] = 1; mask[:, 312] = 1     # >= 1 legal choice
    h0 = torch.randn(B, net.hidden, device="cuda") * 0.3
    done = (torch.rand(T, B, device="cuda") < 0.04).float(); done[0, :7] = 1
    return obs, mask, h0, done


def sequence(arch, om, occupancy, **kw):
    net = make(arch, om, **kw).train()
    obs, _, h0, done = inputs(net, 48, 64, occupancy)
    occ = None
    if arch == "brain":                                                      # the trainer's padded occupied-slot indices
        valid = (obs[..., OWN_DIM:BASE_OBS_DIM:ENT_DIM] > 0.5).reshape(-1)
        found = torch.nonzero(valid).squeeze(1)
        occ = torch.full((found.numel() + 500,), valid.numel(), device="cuda", dtype=torch.long)
        occ[:found.numel()] = found
    res = []
    for fast in (False, True):
        net.fused_gru = net.compact_slots = fast
        net.occupied = occ if fast else None
        net.zero_grad(set_to_none=True)
        o, h = obs.clone().requires_grad_(True), h0.clone().requires_grad_(True)
        H, _ = net.unroll(o, h, done)
        w = torch.linspace(0.5, 1.5, H.numel(), device="cuda").view_as(H)
        ((H * w).sum() + (0 if net.balance is None else 100.0 * net.balance)).backward()
        res.append([H.detach(), o.grad, h.grad] + [p.grad.clone() for p in net.parameters() if p.grad is not None])
    assert len(res[0]) == len(res[1])
    tag = f"{arch}/{om} {kw or ''} occupancy {occupancy:g}"
    tol = 5e-3 if arch == "legacy" else 2e-5                                 # cuDNN runs its matrix products in TF32
    check(f"{tag}: sequence outputs", rel(res[0][0], res[1][0]), tol)
    check(f"{tag}: input and weight gradients", max(rel(x, y) for x, y in zip(res[0][1:], res[1][1:])), tol)


def heads(arch, om, commit):
    net = make(arch, om).eval(); net.commit_head = commit
    obs, mask, h0, _ = inputs(net, 1, 4096, 1.0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        core, _ = net.step(obs[0], h0)
        for det in (True, False):
            a, lp = net.act(core, mask, deterministic=det)
            lp2, _, tables = net.evaluate(core, mask, a)
            check(f"{arch} commit={commit} greedy={det}: act log-prob = evaluate", (lp - lp2).abs().max().item(), 1e-4)
        illegal = 0
        for b in range(NB):
            if tables[b] is not None:
                legal = head_mask(b, mask, a[:, A_TGT]) if b in (A_TGT, A_WPN, A_REF) or b > A_REF else head_mask(b, mask, None)
                illegal += int((~legal.gather(-1, a[:, b:b + 1])).sum())
        check(f"{arch} commit={commit}: illegal sampled choices", illegal, 0)
        a, _ = net.act(core, mask, deterministic=True)
        _, _, tables = net.evaluate(core, mask, a)
        check(f"{arch} commit={commit}: greedy is the per-head argmax", sum(int((tables[b].argmax(-1) != a[:, b]).sum()) for b in range(NB) if tables[b] is not None), 0)
        n = 20000
        core, _ = net.step(obs[0, :1].expand(n, -1), h0[:1].expand(n, -1))
        s, _ = net.act(core, mask[:1].expand(n, -1))
        _, _, tables = net.evaluate(core, mask[:1].expand(n, -1), s)
        err = max((tables[b].exp().mean(0) - torch.bincount(s[:, b], minlength=ACT_BINS[b]).float() / n).abs().max().item()
                  for b in range(NB) if tables[b] is not None)
        check(f"{arch} commit={commit}: sampled frequencies", err, 0.016)


def recorded(arch, om, **kw):
    net = make(arch, om, **kw).eval()
    obs, mask, h0, _ = inputs(net, 1, 1024, 1.0)
    x, m = obs[0].clone(), mask.clone()
    h = h0.clone(); greedy = torch.zeros(1024, NB, dtype=torch.long, device="cuda"); sample = torch.zeros_like(greedy)

    def work():
        with torch.no_grad(), no_cache_autocast():
            core, hn = net.step(x, h)
            greedy.copy_(net.act(core, m, deterministic=True)[0]); sample.copy_(net.act(core, m)[0])
            h.copy_(hn.float())
        net.balance = None
    step, ref = Recorded(work, state=[h]), h0.clone()
    diff = same = 0.0
    for k in range(4):                                                       # new inputs each time: the graph must see them
        x.copy_(torch.randn_like(x) * 0.4 if k else x)
        with torch.no_grad(), no_cache_autocast():
            core, hn = net.step(x, ref); want = net.act(core, m, deterministic=True)[0]; ref = hn.float()
        step(); torch.cuda.synchronize()
        diff = max(diff, (want != greedy).float().mean().item(), rel(ref, h))
        if k:
            same = max(same, (sample == before).float().mean().item())
        before = sample.clone()
    check(f"{arch} {kw or ''}: recorded step = plain step", diff, 1e-3)
    check(f"{arch} {kw or ''}: recorded sampling stays random (share of repeats)", same, 0.9)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("SKIP: needs CUDA"); sys.exit(0)
    torch.manual_seed(1)
    for occ in (0.3, 2.0, 8.0, 200.0):
        sequence("legacy", "legacy", occ)
        sequence("legacy", "v2", occ)
    for occ in (0.3, 1.0, 8.0):
        sequence("brain", "v2", occ)
    for kw in (dict(width=0.5), dict(width=2.0), dict(self_attn=True), dict(ln_gru=True), dict(film=True, ext=True),
               dict(hidden_size=192, blocks=1, self_attn=True, ext=True, film=True, ln_gru=True)):
        sequence("brain", "v2", 2.0, **kw)
    for arch, om in (("legacy", "legacy"), ("brain", "v2")):
        heads(arch, om, False); heads(arch, om, True)
        recorded(arch, om)
    recorded("brain", "v2", self_attn=True, ext=True, film=True, ln_gru=True)
    print(f"{'FAIL: ' + ', '.join(fails) if fails else 'POLICY FAST PATHS: PASS'}")
    sys.exit(1 if fails else 0)

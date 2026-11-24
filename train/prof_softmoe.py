"""prof_softmoe.py - synthetic (no simulator DLLs) profile of the Soft-MoE ViperNet update at the real training shape.

T=16 steps x N=8192 envs, sparse entity masks (mean ~2.5 valid slots of 16, valid-first like the simulator), bf16 autocast, fused Adam,
2 epochs x 2 minibatches. Prints per-component fwd/bwd ms and the full update ms, plus a parity check (--parity) of the optimised
encoder / SoftMoE against the reference implementations kept in this file.
usage: python train/prof_softmoe.py [--legacy-ref] [--parity] [T N]
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from models.entity_attention import ViperNet, SLOTS, SLOT_DIM, HEAD_DIM, PRIV_DIM, evaluate_actions, TokenMoEEntityEncoder, SoftMoE

dev = torch.device("cuda")


def synth_obs(T, N, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    obs = torch.zeros(T, N, 289, device=dev)
    obs[..., :HEAD_DIM] = torch.randn(T, N, HEAD_DIM, device=dev, generator=g) * 0.3
    # realistic sparse valid counts: 0:18% 1:20% 2:34% 3:14% 4-9:14%
    u = torch.rand(T, N, device=dev, generator=g)
    cnt = torch.zeros(T, N, dtype=torch.long, device=dev)
    for thr, c in ((0.18, 1), (0.38, 2), (0.72, 3), (0.86, 4)):
        cnt = torch.where(u >= thr, torch.full_like(cnt, c), cnt)
    extra = (u >= 0.86).long() * torch.randint(0, 6, (T, N), device=dev, generator=g)
    cnt = cnt + extra
    slots = torch.randn(T, N, SLOTS, SLOT_DIM, device=dev, generator=g) * 0.5
    valid = torch.arange(SLOTS, device=dev).view(1, 1, -1) < cnt.unsqueeze(-1)
    slots[..., 0] = valid.float()
    slots = slots * valid.unsqueeze(-1)
    obs[..., HEAD_DIM:] = slots.reshape(T, N, SLOTS * SLOT_DIM)
    return obs, cnt


def tm(f, n=5, warm=2):
    for _ in range(warm): f()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("T", nargs="?", type=int, default=16)
    ap.add_argument("N", nargs="?", type=int, default=8192)
    ap.add_argument("--parity", action="store_true")
    a = ap.parse_args()
    T, N = a.T, a.N
    torch.manual_seed(0)
    net = ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64).to(dev)
    for p in net.parameters(): p.data += 0.03 * torch.randn_like(p)
    obs, cnt = synth_obs(T, N)
    priv = torch.randn(T, N, 16, device=dev) * 0.3
    dprev = (torch.rand(T, N, device=dev) < 0.01).float()
    h0 = torch.zeros(N, 64, device=dev)
    act = torch.randint(0, 5, (T, N, 7), device=dev)
    aux = torch.randn(T, N, 6, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-5, fused=True)
    net.train(); net.enc.compact = True
    print(f"synthetic batch T={T} N={N}: mean valid slots {float(cnt.float().mean()):.2f}, max {int(cnt.max())}; params {sum(p.numel() for p in net.parameters())/1e3:.0f}k")

    mb = N // 2
    idx = torch.arange(mb, device=dev)
    o = obs[:, idx]
    flat_h = o[..., :HEAD_DIM].reshape(-1, HEAD_DIM)
    flat_s = o[..., HEAD_DIM:].reshape(-1, SLOTS, SLOT_DIM)

    def fb(fn, *inputs):
        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fn(*inputs)
                loss = sum(x.float().square().mean() for x in (out if isinstance(out, tuple) else (out,)))
            net.zero_grad(set_to_none=True); loss.backward()
        return run

    def fwd(fn, *inputs):
        def run():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): fn(*inputs)
        return run

    rows = []
    e_f = tm(fwd(net.enc, flat_h, flat_s)); e_fb = tm(fb(net.enc, flat_h, flat_s)); rows.append(("TokenMoEEntityEncoder", e_f, e_fb - e_f))
    z0 = torch.randn(T * mb, 128, device=dev)
    m_f = tm(fwd(net.task_moe, z0)); m_fb = tm(fb(net.task_moe, z0.requires_grad_(True))); rows.append(("SoftMoE task layer", m_f, m_fb - m_f))
    zg = torch.randn(T, mb, 128, device=dev, requires_grad=True)

    def gru_loop(z):
        h = h0[:mb]
        outs = []
        for t in range(T):
            h = net.gru(z[t], h * (1.0 - dprev[t, :mb]).unsqueeze(-1).to(z.dtype)); outs.append(h)
        return torch.stack(outs)
    g_f = tm(fwd(gru_loop, zg)); g_fb = tm(fb(gru_loop, zg)); rows.append(("GRUCell loop (T steps)", g_f, g_fb - g_f))
    hs = torch.randn(T, mb, 64, device=dev, requires_grad=True)
    a_f = tm(fwd(net.aux_head, hs)); a_fb = tm(fb(net.aux_head, hs)); rows.append(("aux_head", a_f, a_fb - a_f))
    print(f"{'component (65k-sample minibatch)':36s} {'fwd ms':>8s} {'bwd ms':>8s}")
    for n_, f_, b_ in rows: print(f"{n_:36s} {f_:8.1f} {b_:8.1f}")

    def one_update():
        for _ in range(2):                                   # epochs
            perm = torch.randperm(N, device=dev)
            for m in perm.chunk(2):                          # minibatches
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, v, _ = net.unroll(obs[:, m], h0[m], dprev[:, m], priv[:, m])
                    nlp, ent = evaluate_actions(logits, act[:, m])
                    loss = -(nlp.mean()) + 0.5 * v.float().square().mean() - 0.001 * ent.mean()
                    if net.last_aux_prediction is not None: loss = loss + 0.02 * (net.last_aux_prediction.float() - aux[:, m]).square().mean()
                    if net.last_balance_loss is not None: loss = loss + 0.01 * net.last_balance_loss
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    upd = tm(one_update, n=3, warm=1)

    # per-minibatch split of the real update step: unroll fwd | loss | backward | optimizer
    def split():
        m = torch.randperm(N, device=dev)[:mb]
        ts = []
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, v, _ = net.unroll(obs[:, m], h0[m], dprev[:, m], priv[:, m])
            torch.cuda.synchronize(); t1 = time.perf_counter()
            nlp, ent = evaluate_actions(logits, act[:, m])
            loss = -(nlp.mean()) + 0.5 * v.float().square().mean() - 0.001 * ent.mean() + 0.02 * (net.last_aux_prediction.float() - aux[:, m]).square().mean() + 0.01 * net.last_balance_loss
        torch.cuda.synchronize(); t2 = time.perf_counter()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.cuda.synchronize(); t3 = time.perf_counter()
        opt.step(); torch.cuda.synchronize(); t4 = time.perf_counter()
        return [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3]
    for _ in range(2): split()
    r = [split() for _ in range(4)]
    print("per-minibatch split ms: unroll-fwd %.1f | loss %.1f | backward %.1f | optimizer %.1f" % tuple(sum(c) / len(c) for c in zip(*r)))
    anchor = ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64).to(dev).eval(); anchor.enc.compact = True

    def anchor_pass():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for m in torch.arange(N, device=dev).chunk(2):
                anchor.unroll(obs[:, m], h0[m], dprev[:, m], None)
    anc = tm(anchor_pass, n=3, warm=1)
    print(f"\nfull update (2 epochs x 2 minibatches, fused Adam, bf16): {upd:.0f} ms")
    print(f"KL anchor pass (kl-frac 1.0, inference_mode + bf16 + compact): {anc:.0f} ms")
    steps = T * N
    print(f"projected end-to-end at env 50 ms + rollout 52 ms + gae 2 ms + update + anchor: {steps / ((50 + 52 + 2 + upd + anc) / 1000) / 1000:.0f}k SPS")
    if a.parity:
        parity(net, flat_h, flat_s)


def parity(net, flat_h, flat_s):
    """optimised vs reference TokenMoE encoder / SoftMoE (fp32 reference loops)."""
    torch.manual_seed(1)
    enc = net.enc.eval()
    with torch.no_grad():
        enc.compact = False; ref_ctx, ref_bal = enc(flat_h.float(), flat_s.float())
        enc.compact = True; opt_ctx, opt_bal = enc(flat_h.float(), flat_s.float())
        e_err = float((ref_ctx - opt_ctx).abs().max()); b_err = float((ref_bal - opt_bal).abs())
        z = torch.randn(4096, 128, device=dev)
        w = torch.softmax(net.task_moe.router(z), -1)
        y = torch.stack([ex(z) for ex in net.task_moe.experts], dim=-2)
        ref = z + (y * w.unsqueeze(-1)).sum(-2)
        got, _ = net.task_moe(z)
        s_err = float((ref - got).abs().max())
    print(f"parity: encoder max|err| {e_err:.2e} (balance {b_err:.2e}), SoftMoE max|err| {s_err:.2e}  (gate < 1e-5)")
    assert e_err < 1e-5 and s_err < 1e-5 and b_err < 1e-5, "parity gate failed"


if __name__ == "__main__":
    main()

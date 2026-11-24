"""Optimised Soft-MoE vs the committed unoptimised reference (git HEAD~ version of models/entity_attention.py): identical state_dict
layout (so export_c99.py / viper_nn.c are untouched) and outputs within 1e-5 in fp32 - dense path, compact (count-bucketed) path,
step() and unroll() - plus finite gradients that match the reference gradients.
usage: python train/test_softmoe_parity.py [git-rev-of-reference]   (default: the merge-base commit's version, 9276e19)"""
import importlib.util, os, subprocess, sys, tempfile
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from models import entity_attention as new
rev = sys.argv[1] if len(sys.argv) > 1 else "9276e19"
src = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:train/models/entity_attention.py"], capture_output=True, text=True, check=True).stdout
tmp = os.path.join(tempfile.mkdtemp(prefix="ea_ref_"), "ea_ref.py"); open(tmp, "w", encoding="utf-8").write(src)
spec = importlib.util.spec_from_file_location("ea_ref", tmp); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); fails = 0


def check(name, err, tol=1e-5):
    global fails
    ok = err < tol; fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max|err| {err:.2e} (< {tol:g})")


torch.manual_seed(0)
cfgs = [dict(hidden=64, d=32, ctx=64, trunk=128, priv=64), dict(hidden=64, d=32, ctx=64, trunk=128, priv=64, use_gru=False)]
for cfg in cfgs:
    tag = "gru" if cfg.get("use_gru", True) else "nogru"
    net_n = new.ViperNet(**cfg).to(dev); net_r = ref.ViperNet(**cfg).to(dev)
    for p in net_n.parameters(): p.data += 0.05 * torch.randn_like(p)
    # same parameter names / shapes (strict load) -> exporters and the C99 loader see an identical layout
    sd = net_n.state_dict(); keys_ok = list(sd.keys()) == list(net_r.state_dict().keys()) and all(sd[k].shape == v.shape for k, v in net_r.state_dict().items())
    print(f"[{'PASS' if keys_ok else 'FAIL'}] {tag}: state_dict names/shapes identical to the reference ({len(sd)} tensors)"); fails += 0 if keys_ok else 1
    net_r.load_state_dict(sd)
    T, B = 6, 3000
    obs = torch.zeros(T, B, 289, device=dev); obs[..., :65] = torch.randn(T, B, 65, device=dev) * 0.3
    cnt = torch.randint(0, 10, (T, B), device=dev)
    sl = torch.randn(T, B, 16, 14, device=dev) * 0.5; valid = torch.arange(16, device=dev).view(1, 1, -1) < cnt.unsqueeze(-1)
    sl[..., 0] = valid.float(); sl = sl * valid.unsqueeze(-1); obs[..., 65:] = sl.reshape(T, B, 224)
    h0 = torch.randn(B, 64, device=dev) * 0.1; done = (torch.rand(T, B, device=dev) < 0.1).float(); priv = torch.randn(T, B, 16, device=dev)
    for compact in (False, True):
        net_n.enc.compact = compact
        lg_n, v_n, hT_n = net_n.unroll(obs, h0, done, priv); lg_r, v_r, hT_r = net_r.unroll(obs, h0, done, priv)
        check(f"{tag} unroll logits (compact={compact})", float((lg_n - lg_r).abs().max()))
        check(f"{tag} unroll values (compact={compact})", float((v_n - v_r).abs().max()))
        check(f"{tag} balance loss (compact={compact})", float((net_n.last_balance_loss - net_r.last_balance_loss).abs()))
        gn = torch.autograd.grad((lg_n.square().mean() + v_n.square().mean() + net_n.last_balance_loss), [p for p in net_n.parameters()], allow_unused=True)
        lg_r2, v_r2, _ = net_r.unroll(obs, h0, done, priv)
        gr = torch.autograd.grad((lg_r2.square().mean() + v_r2.square().mean() + net_r.last_balance_loss), [p for p in net_r.parameters()], allow_unused=True)
        gerr = max(float((a - b).abs().max()) for a, b in zip(gn, gr) if a is not None and b is not None)
        finite = all(torch.isfinite(g).all() for g in gn if g is not None)
        check(f"{tag} parameter gradients vs reference (compact={compact}, finite={finite})", gerr if finite else 1.0, tol=1e-4)
    net_n.enc.compact = False
    st = torch.randn(512, 289, device=dev) * 0.0; st[:, :65] = obs[0, :512, :65]; st[:, 65:] = obs[0, :512, 65:]
    with torch.no_grad():
        l1, _ = net_n.step(st, torch.zeros(512, 64, device=dev)); l2, _ = net_r.step(st, torch.zeros(512, 64, device=dev))
    check(f"{tag} step() logits", float((l1 - l2).abs().max()))
print("SOFT-MOE PARITY:", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

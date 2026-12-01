"""test_helo_nn.py - the helicopter pilot: PyTorch (train/models/helo_policy.py, with its patch convolutions) against the C99
runtime (viper_nn.c) on observations from the simulator: same logits, memory and greedy masked actions, through the library
(viper_helo_think) and through the file loader; wrong schema, shapes or flags must fail to load.
usage: python tests/test_helo_nn.py [checkpoint.pt]      (after building bindings/puffer; no argument: random networks)"""
import ctypes
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import HELO_OBS_DIM, HELO_ACT_BINS, HELO_OWN_DIM, HELO_ENT_DIM, HELO_SLOTS  # noqa: E402
from models.helo_policy import HeloPolicy, load_helo, SPEC  # noqa: E402
from models.operator_policy import head_mask  # noqa: E402
from export_c99 import export  # noqa: E402
import viper_puffer as lib  # noqa: E402
from c99lib import build_nn_library  # noqa: E402

C = build_nn_library()
NB, N, DECISIONS = len(HELO_ACT_BINS), 48, 600
PATCH_AT = HELO_OWN_DIM + HELO_SLOTS * HELO_ENT_DIM


def frames():
    """observations of the two active scripted pilots over the island, level 3, spread through their episodes"""
    out = []
    for kind in (1, 2):
        env = lib.HeloVecEnv(N // 2, level=3, island=True, seed=11 + kind)
        for k in range(DECISIONS):
            if k % 40 == 0:
                out.append((env.observations.copy(), env.masks.copy()))
            env.script(kind)
            env.step()
    return [(np.concatenate([out[i][0], out[i + len(out) // 2][0]]), np.concatenate([out[i][1], out[i + len(out) // 2][1]]))
            for i in range(len(out) // 2)]


FRAMES = frames()
targets = sum(int(m[:, :16].any(1).sum()) for _, m in FRAMES)
fire = sum(int(m[:, 18:50:2].any(1).sum()) for _, m in FRAMES)
patched = sum(int((np.abs(o[:, PATCH_AT:]).sum(1) > 0).sum()) for o, _ in FRAMES)
print(f"{len(FRAMES)} frames of {N}: {targets} with a legal target, {fire} with a legal shot, {patched} with a patch")
assert targets > 300 and fire > 20 and patched > 300, "the frames do not exercise the interface"
fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}")


def tied(ref, x, y):
    """do two action vectors differ only where PyTorch's own logits tie to float32 precision?  (several vehicles of a column
    can look almost alike to an untrained pointer head)  Judged at the first head that differs: later heads condition on it."""
    at = 0
    for b, n in enumerate(HELO_ACT_BINS):
        if x[b] != y[b]:
            return abs(float(ref[at + x[b]] - ref[at + y[b]])) < 1e-6
        at += n
    return True


def compare(net, path, label):
    nn = C.viper_nn_load(path.encode())
    assert nn, "load failed"
    h = net.initial_state(N, "cpu"); hc = np.zeros((N, net.hidden), np.float32)
    err = herr = 0.0
    same = ties = total = 0
    for obs, mask in FRAMES:
        o, m = torch.from_numpy(obs), torch.from_numpy(mask)
        with torch.no_grad():
            core, h = net.step(o, h)
            a, logp = net.act(core, m, deterministic=True)
            ref = net.logits(core, a).numpy()
            again, ent = net.evaluate(core, m, a)
        assert torch.allclose(again, logp, atol=1e-5) and bool((ent >= -1e-6).all()), "act() and evaluate() disagree"
        for b in range(NB):
            assert bool(head_mask(SPEC, b, m, a[:, 0]).gather(1, a[:, b:b + 1]).all()), "an illegal action was chosen"
        for i in range(N):
            logits = np.zeros(SPEC.n_logits, np.float32); act = np.zeros(NB + 1, np.int32); act[NB] = 12345
            hi = hc[i].copy()
            C.viper_nn_step(nn, obs[i].ctypes.data, mask[i].ctypes.data, hi.ctypes.data, logits.ctypes.data, act.ctypes.data)
            assert act[NB] == 12345, "more actions written than the interface has"
            hc[i] = hi
            valid = obs[i][HELO_OWN_DIM:PATCH_AT:HELO_ENT_DIM] > 0.5
            idx = np.r_[np.nonzero(valid)[0], 16, np.arange(17, SPEC.n_logits)]
            if not (act[:NB] == a[i].numpy()).all():
                idx = np.r_[np.nonzero(valid)[0], 16]
            err = max(err, float(np.abs(logits[idx] - ref[i][idx]).max()))
            herr = max(herr, float(np.abs(hi - h[i].numpy()).max()))
            match = bool((act[:NB] == a[i].numpy()).all())
            same += match; ties += not match and tied(ref[i], a[i].numpy(), act[:NB]); total += 1
    check(err < 2e-3 and herr < 2e-4 and same + ties == total and ties <= 0.01 * total,
          f"{label} ({os.path.getsize(path):,} B): max logit error {err:.2e}, memory {herr:.1e}, same greedy actions "
          f"{same}/{total}, exact ties {ties}")
    C.viper_nn_free(ctypes.c_void_p(nn))


tmp = tempfile.mkdtemp(prefix="vhelo_")
path = os.path.join(tmp, "helo.bin")
torch.manual_seed(5)
if len(sys.argv) > 1:
    net = load_helo(sys.argv[1])[0].eval()
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(p.half().float())
    n = export(net, path, fp16=True)
    compare(net, path, f"checkpoint, {n:,} weights, fp16")
else:
    default = HeloPolicy()
    conv = sum(p.numel() for m in (default.conv1, default.conv2, default.pfc) for p in m.parameters())
    total = sum(p.numel() for p in default.parameters())
    check(15_000 <= conv <= 25_000 and 250_000 <= total <= 400_000, f"the default pilot has {total:,} weights, {conv:,} of them reading the patch")
    # (hidden, residual blocks, self-attention, normalised GRU, float16 file)
    for H, blocks, sa, ln, fp16 in ((192, 0, False, True, True), (192, 0, False, False, False), (128, 1, True, True, False)):
        net = HeloPolicy(hidden_size=H, blocks=blocks, self_attn=sa, ln_gru=ln).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
                if fp16:
                    p.copy_(p.half().float())
        n = export(net, path, fp16=fp16)
        compare(net, path, f"hidden {H} blocks {blocks} self_attn {int(sa)} ln {int(ln)} {'fp16' if fp16 else 'fp32'}, {n:,} weights")
    with torch.no_grad():                                   # the patch must reach the decision
        o, m = torch.from_numpy(FRAMES[3][0]), torch.from_numpy(FRAMES[3][1])
        a = net.step(o, net.initial_state(N, "cpu"))[1]
        o2 = o.clone(); o2[:, PATCH_AT:] = 0.0
        b = net.step(o2, net.initial_state(N, "cpu"))[1]
    check(float((a - b).abs().max()) > 1e-3, "clearing the patch changes the memory the heads read")

# ---- the same file through the binding's loader: viper_helo_think on a running simulator against PyTorch
net = HeloPolicy().eval() if len(sys.argv) <= 1 else load_helo(sys.argv[1])[0].eval()
export(net, path)
env = lib.HeloVecEnv(16, level=2, island=True, seed=23)
env.load_brain(path)
h = net.initial_state(16, "cpu")
done = np.zeros(16, bool)
same = ties = total = 0
for k in range(60):
    obs, mask = env.observations.copy(), env.masks.copy()
    got = env.brain_actions().copy()
    with torch.no_grad():
        core, h = net.step(torch.from_numpy(obs), h)
        picked = net.act(core, torch.from_numpy(mask), deterministic=True)[0]
        ref = net.logits(core, picked).numpy()
        a = picked.numpy()
    for i in np.nonzero(~done)[0]:
        match = bool((a[i] == got[i]).all())
        same += match; ties += not match and tied(ref[i], a[i], got[i]); total += 1
    _, _, term, trunc = env.step()
    done |= (term | trunc).astype(bool)
check(total > 400 and same + ties == total and ties <= 0.01 * total,
      f"viper_helo_think on a running simulator: same actions {same}/{total}, exact ties {ties}")


def rejected(data, what):
    bad = os.path.join(tmp, "bad.bin")
    open(bad, "wb").write(bytes(data))
    check(not C.viper_nn_load(bad.encode()), f"{what} is rejected at load time")


good = open(path, "rb").read()
for word, bit, what in ((1, 1, "a wrong schema hash"), (7, 1, "a different ownship size"), (13, 1, "a different observation size"),
                        (16, 1, "a different mask size"), (18 + 4, 1, "a different head size"), (6, 8, "mission conditioning")):
    bad = bytearray(good); bad[4 + 4 * word] ^= bit
    rejected(bad, what)
rejected(good[:-2], "a truncated file")
for wrong, what in ((os.path.join(ROOT, "train", "checkpoints", "final", "viper_pilot.bin"), "the jet pilot"),):
    try:
        env.load_brain(wrong)
        check(False, f"{what} is refused")
    except ValueError:
        check(True, f"{what} is refused")
print("HELO C99 PARITY:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

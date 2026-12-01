"""test_sam_nn.py - the ground-defence operator: PyTorch (train/models/sam_policy.py) against the C99 runtime (viper_nn.c) on
observations from the simulator: same logits, memory and greedy masked actions, through the library (viper_sam_think, as a
game or a service calls it) and through the file loader; wrong schema, shapes or flags must fail to load.
usage: python tests/test_sam_nn.py [checkpoint.pt]      (after building bindings/puffer; no argument: random networks)"""
import ctypes
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import SAM_OBS_DIM, SAM_MASK_DIM, SAM_N_LOGITS, SAM_ACT_BINS, SAM_AGENTS  # noqa: E402
from models.sam_policy import SamPolicy, load_sam, head_mask  # noqa: E402
from export_c99 import export  # noqa: E402
import viper_puffer as lib  # noqa: E402
from c99lib import build_nn_library  # noqa: E402

C = build_nn_library()
NB, N_ENVS, DECISIONS = len(SAM_ACT_BINS), 48, 90


def frames():
    """site observations of scripted SEAD and defended ground-attack episodes with the long-reach interceptor, coasting,
    handoff and the radar physics, the ground-attack ones with the optical tracker"""
    envs = [lib.ViperVecEnv(N_ENVS // 2, 1, name, 4, seed=11, num_threads=4) for name in ("sead", "cas")]
    envs[1].set_sam_optics(20000.0); envs[1].set_defended_strike(3, 2)
    for env in envs:
        env.set_sam_doctrine(14); env.set_rf(15, jam_blue_w=1000.0); env.set_sam_external(True); env.reset()
    out = []
    for k in range(DECISIONS):
        if k % 3 == 0:
            both = [env.sam_obs() for env in envs]
            out.append((np.concatenate([o.reshape(-1, SAM_OBS_DIM) for o, _ in both]),
                        np.concatenate([m.reshape(-1, SAM_MASK_DIM) for _, m in both])))
        for env in envs:
            env.set_sam_actions(env.sam_teacher())
            for _ in range(5):
                env.step(env.teacher_actions())
    for env in envs:
        env.close()
    return out


FRAMES = frames()
alive = sum(int(o[:, 30].sum()) for o, _ in FRAMES)
targets = sum(int(m[:, :16].any(1).sum()) for _, m in FRAMES)
launch = sum(int(m[:, 21:53:2].any(1).sum()) for _, m in FRAMES)
print(f"{len(FRAMES)} frames: {alive} live site observations, {targets} with a legal target, {launch} with a legal launch")
optical = sum(int((o[:, 32 + 30:32 + 8 * 32:32] > 0.5).any(1).sum()) for o, _ in FRAMES)
print(f"  {optical} site observations with an optical contact")
assert alive > 200 and targets > 100 and launch > 10 and optical > 20, "the frames do not exercise the interface"
fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}")


def compare(net, path, label):
    nn = C.viper_nn_load(path.encode())
    assert nn, "load failed"
    N = FRAMES[0][0].shape[0]
    h = net.initial_state(N, "cpu"); hc = np.zeros((N, net.hidden), np.float32)
    err = herr = 0.0
    same = total = 0
    for obs, mask in FRAMES:
        rows = np.nonzero(obs[:, 30] > 0.5)[0]                      # live sites
        o, m = torch.from_numpy(obs), torch.from_numpy(mask)
        with torch.no_grad():
            core, h2 = net.step(o, h)
            a, logp = net.act(core, m, deterministic=True)
            ref = net.logits(core, a).numpy()
            again, ent = net.evaluate(core, m, a)
        assert torch.allclose(again, logp, atol=1e-5) and bool((ent >= -1e-6).all()), "act() and evaluate() disagree"
        for b in range(NB):
            assert bool(head_mask(b, m, a[:, 0]).gather(1, a[:, b:b + 1])[rows].all()), "an illegal action was chosen"
        h = h2
        for i in rows:
            logits = np.zeros(SAM_N_LOGITS, np.float32); act = np.zeros(NB + 1, np.int32); act[NB] = 12345
            hi = hc[i].copy()
            C.viper_nn_step(nn, obs[i].ctypes.data, mask[i].ctypes.data, hi.ctypes.data, logits.ctypes.data, act.ctypes.data)
            assert act[NB] == 12345, "more actions written than the interface has"
            hc[i] = hi
            valid = obs[i][32::32] > 0.5
            idx = np.r_[np.nonzero(valid)[0], 16, np.arange(17, SAM_N_LOGITS)]
            if not (act[:NB] == a[i].numpy()).all():
                idx = np.r_[np.nonzero(valid)[0], 16]                 # the later heads follow the earlier choices
            err = max(err, float(np.abs(logits[idx] - ref[i][idx]).max()))
            herr = max(herr, float(np.abs(hi - h[i].numpy()).max()))
            same += int((act[:NB] == a[i].numpy()).all()); total += 1
        dead = np.nonzero(obs[:, 30] <= 0.5)[0]                      # the library skips dead sites: keep the memories alike
        h[dead] = torch.from_numpy(hc[dead])
    check(err < 2e-3 and herr < 2e-4 and same >= 0.995 * total,
          f"{label} ({os.path.getsize(path):,} B): max logit error {err:.2e}, memory {herr:.1e}, same greedy actions {same}/{total}")
    C.viper_nn_free(ctypes.c_void_p(nn))


tmp = tempfile.mkdtemp(prefix="vsam_")
path = os.path.join(tmp, "sam.bin")
torch.manual_seed(3)
if len(sys.argv) > 1:
    net = load_sam(sys.argv[1])[0].eval()
    n = export(net, path, fp16=True)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(p.half().float())
    compare(net, path, f"checkpoint, {n:,} weights, fp16")
else:
    default = sum(p.numel() for p in SamPolicy().parameters())
    check(250_000 <= default <= 400_000, f"the default operator has {default:,} weights")
    # (hidden, residual blocks, self-attention, normalised GRU, float16 file)
    for H, blocks, sa, ln, fp16 in ((192, 0, False, False, True), (192, 0, False, False, False), (256, 1, True, False, True),
                                    (128, 2, False, True, False)):
        net = SamPolicy(hidden_size=H, blocks=blocks, self_attn=sa, ln_gru=ln).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
                if fp16:
                    p.copy_(p.half().float())
        n = export(net, path, fp16=fp16)
        compare(net, path, f"hidden {H} blocks {blocks} self_attn {int(sa)} ln {int(ln)} {'fp16' if fp16 else 'fp32'}, {n:,} weights")

# ---- the same file through the binding's loader: viper_sam_think on a running simulator against PyTorch
net = SamPolicy().eval() if len(sys.argv) <= 1 else load_sam(sys.argv[1])[0].eval()
export(net, path)
env = lib.ViperVecEnv(16, 1, "sead", 4, seed=23, num_threads=4)
env.set_sam_doctrine(14); env.set_sam_external(True); env.reset()
env.load_sam_brain(path)
h = net.initial_state(16 * SAM_AGENTS, "cpu")
done = np.zeros(16, bool)                                             # envs that have restarted: drop out of the comparison
same = total = 0
for k in range(30):
    obs, mask = env.sam_obs()
    obs, mask = obs.reshape(-1, SAM_OBS_DIM), mask.reshape(-1, SAM_MASK_DIM)
    got = env.sam_brain_actions().reshape(-1, NB)
    with torch.no_grad():
        core, h = net.step(torch.from_numpy(obs), h)
        a = net.act(core, torch.from_numpy(mask), deterministic=True)[0].numpy()
    rows = (obs[:, 30] > 0.5) & ~np.repeat(done, SAM_AGENTS)
    same += int((a[rows] == got[rows]).all(1).sum()); total += int(rows.sum())
    for _ in range(5):
        _, _, term, trunc = env.step(env.teacher_actions())
        done |= (term | trunc).astype(bool)
env.close()
check(total > 200 and same >= 0.995 * total, f"viper_sam_think on a running simulator: same actions {same}/{total}")


def rejected(data, what):
    bad = os.path.join(tmp, "bad.bin")
    open(bad, "wb").write(bytes(data))
    check(not C.viper_nn_load(bad.encode()), f"{what} is rejected at load time")


good = open(path, "rb").read()
for word, bit, what in ((1, 1, "a wrong schema hash"), (7, 1, "a different ownship size"), (13, 1, "a different observation size"),
                        (16, 1, "a different mask size"), (18 + 1, 1, "a different head size"), (6, 8, "mission conditioning"),
                        (6, 2, "a pilot-only head flag")):
    bad = bytearray(good); bad[4 + 4 * word] ^= bit
    rejected(bad, what)
rejected(good[:-2], "a truncated file")
rejected(good[:4 + 4 * 19], "a file cut inside the header")
try:
    env = lib.ViperVecEnv(2, 1, "sead", 2, seed=1, num_threads=1)
    env.load_sam_brain(os.path.join(ROOT, "train", "checkpoints", "final", "viper_pilot.bin"))
    check(False, "the pilot brain is refused as an operator")
except ValueError:
    check(True, "the pilot brain is refused as an operator")
print("SAM C99 PARITY:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

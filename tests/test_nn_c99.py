"""test_nn_c99.py - PyTorch brain versus the C99 runtime (viper_nn.dll): same observations, masks and recurrent state give the
same logits and the same greedy masked actions, stage by stage (entity tokens, ownship encoding, attention context, GRU state,
mission conditioning, each residual block); a corrupted schema hash, shape declaration or flag must fail to load.  Builds the
DLL itself.
usage: python tests/test_nn_c99.py [checkpoint.pt]      (no argument: randomly weighted networks of every shape)
With a checkpoint: the checkpoint as exported, then widened to read the observation extension with zero weights (VNN5), then
also given mission conditioning and self-attention at their zero start: each must choose exactly the actions of the original."""
import ctypes
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import OBS_DIM, BASE_OBS_DIM, MASK_DIM, NB, N_LOGITS, N_TGT, N_SLOTS, OWN_DIM, ENT_DIM, ACT_BINS  # noqa: E402
from models.entity_attention import ViperPolicy, load_policy, widen_for_ext  # noqa: E402
from export_c99 import export  # noqa: E402
from viper_puffer import ViperVecEnv  # noqa: E402

tmp = tempfile.mkdtemp(prefix="vnn_")
dll_path = os.path.join(ROOT, "build", "viper_nn.dll" if os.name == "nt" else "libviper_nn.so")
os.makedirs(os.path.join(ROOT, "build", "o_nn"), exist_ok=True)
if os.name != "nt":                                   # Linux (ARC): the same library with the system C compiler
    srcs = [os.path.join(ROOT, "core", "src", f) for f in sorted(os.listdir(os.path.join(ROOT, "core", "src"))) if f.endswith(".c")]
    cc = os.environ.get("CC", "cc")
    r = subprocess.run([cc, "-O2", "-std=c11", "-mavx2", "-mfma", "-shared", "-fPIC", "-I", os.path.join(ROOT, "core", "include")] + srcs + ["-lm", "-o", dll_path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:]); raise SystemExit("shared library build failed")
bat = os.path.join(tmp, "b.bat")
with open(bat, "w") as f:
    f.write(f'@echo off\ncall "{os.path.join(ROOT, "tools", "vcvars.bat")}" || exit /b 1\n')
    srcs = " ".join(f"core\\src\\{n}" for n in sorted(os.listdir(os.path.join(ROOT, "core", "src"))) if n.endswith(".c"))
    f.write(f'cl /nologo /LD /std:c11 /O2 /fp:precise /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /Icore\\include {srcs} /Fobuild\\o_nn\\ /Fe:build\\viper_nn.dll '
            '/link /EXPORT:viper_nn_load /EXPORT:viper_nn_step /EXPORT:viper_nn_free /EXPORT:viper_nn_hidden\n')
r = subprocess.run(["cmd", "/c", bat], cwd=ROOT, capture_output=True, text=True) if os.name == "nt" else subprocess.CompletedProcess([], 0)
if r.returncode != 0:
    print(r.stdout[-3000:]); raise SystemExit("DLL build failed")
C = ctypes.CDLL(dll_path)
C.viper_nn_load.restype = ctypes.c_void_p; C.viper_nn_load.argtypes = [ctypes.c_char_p]
C.viper_nn_step.argtypes = [ctypes.c_void_p] * 6
C.viper_nn_step_traced.argtypes = [ctypes.c_void_p] * 7
C.viper_nn_step_layers.argtypes = [ctypes.c_void_p] * 7

_H = open(os.path.join(ROOT, "core", "include", "viper_nn.h")).read()
MAX_D, MAX_O, MAX_H, MAX_BLOCKS = (int(re.search(rf"#define {k} (\d+)", _H).group(1))
                                   for k in ("VNN_MAX_D", "VNN_MAX_O", "VNN_MAX_H", "VNN_MAX_BLOCKS"))
LAYER_FLOATS = N_SLOTS * MAX_D + MAX_O + MAX_D + MAX_H + MAX_BLOCKS * MAX_H + MAX_H      # ViperNNLayers
LAYER_TOL = 2e-4

# realistic observations from the simulator (every mission, so the extension block is exercised)
env = ViperVecEnv(48, 1, "mixed", 3, seed=5, num_threads=4)
env.reset()
frames = []
for s in range(60):
    env.step(env.teacher_actions())
    if s % 6 == 0:
        frames.append((env.observations.copy(), env.masks.copy()))
cas = ViperVecEnv(48, 1, "cas", 2, seed=7, num_threads=4)
cas.reset()
for s in range(24):
    cas.step(cas.teacher_actions())
    if s % 6 == 5:
        frames.append((cas.observations.copy(), cas.masks.copy()))
assert np.abs(frames[-1][0][:, BASE_OBS_DIM + 7:]).max() > 0, "no ground-attack release inputs in the frames"
fails = 0
torch.manual_seed(3)
CHECKPOINT = sys.argv[1] if len(sys.argv) > 1 else None


def split_layers(buf, d, o, h, blocks):
    at = 0
    tokens = buf[at:at + N_SLOTS * MAX_D].reshape(N_SLOTS, MAX_D)[:, :d]; at += N_SLOTS * MAX_D
    own = buf[at:at + MAX_O][:o]; at += MAX_O
    context = buf[at:at + MAX_D][:d]; at += MAX_D
    hidden = buf[at:at + MAX_H][:h]; at += MAX_H
    block = buf[at:at + MAX_BLOCKS * MAX_H].reshape(MAX_BLOCKS, MAX_H)[:blocks, :h]; at += MAX_BLOCKS * MAX_H
    conditioned = buf[at:at + MAX_H][:h]
    return {"tokens": tokens, "own": own, "context": context, "hidden": hidden, "blocks": block, "conditioned": conditioned}


def compare(net, path, label, want_magic, reference=None):
    """one network: the C file at `path` against PyTorch on every frame; reference: greedy actions it must also reproduce"""
    global fails
    nn = C.viper_nn_load(path.encode())
    assert nn, "load failed"
    N, T = 48, len(frames)
    h = net.initial_state(N, "cpu"); hc = np.zeros((N, net.hidden), np.float32)
    maxerr, same, total = 0.0, 0, 0
    layer_err = {}
    actions = []
    for t in range(T):
        o = torch.from_numpy(frames[t][0]); m = torch.from_numpy(frames[t][1])
        with torch.no_grad():
            f = net.encode(o)
            core, h = net.step(o, h)
            ref_layers = {"tokens": f["E"], "own": f["o"], "context": net.last_context, "hidden": h}
            z, blocks = h, []
            if net.film is not None:
                g, b = net.film(net.mission_of(o)).chunk(2, dim=-1)
                z = h * (1.0 + g) + b
                ref_layers["conditioned"] = z
            for blk in net.trunk_blocks:
                z = blk(z); blocks.append(z)
            a, _ = net.act(core, m, deterministic=True)
            hh, E = core
            lt = net._tgt_logits(hh, E)
            off = torch.tensor([0] + [sum(ACT_BINS[1:b]) for b in range(1, NB)])
            hot = torch.nn.functional.one_hot((off[1:] + a[:, 1:]).clamp(max=65), 66).sum(1)[:, :63].float()
            lh = net._head_logits(hh, E, a[:, 0], hot)
            ref = torch.cat([lt, lh], dim=-1).numpy()
        actions.append(a.numpy())
        for i in range(N):
            logits = np.zeros(N_LOGITS, np.float32); act = np.zeros(NB, np.int32)
            hi = hc[i].copy()
            C.viper_nn_step(nn, frames[t][0][i].ctypes.data, frames[t][1][i].ctypes.data, hi.ctypes.data, logits.ctypes.data, act.ctypes.data)
            traced_h = hc[i].copy()
            traced_logits = np.empty_like(logits)
            traced_act = np.empty_like(act)
            # ViperNetTrace: counts, observation, encoder, hidden, delta, probabilities, action.
            trace = ctypes.create_string_buffer(
                4 * (2 + frames[t][0][i].size + MAX_O + MAX_H + MAX_H + N_LOGITS + NB))
            C.viper_nn_step_traced(nn, frames[t][0][i].ctypes.data, frames[t][1][i].ctypes.data,
                                   traced_h.ctypes.data, traced_logits.ctypes.data, traced_act.ctypes.data,
                                   ctypes.addressof(trace))
            assert (traced_act.tobytes(), traced_logits.tobytes(), traced_h.tobytes()) == (
                act.tobytes(), logits.tobytes(), hi.tobytes()), "Trace changed inference"
            buf = np.zeros(LAYER_FLOATS, np.float32)
            lh_, ll, la = hc[i].copy(), np.empty_like(logits), np.empty_like(act)
            C.viper_nn_step_layers(nn, frames[t][0][i].ctypes.data, frames[t][1][i].ctypes.data, lh_.ctypes.data, ll.ctypes.data,
                                   la.ctypes.data, buf.ctypes.data)
            assert (la.tobytes(), ll.tobytes(), lh_.tobytes()) == (act.tobytes(), logits.tobytes(), hi.tobytes()), "layer dump changed inference"
            got = split_layers(buf, net.d, net.o, net.hidden, net.blocks)
            for name in ("tokens", "own", "context", "hidden") + (("conditioned",) if net.film is not None else ()):
                want = ref_layers[name][i].float().numpy()
                layer_err[name] = max(layer_err.get(name, 0.0), float(np.abs(got[name] - want).max()))
            for k in range(net.blocks):
                layer_err[f"block{k}"] = max(layer_err.get(f"block{k}", 0.0), float(np.abs(got["blocks"][k] - blocks[k][i].numpy()).max()))
            hc[i] = hi
            valid = frames[t][0][i][OWN_DIM:BASE_OBS_DIM:ENT_DIM] > 0.5
            cmp_idx = np.r_[np.nonzero(valid)[0], 16, np.arange(N_TGT, N_LOGITS - 3)]
            maxerr = max(maxerr, float(np.abs(logits[cmp_idx] - ref[i][cmp_idx]).max()))
            same += int((act == a[i].numpy()).all()); total += 1
    actions_match = same == total if CHECKPOINT else same >= 0.995 * total
    magic = open(path, "rb").read(4).decode()
    ok = maxerr < 2e-3 and actions_match and magic == want_magic and max(layer_err.values()) < LAYER_TOL
    if reference is not None:
        against = int(sum((x == y).all(1).sum() for x, y in zip(actions, reference)))
        ok = ok and against == total
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {label} ({magic}, {os.path.getsize(path):,} B): max logit error {maxerr:.2e}, identical greedy "
          f"actions {same}/{total}" + ("" if reference is None else f", same actions as the original {against}/{total}"))
    print("  layers, max error: " + ", ".join(f"{k} {v:.1e}" for k, v in layer_err.items()))
    C.viper_nn_free(ctypes.c_void_p(nn))
    return actions


path = os.path.join(tmp, "n.bin")
if CHECKPOINT:
    net = load_policy(CHECKPOINT, "cpu")[0].eval()
    n = export(net, path)
    original = compare(net, path, f"checkpoint, hidden {net.hidden}, blocks {net.blocks}, {n:,} weights",
                       "VNN5" if net.ext else open(path, "rb").read(4).decode())
    if not net.ext:
        wide = widen_for_ext(net).eval()
        path = os.path.join(tmp, "wide.bin")
        n = export(wide, path)
        compare(wide, path, f"the same, widened to read the extension, {n:,} weights", "VNN5", reference=original)
        grown = ViperPolicy.from_config({**wide.config(), "film": True, "self_attn": True}).eval()
        missing, unexpected = grown.load_state_dict(wide.state_dict(), strict=False)
        assert not unexpected and all(k.startswith(("film.", "sq.", "sk.", "sv.", "so.")) for k in missing)
        grown.radar_head, grown.commit_head = wide.radar_head, wide.commit_head
        n = export(grown, path)
        compare(grown, path, f"and given mission conditioning and self-attention at zero, {n:,} weights", "VNN5", reference=original)
else:
    # (width, self_attn, hidden_size, residual blocks, float16 file, reads the extension, force v5, conditioning, norm GRU)
    CASES = ((1.0, False, None, 0, False, False, False, False, False), (1.0, True, None, 0, False, False, False, False, False),
             (0.5, False, None, 0, False, False, False, False, False), (2.0, False, None, 0, False, False, False, False, False),
             (1.0, False, 384, 2, False, False, False, False, False), (1.0, True, 256, 1, True, False, False, False, False),
             (2.0, True, 512, 2, True, False, False, False, False), (1.0, False, None, 0, False, True, False, False, False),
             (1.0, True, 192, 1, True, True, False, False, False), (1.0, False, 192, 1, False, False, True, False, False),
             (1.0, False, 192, 1, False, True, False, True, False), (1.0, False, None, 0, False, True, False, True, False),
             (1.0, False, 192, 1, False, False, False, False, True), (1.0, True, 192, 1, False, True, False, True, True),
             (2.0, False, 512, 2, True, True, False, True, True))
    for width, sa, hs, blocks, fp16, ext, v5, film, ln in CASES:
        net = ViperPolicy("brain", width=width, self_attn=sa, hidden_size=hs, blocks=blocks, ext=ext, film=film, ln_gru=ln).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        if fp16:                                       # the reference uses the weights the file stores
            with torch.no_grad():
                for p in net.parameters():
                    p.copy_(p.half().float())
        n = export(net, path, fp16=fp16, v5=v5)
        magic = "VNN5" if ext or v5 or ln else ("VNN4" if fp16 or blocks or net.hidden != int(128 * width) else "VNN3")
        compare(net, path, f"width {width} self_attn {sa} hidden {net.hidden} blocks {blocks} {'fp16' if fp16 else 'fp32'} "
                f"ext {int(ext)} film {int(film)} ln {int(ln)}, {n:,} weights", magic)


def rejected(data, what):
    global fails
    p2 = os.path.join(tmp, "bad.bin"); open(p2, "wb").write(bytes(data))
    ok = not C.viper_nn_load(p2.encode())
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what} is rejected at load time")


bad = bytearray(open(path, "rb").read()); bad[8] ^= 0xFF
rejected(bad, "a wrong schema hash")
v5net = ViperPolicy("brain", ext=True).eval()
export(v5net, path)
for word, what in ((11, "a different extension version"), (12, "a different extension size"), (18 + 3, "a different action head size")):
    bad = bytearray(open(path, "rb").read()); bad[4 + 4 * word] ^= 0x01
    rejected(bad, what)
bad = bytearray(open(path, "rb").read()); bad[4 + 4 * 6] ^= 0x20
rejected(bad, "an undefined flag")
print("C99 PARITY:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

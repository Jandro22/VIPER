"""test_nn_c99.py - PyTorch brain versus the C99 runtime (viper_nn.dll): same observations, masks and recurrent state give the
same logits and the same greedy masked actions; a corrupted schema hash must fail to load.  Builds the DLL itself.
usage: python tests/test_nn_c99.py [checkpoint.pt]      (no argument: randomly weighted networks of every shape)"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import OBS_DIM, MASK_DIM, NB, N_LOGITS, N_TGT, ACT_BINS  # noqa: E402
from models.entity_attention import ViperPolicy, load_policy  # noqa: E402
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
    srcs = " ".join(f"core\\src\\viper_{n}.c" for n in "acmi aero autopilot campaign dlz env fcc flcs fpec gear live mouseaim nn physics scenarios sensors terrain traffic weapons".split())
    f.write(f'cl /nologo /LD /std:c11 /O2 /fp:precise /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /Icore\\include {srcs} /Fobuild\\o_nn\\ /Fe:build\\viper_nn.dll '
            '/link /EXPORT:viper_nn_load /EXPORT:viper_nn_step /EXPORT:viper_nn_free /EXPORT:viper_nn_hidden\n')
r = subprocess.run(["cmd", "/c", bat], cwd=ROOT, capture_output=True, text=True) if os.name == "nt" else subprocess.CompletedProcess([], 0)
if r.returncode != 0:
    print(r.stdout[-3000:]); raise SystemExit("DLL build failed")
C = ctypes.CDLL(dll_path)
C.viper_nn_load.restype = ctypes.c_void_p; C.viper_nn_load.argtypes = [ctypes.c_char_p]
C.viper_nn_step.argtypes = [ctypes.c_void_p] * 6
C.viper_nn_step_traced.argtypes = [ctypes.c_void_p] * 7

# realistic observations from the simulator
env = ViperVecEnv(48, 1, "mixed", 3, seed=5, num_threads=4)
env.reset()
frames = []
for s in range(60):
    env.step(env.teacher_actions())
    if s % 6 == 0:
        frames.append((env.observations.copy(), env.masks.copy()))
obs = np.concatenate([f[0] for f in frames]); mask = np.concatenate([f[1] for f in frames])
fails = 0
torch.manual_seed(3)
CHECKPOINT = sys.argv[1] if len(sys.argv) > 1 else None
import re
_H = open(os.path.join(ROOT, "core", "include", "viper_nn.h")).read()
MAX_O, MAX_H = (int(re.search(rf"#define {k} (\d+)", _H).group(1)) for k in ("VNN_MAX_O", "VNN_MAX_H"))
# (width, self_attn, hidden_size, residual blocks, float16 file): the first four are the VNN3 shapes, the rest VNN4
CASES = ((1.0, False, None, 0, False), (1.0, True, None, 0, False), (0.5, False, None, 0, False), (2.0, False, None, 0, False),
         (1.0, False, 384, 2, False), (1.0, True, 256, 1, True), (2.0, True, 512, 2, True))
for width, sa, hs, blocks, fp16 in (((None, None, None, 0, False),) if CHECKPOINT else CASES):
    if CHECKPOINT:
        net = load_policy(CHECKPOINT, "cpu")[0].eval()
        width, sa, hs, blocks = net.width, net.self_attn, net.hidden, net.blocks
    else:
        net = ViperPolicy("brain", width=width, self_attn=sa, hidden_size=hs, blocks=blocks).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
    if fp16:                                       # the reference uses the weights the file stores
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(p.half().float())
    path = os.path.join(tmp, "n.bin")
    n = export(net, path, fp16=fp16)
    nn = C.viper_nn_load(path.encode())
    assert nn, "load failed"
    N, T = 48, len(frames)
    h = net.initial_state(N, "cpu"); hc = np.zeros((N, net.hidden), np.float32)
    maxerr, same, total = 0.0, 0, 0
    for t in range(T):
        o = torch.from_numpy(frames[t][0]); m = torch.from_numpy(frames[t][1])
        with torch.no_grad():
            core, h = net.step(o, h)
            a, _ = net.act(core, m, deterministic=True)
            _, _, tables = net.evaluate(core, m, a)
            hh, E = core
            prefix_logits = None
            lt = net._tgt_logits(hh, E)
            off = torch.tensor([0] + [sum(ACT_BINS[1:b]) for b in range(1, NB)])
            hot = torch.nn.functional.one_hot((off[1:] + a[:, 1:]).clamp(max=65), 66).sum(1)[:, :63].float()
            lh = net._head_logits(hh, E, a[:, 0], hot)
            ref = torch.cat([lt, lh], dim=-1).numpy()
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
            hc[i] = hi
            valid = frames[t][0][i][171:171 + 16 * 91:91] > 0.5
            cmp_idx = np.r_[np.nonzero(valid)[0], 16, np.arange(N_TGT, N_LOGITS - 3)]
            maxerr = max(maxerr, float(np.abs(logits[cmp_idx] - ref[i][cmp_idx]).max()))
            same += int((act == a[i].numpy()).all()); total += 1
    actions_match = same == total if CHECKPOINT else same >= 0.995 * total
    ok = maxerr < 2e-3 and actions_match
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] width {width} self_attn {sa} hidden {net.hidden} blocks {net.blocks} {'fp16' if fp16 else 'fp32'} "
          f"({open(path, 'rb').read(4).decode()}, {os.path.getsize(path):,} B): {n:,} exported weights, max logit error {maxerr:.2e}, identical greedy actions {same}/{total}")
    print(f"  trace on/off: bit-identical actions, logits and recurrent state {total}/{total}")
    C.viper_nn_free(ctypes.c_void_p(nn))
bad = bytearray(open(path, "rb").read()); bad[8] ^= 0xFF
p2 = os.path.join(tmp, "bad.bin"); open(p2, "wb").write(bytes(bad))
rej = not C.viper_nn_load(p2.encode())
fails += not rej
print(f"[{'PASS' if rej else 'FAIL'}] a wrong schema hash is rejected at load time")
print("C99 PARITY:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

"""diag_three_way.py - CPU binding (A) vs the SAME generated source run on the host (B, viper_cuda_env.dll host path) vs the GPU (C).
All three get the CPU binding's policy actions (exp3a-style closed loop on A). Reports reward-sign flips between each pair, localising a CPU/GPU gap to
compiler/flags (A vs B) or to device execution (B vs C). usage: python train/diag_three_way.py ckpt.pt --scenario sead"""
import argparse, ctypes, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer")); sys.path.insert(0, HERE)
from common import ViperVecEnv, ViperNet
from gpu_env import _lib, SCENARIOS, OBS_DIM, PRIV_DIM
from models.entity_attention import sample_actions
import viper_binding as vb
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--scenario", default="sead"); ap.add_argument("--level", type=int, default=2)
ap.add_argument("--envs", type=int, default=512); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--ticks", type=int, default=3100); ap.add_argument("--dr", type=float, default=0.0)
a = ap.parse_args(); N = a.envs
d = _lib(); d.viper_cuda_env_step_host.argtypes = [ctypes.c_void_p, ctypes.c_int]
d.viper_cuda_env_bind_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
SZ = d.viper_cuda_env_sizeof()
A = ViperVecEnv(N, 1, a.scenario, a.level, seed=a.seed); vb.set_dr_scale(A._h, a.dr, 1)
host = np.zeros((N, SZ), np.uint8); d.viper_cuda_env_init_host(host.ctypes.data, N, a.seed, 1, SCENARIOS[a.scenario], a.level)
# dr reset on the host copies, then B/C start from the identical bytes
hb = host.copy()
def hb_bind(buf):
    obs = np.zeros((N, OBS_DIM), np.float32); act = np.zeros((N, 7), np.int32); rew = np.zeros(N, np.float32); te = np.zeros(N, np.uint8); tr = np.zeros(N, np.uint8)
    fo = np.zeros((N, OBS_DIM), np.float32); fp = np.zeros((N, PRIV_DIM), np.float32)
    d.viper_cuda_env_bind_host(buf.ctypes.data, N, 1, obs.ctypes.data, act.ctypes.data, rew.ctypes.data, te.ctypes.data, tr.ctypes.data, fo.ctypes.data, fp.ctypes.data)
    return obs, act, rew, te, tr, (fo, fp)
# apply dr_scale to B/C: set the field through the existing GPU path (reset=True) for C, and mirror by stepping nothing: use identical host bytes for both
from gpu_env import GpuVecEnv
C = GpuVecEnv(N, a.scenario, a.level, seed=a.seed); C.set_dr_scale(a.dr, reset=True)
Bobs = Bact = Brew = Bte = Btr = None
# B must start from the same post-reset state as C: copy C's device bytes to the host buffer
hb = C.envs.cpu().numpy().copy()
Bobs, Bact, Brew, Bte, Btr, keep = hb_bind(hb)
sd = torch.load(a.ckpt, map_location="cuda", weights_only=False); sd = sd["model"] if "model" in sd else sd
net = ViperNet.from_state_dict(sd).cuda(); net.load_state_dict(sd); net.eval(); h = net.initial_state(N, "cuda")
DBG = 32
d.viper_cuda_env_debug.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]; d.viper_cuda_env_debug_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
buf_c = torch.zeros(N, DBG, device='cuda'); buf_b = np.zeros((N, DBG), np.float32); first_dbg = np.full(N, -1); snap = {}
first = {k: np.full(N, -1) for k in "ABC"}; rew = {k: np.zeros(N) for k in "ABC"}
for t in range(a.ticks):
    oc = torch.from_numpy(np.asarray(A.observations)).cuda()
    with torch.no_grad(): lg, h = net.step(oc, h)
    act = sample_actions(lg, True)[0].int(); an = act.cpu().numpy().astype(np.int32)
    o, r, te, tr = A.step(an)
    Bact[:] = an; d.viper_cuda_env_step_host(hb.ctypes.data, N)
    C.act.copy_(act); C.step()
    d.viper_cuda_env_debug(C.envs.data_ptr(), N, buf_c.data_ptr(), ctypes.c_void_p(C.stream)); d.viper_cuda_env_debug_host(hb.ctypes.data, N, buf_b.ctypes.data); torch.cuda.synchronize()
    bc = buf_c.cpu().numpy(); diff = (np.abs(bc - buf_b)[:, :22] > 1e-6).any(1) & (first_dbg < 0) & (buf_b[:, 22] == bc[:, 22])
    for i in np.nonzero(diff)[0]:
        first_dbg[i] = t; snap[int(i)] = (t, buf_b[i].copy(), bc[i].copy())
    for k, dn, rw in (("A", (te | tr).astype(bool), r), ("B", (Bte | Btr).astype(bool), Brew), ("C", ((C.term | C.trunc) > 0).cpu().numpy(), C.rew.cpu().numpy())):
        m = dn & (first[k] < 0); first[k][m] = t; rew[k][m] = rw[m]
    if all((first[k] >= 0).all() for k in "ABC"): break
win = {k: rew[k] > 0.5 for k in "ABC"}; ok = {k: first[k] >= 0 for k in "ABC"}
names = ["sam_msl", "harm", "amraam", "other_msl"] + [f"sam{s_}.{f_}" for s_ in range(3) for f_ in ("alive", "state", "missiles", "target")] + ["hp", "alive", "n_harm", "wpn_cd", "sel_t", "radar_on", "tick", "dist_sam0", "dist_sam1", "agl", "sam0.dwell", "sam1.dwell", "sam0.blink_left", "sam0.timer", "sam0.blink_off", "sam0.range_mult"]
fd = first_dbg[first_dbg >= 0]
print(f"discrete-state (missiles/SAM/health/weapon timers) B-vs-C divergence: {len(fd)}/{N} envs, first tick min {fd.min() if len(fd) else None} median {int(np.median(fd)) if len(fd) else None}")
from collections import Counter
cnt = Counter()
for i, (t, vb_, vc_) in snap.items():
    for k in range(22):
        if abs(vb_[k] - vc_[k]) > 1e-6: cnt[names[k]] += 1
print("  first-differing fields (count over envs):", dict(cnt.most_common(8)))
for i, (t, vb_, vc_) in list(snap.items())[:4]:
    print(f"  env {i} tick {t}: " + ", ".join(f"{names[k]} host {vb_[k]:.9g} gpu {vc_[k]:.9g}" for k in range(22) if abs(vb_[k] - vc_[k]) > 1e-6) + " | context: " + ", ".join(f"{names[k]} {vb_[k]:.9g}/{vc_[k]:.9g}" for k in range(23, 32)))
print(f"{os.path.basename(a.ckpt)} {a.scenario} dr {a.dr}: first-episode wins A(cpu binding) {win['A'][ok['A']].sum()}/{ok['A'].sum()}  B(host generated) {win['B'][ok['B']].sum()}/{ok['B'].sum()}  C(gpu) {win['C'][ok['C']].sum()}/{ok['C'].sum()}")
for x, y in (("A", "B"), ("B", "C"), ("A", "C")):
    both = ok[x] & ok[y]; print(f"  {x} vs {y}: {x}-win/{y}-loss {int((win[x] & ~win[y] & both).sum())}, {y}-win/{x}-loss {int((win[y] & ~win[x] & both).sum())}")

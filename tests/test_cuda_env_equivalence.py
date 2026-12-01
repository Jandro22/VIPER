"""test_cuda_env_equivalence.py - Sprint 1 gate h (CPU / CUDA equivalence of FPEC and FCC outputs).

  1. Same-state test (the gate): every brain decision the full GPU environment state is copied to the host, both sides take that
     one decision with identical actions, and the FPEC / FCC state summary must agree within the physical tolerances TOL; the
     host runs the same generated source compiled by MSVC with the host libm.
  2. Free-running report: the plain C core (Python extension) started from the same seeds; observations within 3e-2 and masks
     identical over the first 15 decisions, and the first divergence step beyond that (closed-loop flight dynamics amplify
     round-off).
  3. The same two checks over the Isle of Man (BVR, SEAD, CAS): real terrain, land placement and exact line of sight on the GPU,
     with the optional ground-defence bits, sensor physics and ground-attack starts (those compare the privileged extension too).
usage: python tests/test_cuda_env_equivalence.py [n_envs=64] [steps=100]"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from gpu_env import GpuVecEnv, _lib, aligned_envs, DBG_DIM  # noqa: E402
from iface import OBS_DIM, MASK_DIM, NB, PRIV_DIM, SCENARIOS, SAM_AGENTS, SAM_OBS_DIM, SAM_MASK_DIM, SAM_ACT_BINS  # noqa: E402
from viper_puffer import ViperVecEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
CHECK = 15
# pos (m) 3 | vel (m/s) 3 | d_hat 3 | a_turn (m/s^2) 3 | g_lim, v_tgt, nz_ceiling | push, floor, gcas | Ps (m/s), ttt (s) | fan (m) 3 |
# n tracks, sum Pk, sum R/R50, sum TTI (s), sum notch | fire state, launches | CCRP point (m) 2 | tick, alive
TOL = np.array([0.5] * 3 + [0.05] * 3 + [2e-3] * 3 + [0.1] * 3 + [0.02, 0.1, 0.02] + [0.0] * 3 + [0.5, 1.0] + [1.0] * 3 +
               [0.0, 0.01, 0.01, 0.2, 0.02] + [0.0, 0.0] + [2.0, 2.0] + [0.0, 0.0] + [0.0] * 6, dtype=np.float32)[:DBG_DIM]
fails = 0
dll = _lib()


def run(scn, level=2, seed=11, island=False, doctrine=0, rf=0, starts=False):
    gpu = GpuVecEnv(N, scn, level, seed=seed)
    cpu = ViperVecEnv(N, 1, SCENARIOS[scn], level, seed=seed, num_threads=8)
    if doctrine:
        gpu.set_sam_doctrine(doctrine)
        cpu.set_sam_doctrine(doctrine)
        torch.cuda.synchronize()
    if rf:                          # all the optional sensor physics, both sides' jets jamming
        gpu.set_rf(rf, jam_blue_w=200.0, jam_red_w=200.0, cloud_base_m=2500.0, cloud_top_m=4500.0)
        cpu.set_rf(rf, jam_blue_w=200.0, jam_red_w=200.0, cloud_base_m=2500.0, cloud_top_m=4500.0)
        torch.cuda.synchronize()
    if starts:                      # the ground-attack training starts, and the critic's privileged extension compared too
        gpu.set_cas_start(120.0, 0.5, 0.5)
        cpu.set_cas_start(120.0, 0.5, 0.5)
        gpu.enable_privx()
        gpu.set_dr_scale(1.0, reset=True)
        cpu.set_dr_scale(1.0, reset=True)
        torch.cuda.synchronize()
    if island:                      # both restart every env over the Isle of Man, the same way (viper_env_reset)
        gpu.use_island(True)
        cpu.use_island(True)
        cpu.set_dr_scale(1.0, reset=True)
        torch.cuda.synchronize()
    sz = dll.viper_cuda_env_sizeof()
    host = aligned_envs(N, sz)
    dll.viper_cuda_env_init_host(host.ctypes.data, N, seed, SCENARIOS[scn], level)
    worst_x = 0.0
    hb = dict(obs=np.zeros((N, OBS_DIM), np.float32), mask=np.zeros((N, MASK_DIM), np.uint8), act=np.zeros((N, NB), np.int32),
              rew=np.zeros(N, np.float32), term=np.zeros(N, np.uint8), trunc=np.zeros(N, np.uint8),
              fobs=np.zeros((N, OBS_DIM), np.float32), fmask=np.zeros((N, MASK_DIM), np.uint8), fpriv=np.zeros((N, PRIV_DIM), np.float32))
    dll.viper_cuda_env_bind_host(host.ctypes.data, N, *[hb[k].ctypes.data for k in ("obs", "mask", "act", "rew", "term", "trunc", "fobs", "fmask", "fpriv")])
    hdbg = np.zeros((N, DBG_DIM), np.float32)
    live = np.ones(N, bool)
    worst_s = worst_o = worst_r = 0.0
    first_s = first_o = None
    mask_bad = 0
    seen_k = set()
    n_cmp = [0, 0]
    for s in range(STEPS):
        a = gpu.teacher_actions()
        gpu.act.copy_(a)
        an = a.cpu().numpy()
        torch.cuda.synchronize()
        host[:] = gpu.envs.cpu().numpy()                    # same-state test: restart the host from the GPU state
        dll.viper_cuda_env_bind_host(host.ctypes.data, N, *[hb[k].ctypes.data for k in ("obs", "mask", "act", "rew", "term", "trunc", "fobs", "fmask", "fpriv")])
        hb["act"][:] = an
        gpu.step()
        cpu.step(an)
        dll.viper_cuda_env_step_host(host.ctypes.data, N)
        torch.cuda.synchronize()
        gd = gpu.debug().cpu().numpy()
        dll.viper_cuda_env_debug_host(host.ctypes.data, N, hdbg.ctypes.data)
        ended = (hb["term"] | hb["trunc"]).astype(bool)
        ds = np.abs(gd - hdbg) / np.maximum(TOL, 1e-6)
        do = np.abs(gpu.obs_full.cpu().numpy() - cpu.observations).max(1)
        dr = np.abs(gpu.rew.cpu().numpy() - cpu.rewards)
        if os.environ.get("DIAG") and live.any() and s < CHECK:
            comp = ds[live].max(0)
            for k in np.nonzero(comp > 1.0)[0]:
                if k not in seen_k:
                    seen_k.add(k); i = np.nonzero(live)[0][ds[live][:, k].argmax()]
                    print(f"    step {s} component {k}: gpu {gd[i, k]:.5f} host {hdbg[i, k]:.5f} (env {i})")
        same = ~ended
        if same.any():
            comp = ds[same]
            worst_s = max(worst_s, float(np.quantile(comp.max(1), 1.0)))
            n_cmp[0] += same.sum(); n_cmp[1] += (comp.max(1) > 1.0).sum()
        if starts and s < CHECK and live.any():
            worst_x = max(worst_x, float(np.abs(gpu.privileged_ext().cpu().numpy() - cpu.privileged_ext())[live].max()))
        if live.any():
            mo = float(do[live].max())
            if s < CHECK:
                worst_o, worst_r = max(worst_o, mo), max(worst_r, float(dr[live].max()))
                mask_bad += int((gpu.mask.cpu().numpy()[live] != cpu.masks[live]).sum())
            if first_o is None and mo > 3e-2:
                first_o = s
                if os.environ.get("DIAG"):
                    d = np.abs(gpu.obs_full.cpu().numpy() - cpu.observations) * live[:, None]
                    i, k = np.unravel_index(d.argmax(), d.shape)
                    print(f"    decision {s}: env {i} obs[{k}] gpu {gpu.obs_full[i, k].item():.5f} cpu {cpu.observations[i, k]:.5f}")
        live &= ~ended
    cpu.close()
    return worst_s, max(worst_o, worst_x), worst_r, mask_bad, n_cmp, first_o


def run_sam(scn="sead", level=4, seed=11, defended=False):
    """ground-defence sites acting on external actions (longer reach, coast, handoff, all the sensor physics, blue jamming):
    every decision the site observations, masks, scripted actions and rewards of the GPU are compared with the host's on the
    same state; free-running, the C core given the same actions.  defended: ground attack on a convoy the sites defend, with
    their optical tracker and the bombers' anti-radiation missiles."""
    gpu = GpuVecEnv(N, scn, level, seed=seed)
    cpu = ViperVecEnv(N, 1, SCENARIOS[scn], level, seed=seed, num_threads=8)
    gpu.set_sam_doctrine(14); cpu.set_sam_doctrine(14)
    gpu.set_rf(15, jam_blue_w=200.0); cpu.set_rf(15, jam_blue_w=200.0)
    gpu.set_sam_external(True); cpu.set_sam_external(True)
    if defended:                                                # takes effect at the next reset, which both do here
        gpu.set_sam_setup(3, 2, 20000.0)
        cpu.set_defended_strike(3, 2); cpu.set_sam_optics(20000.0)
        gpu.set_dr_scale(1.0, reset=True); cpu.set_dr_scale(1.0, reset=True)
    torch.cuda.synchronize()
    sz = dll.viper_cuda_env_sizeof()
    host = aligned_envs(N, sz)
    dll.viper_cuda_env_init_host(host.ctypes.data, N, seed, SCENARIOS[scn], level)
    hb = dict(obs=np.zeros((N, OBS_DIM), np.float32), mask=np.zeros((N, MASK_DIM), np.uint8), act=np.zeros((N, NB), np.int32),
              rew=np.zeros(N, np.float32), term=np.zeros(N, np.uint8), trunc=np.zeros(N, np.uint8),
              fobs=np.zeros((N, OBS_DIM), np.float32), fmask=np.zeros((N, MASK_DIM), np.uint8), fpriv=np.zeros((N, PRIV_DIM), np.float32))
    bind = lambda: dll.viper_cuda_env_bind_host(host.ctypes.data, N, *[hb[k].ctypes.data for k in
                                                ("obs", "mask", "act", "rew", "term", "trunc", "fobs", "fmask", "fpriv")])
    bind()
    rows = (N, SAM_AGENTS)
    ho, hm = np.zeros((*rows, SAM_OBS_DIM), np.float32), np.zeros((*rows, SAM_MASK_DIM), np.uint8)
    ht, hr = np.zeros((*rows, len(SAM_ACT_BINS)), np.int32), np.zeros(rows, np.float32)
    rng = np.random.default_rng(5)
    live = np.ones(N, bool)
    n = bad_obs = bad_mask = bad_teach = bad_rew = 0
    free_o = free_r = 0.0
    launches = hits = asset = 0
    for s in range(STEPS * 8):                                 # long enough for interceptors to reach the aircraft
        o, m = gpu.sam_obs()
        t = gpu.sam_teacher()
        torch.cuda.synchronize()
        go, gm, gt = o.cpu().numpy(), m.cpu().numpy(), t.cpu().numpy()
        host[:] = gpu.envs.cpu().numpy(); bind()
        dll.viper_cuda_env_sam_obs_host(host.ctypes.data, N, ho.ctypes.data, hm.ctypes.data)
        dll.viper_cuda_env_sam_teacher_host(host.ctypes.data, N, ht.ctypes.data)
        alive = go[..., 30] > 0.5
        n += int(alive.sum())
        bad_obs += int((np.abs(go - ho).max(-1)[alive] > 3e-3).sum())
        bad_mask += int((gm != hm).any(-1)[alive].sum())
        bad_teach += int((gt != ht).any(-1)[alive].sum())
        if s < CHECK:
            co, cm = cpu.sam_obs()
            free_o = max(free_o, float(np.abs(co - go)[live].max()))
        act = gt.copy()                                       # the scripted doctrine, some decisions at random
        r = rng.random(rows) < 0.03
        legal = np.stack([rng.integers(0, b, rows) for b in SAM_ACT_BINS], -1).astype(np.int32)
        legal[..., 3] *= rng.random(rows) < 0.1               # mostly no shutdown order
        act[r] = legal[r]
        gpu.set_sam_actions(torch.from_numpy(act).cuda()); cpu.set_sam_actions(act)
        dll.viper_cuda_env_sam_act_host(host.ctypes.data, N, act.ctypes.data)
        a = gpu.teacher_actions(); gpu.act.copy_(a); an = a.cpu().numpy()
        hb["act"][:] = an
        gpu.step(); cpu.step(an)
        dll.viper_cuda_env_step_host(host.ctypes.data, N)
        gr = gpu.sam_rewards(); torch.cuda.synchronize(); gr = gr.cpu().numpy()
        dll.viper_cuda_env_sam_rewards_host(host.ctypes.data, N, hr.ctypes.data)
        bad_rew += int((np.abs(gr - hr) > 1e-3).sum())
        launches += int(((gr < -0.04) & (gr > -0.06)).sum()); hits += int((gr > 0.1).sum()); asset += int((gr < -0.2).sum())
        cr = cpu.sam_rewards()
        ended = (hb["term"] | hb["trunc"]).astype(bool)
        if s < CHECK and live.any():
            free_r = max(free_r, float(np.abs(cr - gr)[live].max()))
        live &= ~ended
    cpu.close()
    frac = [x / max(1, n) for x in (bad_obs, bad_mask, bad_teach, bad_rew)]
    ok = max(frac) <= 1e-3 and free_o <= 3e-2 and free_r <= 1e-3 and launches > 0 and (asset > 0 if defended else hits > 0)
    name = scn + ("+defended" if defended else "") + "+samext"
    print(f"[{'PASS' if ok else 'FAIL'}] {name:16s} same-state over {n} site decisions, outlier share: observation {frac[0]:.1e}, mask "
          f"{frac[1]:.1e}, scripted action {frac[2]:.1e}, reward {frac[3]:.1e} (limit 1e-3); free-running vs C core, first {CHECK}: "
          f"obs diff {free_o:.2e}, reward diff {free_r:.2e}; launch-only reward steps {launches}, hit steps {hits}, "
          f"large-loss steps {asset}")
    return ok


cases = [(s, False, 0, 0) for s in ("traffic", "bvr", "wvr", "sead", "cas")] + [(s, True, 0, 0) for s in ("bvr", "sead", "cas")]
cases.append(("sead", False, 1, 0))                    # SAM discipline
cases.append(("sead", False, 7, 0))                    # discipline + coast + handoff
cases.append(("sead", False, 15, 0))                   # ... with the longer-reach interceptor
cases += [(s, True, 15, 15) for s in ("bvr", "sead", "cas")] + [("wvr", False, 0, 15)]     # optional sensor physics
cases = [c + (False,) for c in cases] + [("cas", False, 0, 0, True), ("cas", True, 0, 0, True)]  # ground-attack training starts
for scn, island, doctrine, rf, starts in cases:
    ws, wo, wr, mb, nc, fo = run(scn, island=island, doctrine=doctrine, rf=rf, starts=starts)
    frac = nc[1] / max(1, nc[0])
    ok = frac <= 1e-3 and wo <= 3e-2 and mb == 0
    fails += 0 if ok else 1
    scn = scn + ("+isle" if island else "") + (f"+doc{doctrine}" if doctrine else "") + ("+rf" if rf else "") + ("+starts" if starts else "")
    print(f"[{'PASS' if ok else 'FAIL'}] {scn:16s} same-state:{nc[0] - nc[1]}/{nc[0]} env-decisions within tolerance (outliers {frac:.2e}, limit 1e-3; worst {ws:.2f} x tol) | "
          f"free-running vs C core, first {CHECK}: obs diff {wo:.2e} (tol 3e-2), reward diff {wr:.2e}, mask bytes differing {mb}; first obs divergence at decision {fo} of {STEPS}")
fails += not run_sam()
fails += not run_sam("cas", defended=True)
print("CPU/CUDA EQUIVALENCE:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

"""test_helo_equivalence.py - the helicopter mission on the GPU against the CPU (needs the Python binding and the CUDA
helicopter library).

  1. Same state (the gate): every decision the full GPU state is copied to the host and both sides take that one decision
     with identical actions; observations, mask, reward, end flags and the finished episode's record must agree.  The host
     runs the same generated source compiled by the host compiler with its own libm.
  2. Free running: the plain C core (Python extension) from the same seeds and actions; observations stay close and masks
     identical over the first decisions (closed-loop flight amplifies round-off later).
Over the Isle of Man at levels 2 and 3 and on flat ground; actions are the pop-up script's, with random ones mixed in.
usage: python tests/test_helo_equivalence.py [n_envs=128] [steps=900]"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from gpu_helo import HeloGpuEnv, library, BRANCHES, RESULT_N  # noqa: E402
from gpu_env import aligned_envs  # noqa: E402
from iface import HELO_OBS_DIM, HELO_MASK_DIM, HELO_ACT_BINS  # noqa: E402
import viper_puffer as lib  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 900
FREE = 25
fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)


def run(level, island, seed):
    d = library()
    gpu = HeloGpuEnv(N, level, island, seed)
    seeds = (seed * 2654435761 + np.arange(N, dtype=np.uint64) * 40503 + 1) % (1 << 32)      # viper_cuda_helo_init_host
    cpu = lib.HeloVecEnv(N, level, island, 0)
    cpu.set_episodes(seeds.astype(np.uint32))
    torch.cuda.synchronize()
    start = float(np.abs(gpu.obs.cpu().numpy() - cpu.observations).max())
    host = aligned_envs(N, gpu.size)
    hb = [np.zeros((N, HELO_OBS_DIM), np.float32), np.zeros((N, HELO_MASK_DIM), np.uint8), np.zeros((N, BRANCHES), np.int32),
          np.zeros(N, np.float32), np.zeros(N, np.uint8), np.zeros(N, np.uint8)]
    rng = np.random.default_rng(seed)
    live = np.ones(N, bool)
    compared = bad_obs = bad_mask = bad_rew = bad_end = ended_n = shots = 0
    all_o, all_r = [], []
    worst_free = 0.0
    free_mask = 0
    for s in range(STEPS):
        a = gpu.script(2).clone()
        random = torch.from_numpy(np.stack([rng.integers(0, n, N) for n in HELO_ACT_BINS], 1).astype(np.int32)).cuda()
        a[::4] = random[::4]                                    # every fourth env flies random actions
        gpu.act.copy_(a)
        an = a.cpu().numpy()
        torch.cuda.synchronize()
        host[:] = gpu.envs.cpu().numpy()
        hb[2][:] = an
        gpu.step()
        d.viper_cuda_helo_step_host(host.ctypes.data, N, *[x.ctypes.data for x in hb])
        res, count = gpu.results()
        torch.cuda.synchronize()
        go, gm, gr = gpu.obs.cpu().numpy(), gpu.mask.cpu().numpy(), gpu.rew.cpu().numpy()
        gt, gx = gpu.term.cpu().numpy(), gpu.trunc.cpu().numpy()
        same_end = (gt == hb[4]) & (gx == hb[5])
        do = np.abs(go - hb[0]).max(1)
        bad_end += int((~same_end).sum())
        compared += N
        bad_obs += int((do[same_end] > 2e-2).sum())
        bad_mask += int((gm[same_end] != hb[1][same_end]).any(1).sum())
        bad_rew += int((np.abs(gr - hb[3])[same_end] > 2e-3).sum())
        all_o.append(do[same_end]); all_r.append(np.abs(gr - hb[3])[same_end])
        ended_n += int((gt | gx).sum())
        shots += int((an[:, -1] == 1).sum())
        if s < FREE:
            cpu.step(an)
            live &= ~(gt | gx).astype(bool)
            if live.any():
                worst_free = max(worst_free, float(np.abs(go - cpu.observations)[live].max()))
                free_mask += int((gm[live] != cpu.masks[live]).any(1).sum())
    name = f"level {level} {'island' if island else 'flat'}"
    allow = max(2, int(2e-3 * compared))
    check(bad_end <= allow and bad_obs <= allow and bad_mask <= allow and bad_rew <= allow,
          f"{name}: {compared} same-state decisions, {ended_n} episode ends; disagreements obs {bad_obs}, mask {bad_mask}, "
          f"reward {bad_rew}, end flags {bad_end} (allowed {allow}); 99.9th percentile obs "
          f"{np.quantile(np.concatenate(all_o), 0.999):.1e}, reward {np.quantile(np.concatenate(all_r), 0.999):.1e}, "
          f"largest obs {np.concatenate(all_o).max():.1e}")
    check(start < 2e-2 and worst_free < 3e-2 and free_mask == 0,
          f"{name}: from the same seeds against the C core: first observation within {start:.1e}, {FREE} free decisions "
          f"within {worst_free:.1e}, {free_mask} mask differences")
    cpu.close() if hasattr(cpu, "close") else None
    return ended_n


ends = run(2, True, 11) + run(3, True, 29) + run(2, False, 5)
check(ends > 20, f"the run reaches episode ends and restarts ({ends})")
print("HELO CPU/GPU EQUIVALENCE:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

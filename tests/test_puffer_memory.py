"""test_puffer_memory.py - Milestone 3 gate.
  1. observation scaling: every float finite and in [-3, 3], across all scenarios / curricula
  2. buffer hygiene: poisoned obs/rewards/terminals are fully overwritten every step
  3. episode staggering: parallel envs do not all reset on the same tick
  4. no memory growth over a long rollout (RSS)
  5. random rollout throughput: GPU environment sustained > 100k agent-decisions/s (see GATE_SPS); CPU rate reported
Run:  python tests/test_puffer_memory.py     (after building bindings/puffer)"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bindings", "puffer"))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from viper_puffer import ViperVecEnv, ACT_BINS, OBS_DIM, MASK_DIM, SCHEMA_HASH, SCENARIOS  # noqa: E402
import iface  # noqa: E402

FAILS = []
# amended gate (train/prereg.yaml, s1_throughput_*): the v1 figure was 200k decisions/s at 10 Hz, 10 physics ticks each, i.e.
# 2 M agent physics ticks/s.  A v2 decision runs 20 ticks, so the same simulation rate is 100k decisions/s, required of the
# GPU environment (the training path).
GATE_SPS = 100_000


def check(cond, msg):
    print(("  ok:   " if cond else "  FAIL: ") + msg)
    if not cond:
        FAILS.append(msg)


def rss_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rand_actions(rng, n):
    return np.stack([rng.integers(0, b, n, dtype=np.int32) for b in ACT_BINS], axis=1)


def test_scaling():
    print("[observation scaling]")
    rng = np.random.default_rng(1)
    for name, sc in SCENARIOS.items():
        for lvl in (0, 5, 10):
            env = ViperVecEnv(48, 2 if name in ("bvr", "mixed") else 1, sc, lvl, seed=7 + lvl, num_threads=4)
            env.reset()
            worst, bad = 0.0, 0
            for _ in range(250):
                o, r, t, tr = env.step(rand_actions(rng, env.total_agents))
                if not np.isfinite(o).all() or not np.isfinite(r).all():
                    bad += 1
                worst = max(worst, float(np.abs(o).max()))
                if np.abs(r).max() > 4.0001:
                    bad += 1
            env.close()
            check(bad == 0 and worst <= 3.0001, f"{name:7s} level {lvl:2d}: max|obs|={worst:.3f}, bad steps={bad}")


def test_hygiene():
    print("[buffer hygiene]")
    env = ViperVecEnv(32, 2, "mixed", 3, seed=11, num_threads=4)
    env.reset()
    rng = np.random.default_rng(5)
    for it in range(40):
        env.observations.fill(77.0)           # poison
        env.masks.fill(0xEE)
        env.rewards.fill(np.nan)
        env.terminals.fill(0xAB)
        env.truncations.fill(0xCD)
        env.step(rand_actions(rng, env.total_agents))
        if not (np.abs(env.observations) <= 3.0001).all() or not np.isin(env.masks, (0, 1)).all():
            check(False, f"stale/poisoned observation survived step {it}")
            break
        if not np.isfinite(env.rewards).all() or not np.isin(env.terminals, (0, 1)).all() or not np.isin(env.truncations, (0, 1)).all():
            check(False, f"stale reward/terminal survived step {it}")
            break
    else:
        check(True, "obs/rewards/terminals/truncations fully rewritten each step (40 poisoned steps)")
    # wrong-size buffers are rejected, not silently accepted
    import viper_binding as vb
    try:
        u8, f32 = np.uint8, np.float32
        vb.create(4, 1, 0, 0, 1, np.zeros((3, OBS_DIM), f32), np.zeros((4, MASK_DIM), u8), np.zeros((4, len(ACT_BINS)), np.int32),
                  np.zeros(4, f32), np.zeros(4, u8), np.zeros(4, u8), np.zeros((4, OBS_DIM), f32), np.zeros((4, MASK_DIM), u8),
                  np.zeros((4, env.final_privileged.shape[1]), f32), 1)
        check(False, "undersized obs buffer should be rejected")
    except ValueError:
        check(True, "undersized observation buffer rejected with ValueError")
    env.close()


def test_contract():
    print("[interface contract]")
    check(OBS_DIM == iface.OBS_DIM and MASK_DIM == iface.MASK_DIM and list(ACT_BINS) == list(iface.ACT_BINS),
          f"C extension and train/iface.py agree on sizes (obs {OBS_DIM}, mask {MASK_DIM}, {len(ACT_BINS)} action branches)")
    check(SCHEMA_HASH == iface.SCHEMA_HASH, f"schema hash 0x{SCHEMA_HASH:08x} matches train/iface.py")


def test_truncation_buffers():
    print("[truncation bootstrap buffers]")
    env = ViperVecEnv(128, 1, "cas", 0, seed=137, num_threads=4)
    env.reset()
    found = False
    for _ in range(3200):
        _, _, term, trunc = env.step(env.teacher_actions())
        rows = trunc.astype(bool)
        if rows.any():
            final_obs = env.final_observations[rows]
            final_priv = env.final_privileged[rows]
            reset_obs = env.observations[rows]
            check(np.isfinite(final_obs).all() and np.isfinite(final_priv).all(),
                  "final observation and privileged state are finite at timeout")
            check(not np.allclose(final_obs, reset_obs),
                  "timeout bootstrap reads the terminal state, not the auto-reset observation")
            found = True
            break
    check(found, "a scripted CAS timeout exercised the truncation path")
    env.close()


def test_stagger():
    print("[episode staggering]")
    env = ViperVecEnv(256, 1, "traffic", 0, seed=3, num_threads=4)
    env.reset_ticks = env.ticks()
    spread = np.array(env.ticks())
    check(spread.std() > 100 and len(set(spread.tolist())) > 100, f"initial tick offsets spread (std={spread.std():.0f}, unique={len(set(spread.tolist()))})")
    rng = np.random.default_rng(2)
    peak = 0.0
    for _ in range(600):
        _, _, t, tr = env.step(rand_actions(rng, env.total_agents))
        peak = max(peak, float((t | tr).mean()))
    check(peak < 0.35, f"never more than 35% of envs reset on one tick (peak {peak:.2%})")
    env.close()


def test_memory():
    print("[memory growth]")
    env = ViperVecEnv(128, 1, "mixed", 4, seed=9, num_threads=4)
    env.reset()
    rng = np.random.default_rng(4)
    acts = rand_actions(rng, env.total_agents)
    for _ in range(300):
        env.step(acts)
    base = rss_mb()
    for _ in range(3000):
        env.step(rand_actions(rng, env.total_agents))
    grown = rss_mb() - base
    check(grown < 20.0, f"RSS growth over 3000 vec-steps (384k agent-steps) = {grown:.1f} MB")
    env.close()


def test_speed():
    print("[random rollout throughput]")
    rng = np.random.default_rng(0)
    env = ViperVecEnv(512, 1, "mixed", 3, seed=1, num_threads=None)
    env.reset()
    pool = [rand_actions(rng, env.total_agents) for _ in range(32)]   # actions pre-generated: measure the bridge, not numpy RNG
    for k in range(20):
        env.step(pool[k % 32])
    windows = []
    k = 0
    for _ in range(5):
        steps = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
            env.step(pool[k % 32])
            k += 1
            steps += env.total_agents
        windows.append(steps / (time.perf_counter() - t0))
    # reported, not gated: under sustained load this laptop's power limit halves every CPU rate, the plain C one included
    print(f"  info: CPU binding, {os.cpu_count()} cpus, consecutive 3 s windows: {', '.join(f'{w / 1000:.0f}k' for w in windows)} agent-decisions/s")
    log = env.log()
    print(f"  (episodes={log['episodes']:.0f} successes={log['successes']:.0f} crashes={log['crashes']:.0f})")
    env.close()
    # the gate applies to the path training uses: the GPU environment, sustained
    import torch
    from gpu_env import GpuVecEnv
    genv = GpuVecEnv(4096, "mixed", 3, seed=1)
    bins = torch.tensor(list(ACT_BINS), device="cuda", dtype=torch.float32)
    acts = [(torch.rand(4096, len(ACT_BINS), device="cuda") * bins).int() for _ in range(16)]
    for i in range(20):
        genv.act.copy_(acts[i % 16]); genv.step()
    torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 20.0:
        genv.act.copy_(acts[n % 16]); genv.step(); n += 1
        if n % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    sps = n * 4096 / (time.perf_counter() - t0)
    check(sps > GATE_SPS, f"GPU environment sustained {sps:,.0f} agent-decisions/s at 5 Hz over 20 s (gate {GATE_SPS:,})")


if __name__ == "__main__":
    test_scaling()
    test_hygiene()
    test_contract()
    test_truncation_buffers()
    test_stagger()
    test_memory()
    test_speed()
    print("\nPUFFER MEMORY: " + ("FAIL" if FAILS else "PASS"), f"({len(FAILS)} failures)")
    sys.exit(1 if FAILS else 0)

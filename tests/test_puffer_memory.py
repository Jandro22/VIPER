"""test_puffer_memory.py - Milestone 3 gate.
  1. observation scaling: every float in [-1, 1], finite, across all scenarios / curricula
  2. buffer hygiene: poisoned obs/rewards/terminals are fully overwritten every step
  3. episode staggering: parallel envs do not all reset on the same tick
  4. no memory growth over a long rollout (RSS)
  5. dummy random rollout throughput > 200k agent-steps/s
Run:  python tests/test_puffer_memory.py     (after building bindings/puffer)"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bindings", "puffer"))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from viper_puffer import ViperVecEnv, ACT_BINS, OBS_DIM, SCENARIOS  # noqa: E402
from models.entity_attention import OWN_DIM  # noqa: E402

FAILS = []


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
                if np.abs(r).max() > 1.0001:
                    bad += 1
            env.close()
            check(bad == 0 and worst <= 1.0001, f"{name:7s} level {lvl:2d}: max|obs|={worst:.3f}, bad steps={bad}")


def test_hygiene():
    print("[buffer hygiene]")
    env = ViperVecEnv(32, 2, "mixed", 3, seed=11, num_threads=4)
    env.reset()
    rng = np.random.default_rng(5)
    for it in range(40):
        env.observations.fill(77.0)           # poison
        env.rewards.fill(np.nan)
        env.terminals.fill(0xAB)
        env.truncations.fill(0xCD)
        env.step(rand_actions(rng, env.total_agents))
        if not (np.abs(env.observations) <= 1.0001).all():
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
        vb.create(4, 1, 0, 0, 1, np.zeros((3, OBS_DIM), np.float32), np.zeros((4, 7), np.int32), np.zeros(4, np.float32),
                  np.zeros(4, np.uint8), np.zeros(4, np.uint8), np.zeros((4, OBS_DIM), np.float32),
                  np.zeros((4, 16), np.float32), 1)
        check(False, "undersized obs buffer should be rejected")
    except ValueError:
        check(True, "undersized observation buffer rejected with ValueError")
    env.close()


def test_ils_features():
    print("[high-resolution ILS observations]")
    env = ViperVecEnv(128, 1, "traffic", 3, seed=29, num_threads=4)
    env.reset()
    o = env.observations.copy()
    land = o[:, OWN_DIM + 1] > 0.5
    check(OBS_DIM == 289, f"observation ABI includes 5 ILS features (dim={OBS_DIM})")
    check(land.any(), "traffic batch contains landing-mode arrivals")
    if land.any():
        x = o[land]
        expected = np.stack((np.tanh(x[:, 1] * 100.0),
                             np.tanh(x[:, 22] * 15.0),
                             np.tanh(x[:, 35] * 4.0)), axis=1)
        check(np.isfinite(x[:, 44:49]).all() and (np.abs(x[:, 44:49]) <= 1.0001).all(),
              "all five terminal cues are finite and bounded")
        check(np.allclose(x[:, 44:47], expected, atol=1e-5),
              "radar altitude, sink rate, and localizer retain high-resolution scale")
    env.close()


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
    steps = 0
    t0 = time.perf_counter()
    k = 0
    while time.perf_counter() - t0 < 4.0:
        env.step(pool[k % 32])
        k += 1
        steps += env.total_agents
    sps = steps / (time.perf_counter() - t0)
    check(sps > 200_000, f"{sps:,.0f} agent-steps/s with {os.cpu_count()} cpus (gate 200k)")
    log = env.log()
    print(f"  (episodes={log['episodes']:.0f} successes={log['successes']:.0f} crashes={log['crashes']:.0f})")
    env.close()


if __name__ == "__main__":
    test_scaling()
    test_hygiene()
    test_ils_features()
    test_truncation_buffers()
    test_stagger()
    test_memory()
    test_speed()
    print("\nPUFFER MEMORY: " + ("FAIL" if FAILS else "PASS"), f"({len(FAILS)} failures)")
    sys.exit(1 if FAILS else 0)

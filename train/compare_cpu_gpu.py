"""compare_cpu_gpu.py - same checkpoint, same scenario/level/dr_scale, greedy actions: CPU env (viper_binding) vs GPU env (viper_cuda_env.dll).
Prints win / terrain-or-other crash / shot-down / timeout fractions per backend and the win-rate spread; exits 1 if any spread exceeds --tol.
usage: python train/compare_cpu_gpu.py train/checkpoints/unified_gpu_v6.pt --scenario sead --dr 0 0.5 1.0
Notes: the GPU env is constructed at dr_scale 1, so every GPU run here starts with set_dr_scale(dr, reset=True) (without the reset the first episode of each env is
full-DR, which made the GPU look ~28 points worse at dr 0.5). GPU episodes are collected from fresh random seeds (no PLR replay)."""
import argparse, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer")); sys.path.insert(0, HERE)
from common import ViperNet, device
from models.entity_attention import sample_actions


BF16 = True


def gpu_stats(net, scenario, level, dr, envs=1024, max_steps=4000, seed=777):
    """first-episode protocol: every env contributes exactly its FIRST finished episode (no bias towards short episodes)"""
    import ctypes
    from gpu_env import GpuVecEnv, _lib
    dev = device(); env = GpuVecEnv(envs, scenario, level, seed=seed); env.set_dr_scale(dr, reset=True)
    h = net.initial_state(envs, dev); done = torch.zeros(envs, dtype=torch.bool, device=dev); win = torch.zeros_like(done); crash = torch.zeros_like(done)
    for _ in range(max_steps):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16): lg, h = net.step(env.obs, h)
        env.act.copy_(sample_actions(lg, True)[0].int()); env.step()
        _lib().viper_cuda_env_log(env.envs.data_ptr(), env.n, env._log.data_ptr(), ctypes.c_void_p(env.stream))
        fin = (env._log[:, 0] >= 1) & ~done
        win |= fin & (env._log[:, 1] >= 1); crash |= fin & (env._log[:, 2] >= 1) & ~(env._log[:, 1] >= 1); done |= fin
        h = h * (1 - ((env.term | env.trunc) > 0).float()).unsqueeze(-1)
        if bool(done.all()): break
    n = int(done.sum())
    return {"episodes": n, "win": int(win.sum()) / n, "crash/shot": int(crash.sum()) / n, "timeout": 1 - (int(win.sum()) + int(crash.sum())) / n}


def cpu_stats(path, scenario, level, dr, envs=1024, seed=1000):
    """same first-episode protocol on the CPU env"""
    from common import ViperVecEnv
    import viper_binding as vb, eval_matrix as em
    env = ViperVecEnv(envs, 1, scenario, level, seed=seed); env.reset(); vb.set_dr_scale(env._h, float(dr), 1)
    agent = em.Agent(path, envs); agent.reset(); done = np.zeros(envs, bool); win = np.zeros(envs, bool); crash = np.zeros(envs, bool)
    for _ in range(4000):
        o, r, t, tr = env.step(agent.step_actions(env)); d = (t | tr).astype(bool); fin = d & ~done
        win |= fin & (r > 0.5) & ~tr.astype(bool); crash |= fin & ~tr.astype(bool) & ~(r > 0.5); done |= fin; agent.done(d)
        if done.all(): break
    env.close(); n = int(done.sum())
    return {"episodes": n, "win": win.sum() / n, "crash/shot": crash.sum() / n, "timeout": 1 - (win.sum() + crash.sum()) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint"); ap.add_argument("--scenario", default="sead"); ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--dr", type=float, nargs="+", default=[0.0, 0.5, 1.0]); ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--fp32", action="store_true", help="run the policy in fp32 on both backends instead of bf16 autocast")
    ap.add_argument("--envs", type=int, default=1024)
    a = ap.parse_args(); dev = device()
    global BF16
    if a.fp32:
        import eval_matrix as _em; _em.USE_BF16 = False; BF16 = False
    sd = torch.load(a.checkpoint, map_location=dev, weights_only=False); sd = sd["model"] if "model" in sd else sd
    net = ViperNet.from_state_dict(sd).to(dev); net.load_state_dict(sd); net.eval()
    bad = 0
    print(f"{os.path.basename(a.checkpoint)} | {a.scenario} L{a.level} | greedy")
    print(f"{'dr':>5s} | {'backend':7s} {'eps':>6s} {'win':>7s} {'crash/shot':>10s} {'timeout':>8s} | spread(win)")
    for dr in a.dr:
        c = cpu_stats(a.checkpoint, a.scenario, a.level, dr, a.envs); g = gpu_stats(net, a.scenario, a.level, dr, a.envs)
        d = abs(c["win"] - g["win"]); bad += d > a.tol
        for name, r in (("cpu", c), ("gpu", g)):
            print(f"{dr:5.2f} | {name:7s} {r['episodes']:6d} {r['win']:7.1%} {r['crash/shot']:10.1%} {r['timeout']:8.1%} | {d:.1%}" if name == "gpu" else
                  f"{dr:5.2f} | {name:7s} {r['episodes']:6d} {r['win']:7.1%} {r['crash/shot']:10.1%} {r['timeout']:8.1%} |")
    print("CPU/GPU PARITY:", "PASS" if not bad else f"FAIL ({bad} cells over {a.tol:.0%})"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

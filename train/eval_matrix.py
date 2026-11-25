"""eval_matrix.py - multi-seed, multi-dr_scale evaluation matrix with mean +- std (single-seed luck, e.g. WVR 80% vs 63%, never misleads again).

Checkpoint kinds (auto-detected):
  *.pt                      PyTorch ViperNet checkpoint (legacy DeepSets or Soft-MoE), run with torch
  *.bin                     one C99 net (export_c99.py) - evaluated through the C99 router with the same net in all five slots
                            (note: the router keeps one GRU state per specialist slot, so state is not carried across a specialist switch)
  random | zero             policy-independent floors (uniform-random / all-zero actions)
  scripted                  the built-in autopilot teacher
  <dir>                     C99 router directory (traffic/bvr/wvr/sead/cas .bin, optional gate.vgt)
Protocol: one env per episode, each scores only its first finished episode (no short-episode bias).
usage: python train/eval_matrix.py CKPT [--dr 0 0.5 1] [--modes traffic bvr wvr sead cas mixed] [--seeds 3] [--episodes 120]
Needs the built Python extension (viper_binding) - searched in bindings/puffer, then $VIPER_BINDINGS."""
import argparse
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for extra in (os.environ.get("VIPER_BINDINGS"), os.path.join(ROOT, "bindings", "puffer")):
    if extra and os.path.isdir(extra): sys.path.insert(0, extra)
sys.path.insert(0, HERE)

USE_BF16 = True                                     # policy inference precision for .pt checkpoints (set False for fp32)
LEVELS = {"traffic": 3, "bvr": 2, "wvr": 2, "sead": 2, "cas": 2, "mixed": 3}
SPEC = ["traffic", "bvr", "wvr", "sead", "cas"]


class Agent:
    """uniform interface: act(env) -> int32 [N,7] and reset-on-done handling"""

    def __init__(self, path, n_envs):
        import torch
        import viper_binding as vb
        self.vb, self.torch, self.n = vb, torch, n_envs
        self.kind, self.tmp = None, None
        if path == "scripted":                            # the built-in autopilot teacher (what BC imitates)
            self.kind = "baseline"; self.mode = "scripted"; self.rng = None
        elif path in ("random", "zero"):                  # policy-independent floors: uniform-random / all-zero actions
            self.kind, self.mode, self.rng = "baseline", path, np.random.default_rng(0)
        elif os.path.isdir(path):
            self.kind, self.dir = "router", path
        elif path.endswith(".bin"):
            self.kind, self.tmp = "router", tempfile.mkdtemp(prefix="evm_router_")
            for n in SPEC: shutil.copy(path, os.path.join(self.tmp, n + ".bin"))
            self.dir = self.tmp
        else:
            from common import load_net, device
            self.kind, self.dev = "torch", device()
            self.net = load_net(path, self.dev); self.net.eval()
        self.reset()

    def reset(self):
        if self.kind == "baseline": return
        if self.kind == "router":
            self.router = self.vb.router_load(self.dir, self.n)
            self.act = np.zeros((self.n, 7), np.int32); self.used = np.zeros(self.n, np.uint8)
        else:
            self.h = self.net.initial_state(self.n, self.dev)

    def step_actions(self, env):
        if self.kind == "baseline":
            n = env.observations.shape[0]
            if self.mode == "scripted": return np.asarray(env.teacher_actions(), dtype=np.int32)
            if self.mode == "zero": return np.zeros((n, 7), np.int32)
            return np.stack([self.rng.integers(0, b, n) for b in (11, 11, 7, 5, 2, 5, 4)], 1).astype(np.int32)
        if self.kind == "router":
            self.vb.router_step(env._h, self.router, self.act, self.used)
            return self.act
        from models.entity_attention import sample_actions
        torch = self.torch
        obs = torch.from_numpy(env.observations).to(self.dev)
        with torch.no_grad(), torch.autocast(device_type=self.dev.type, dtype=torch.bfloat16, enabled=USE_BF16 and self.dev.type == "cuda"):
            lg, self.h = self.net.step(obs, self.h)
        return sample_actions(lg, True)[0].cpu().numpy().astype(np.int32)

    def done(self, mask):
        if self.kind == "torch" and mask.any():
            self.h[self.torch.from_numpy(mask).to(self.dev)] = 0.0       # the router resets itself when the episode tick goes backwards


def run_cell(path, scenario, dr, seed, episodes, n_envs=None):
    """FIRST-EPISODE protocol: `episodes` envs run in parallel and each contributes exactly its first finished episode.
    (The previous protocol - first N completions among 64 envs - over-represented short episodes: quick wins finished first, long losses/timeouts were
    still running when the counter hit N. For WVR it read 80.6% for a policy whose unbiased win rate is ~51%.)"""
    from common import ViperVecEnv
    import viper_binding as vb
    n_envs = episodes
    agent = Agent(path, n_envs)
    env = ViperVecEnv(n_envs, 1, scenario, LEVELS[scenario], seed=seed)
    env.reset(); vb.set_dr_scale(env._h, float(dr), 1)
    agent.reset()
    done = np.zeros(n_envs, bool); win = np.zeros(n_envs, bool)
    for _ in range(6000):
        o, r, t, tr = env.step(agent.step_actions(env))
        d = (t | tr).astype(bool); fin = d & ~done
        win |= fin & (r > 0.5) & ~tr.astype(bool); done |= fin
        agent.done(d)
        if done.all(): break
    env.close()
    if agent.tmp: shutil.rmtree(agent.tmp, ignore_errors=True)
    return float(win.sum()) / n_envs


def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--dr", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--modes", nargs="+", default=["traffic", "bvr", "wvr", "sead", "cas", "mixed"], choices=list(LEVELS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=120, help="episodes per (mode, dr, seed) cell")
    ap.add_argument("--envs", type=int, default=64, help="(ignored: the first-episode protocol runs one env per episode)")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--mixed-level", type=int, default=None, help="override the mixed scenario level for this evaluation")
    a = ap.parse_args()
    if a.mixed_level is not None: LEVELS["mixed"] = a.mixed_level
    t0 = time.time(); table = {}
    for dr in a.dr:
        for m in a.modes:
            vals = [run_cell(a.checkpoint, m, dr, a.seed_base + 17 * s, a.episodes) for s in range(a.seeds)]
            table[(m, dr)] = vals
            print(f"  dr {dr:.2f} {m:8s}: " + " ".join(f"{100 * v:5.1f}" for v in vals), file=sys.stderr, flush=True)
    print(f"\n`{a.checkpoint}` - success %, mean ± std over {a.seeds} seeds x {a.episodes} episodes (levels {LEVELS}), {time.time() - t0:.0f} s\n")
    print("| mode | " + " | ".join(f"dr={d:g}" for d in a.dr) + " |")
    print("|---|" + "---|" * len(a.dr))
    for m in a.modes:
        cells = []
        for d in a.dr:
            v = 100.0 * np.array(table[(m, d)])
            cells.append(f"{v.mean():5.1f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:4.1f}")
        print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

"""eval_gpu_fresh.py - success of a .pt on the GPU env with FRESH random seeds (no PLR replay), greedy or sampled actions.
Separates 'overfit to replayed PLR seeds' from 'CPU-vs-GPU env difference' when a training log's live success exceeds eval_matrix.
usage: python train/eval_gpu_fresh.py ckpt.pt --scenario sead --dr 0.85 [--sample]"""
import argparse, sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ViperNet, device
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--scenario", default="sead"); ap.add_argument("--level", type=int, default=2)
ap.add_argument("--dr", type=float, nargs="+", default=[1.0]); ap.add_argument("--sample", action="store_true"); ap.add_argument("--envs", type=int, default=2048)
ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--seed", type=int, default=777)
a = ap.parse_args(); dev = device()
sd = torch.load(a.ckpt, map_location=dev, weights_only=False); sd = sd["model"] if "model" in sd else sd
net = ViperNet.from_state_dict(sd).to(dev); net.load_state_dict(sd); net.eval()
for dr in a.dr:
    env = GpuVecEnv(a.envs, a.scenario, a.level, seed=a.seed); env.set_dr_scale(dr, reset=True); h = net.initial_state(a.envs, dev); l0 = env.log()
    for _ in range(a.steps):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): lg, h = net.step(env.obs, h)
        env.act.copy_(sample_actions(lg, not a.sample)[0].int()); env.step(); h = h * (1 - ((env.term | env.trunc) > 0).float()).unsqueeze(-1)
    l1 = env.log(); e, s = l1[0] - l0[0], l1[1] - l0[1]
    print(f"{os.path.basename(a.ckpt)} {a.scenario} dr {dr:g} {'sampled' if a.sample else 'greedy'}: success {s / max(e, 1):.1%} over {e} fresh-seed episodes")

"""prof_roll.py - Sprint 1 gate j on the GPU: environment step time versus policy inference time per brain decision, at 5 and
10 Hz (the CPU split into fcc_ms / fpec_ms is printed by tests/bench_step.c).  usage: python train/prof_roll.py [--envs 2048]"""
import argparse
import time

import torch

from gpu_env import GpuVecEnv
from models.entity_attention import ViperPolicy

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=2048)
ap.add_argument("--steps", type=int, default=60)
a = ap.parse_args()
net = ViperPolicy("brain").cuda().eval()
print(f"{'scenario':9s} {'Hz':>3s} {'env_ms':>8s} {'infer_ms':>9s} {'env share':>9s} {'decisions/s':>12s}")
for sc in ("traffic", "sead", "cas", "bvr"):
    for hz in (5, 10):
        env = GpuVecEnv(a.envs, sc, 2, seed=3, hz=hz)
        h = net.initial_state(a.envs, "cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(40):
                env.act.copy_(env.teacher_actions()); env.step()
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(a.steps):
                env.act.copy_(env.teacher_actions()); env.step()
            torch.cuda.synchronize(); te = (time.time() - t0) / a.steps * 1000
            core, h2 = net.step(env.obs, h); net.act(core, env.mask)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(a.steps):
                core, h2 = net.step(env.obs, h); net.act(core, env.mask); h = h2.float()
            torch.cuda.synchronize(); ti = (time.time() - t0) / a.steps * 1000
        print(f"{sc:9s} {hz:3d} {te:8.1f} {ti:9.1f} {te / (te + ti):8.0%} {a.envs / (te + ti) * 1000:12,.0f}", flush=True)
        del env
        torch.cuda.empty_cache()

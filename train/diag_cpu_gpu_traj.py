"""diag_cpu_gpu_traj.py - lock-step CPU-vs-GPU trajectory comparison of one policy from identical initial states.

Both envs are built from the same seed (identical env-i state), reset with the same dr_scale, and driven by the SAME action stream for the first `--lock` ticks
(CPU env's policy actions, so any divergence is pure simulator numerics). Then the policy runs closed loop on each backend. Reports, per env, the first tick where
(a) observations differ by > 1e-3, (b) the greedy action differs when each backend's own policy sees its own observation, and the first-episode outcome agreement.
usage: python train/diag_cpu_gpu_traj.py ckpt.pt --scenario sead --dr 0 [--fp32] [--envs 256] [--ticks 600]"""
import argparse, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer")); sys.path.insert(0, HERE)
from common import ViperVecEnv, ViperNet, device
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions
import viper_binding as vb

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--scenario", default="sead"); ap.add_argument("--level", type=int, default=2)
ap.add_argument("--dr", type=float, default=0.0); ap.add_argument("--envs", type=int, default=256); ap.add_argument("--ticks", type=int, default=1500)
ap.add_argument("--fp32", action="store_true"); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--lock", type=int, default=0, help="ticks driven by identical actions before closing the loop")
a = ap.parse_args(); dev = device(); N = a.envs
sd = torch.load(a.ckpt, map_location=dev, weights_only=False); sd = sd["model"] if "model" in sd else sd
net = ViperNet.from_state_dict(sd).to(dev); net.load_state_dict(sd); net.eval()
cpu = ViperVecEnv(N, 1, a.scenario, a.level, seed=a.seed); vb.set_dr_scale(cpu._h, a.dr, 1)   # no extra cpu.reset(): the GPU env performs exactly one reset after init as well
gpu = GpuVecEnv(N, a.scenario, a.level, seed=a.seed); gpu.set_dr_scale(a.dr, reset=True)
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32)
hc, hg = net.initial_state(N, dev), net.initial_state(N, dev)
first_obs = np.full(N, -1); first_act = np.full(N, -1); alive_c = np.ones(N, bool); alive_g = np.ones(N, bool)
res_c = np.full(N, -1); res_g = np.full(N, -1); worst_obs = {}
for t in range(a.ticks):
    oc = torch.from_numpy(np.asarray(cpu.observations)).to(dev); og = gpu.obs.clone()
    with torch.no_grad(), amp():
        lc, hc = net.step(oc, hc); lg, hg = net.step(og, hg)
    ac = sample_actions(lc, True)[0].int(); ag = sample_actions(lg, True)[0].int()
    d_obs = (oc - og).abs().amax(1).cpu().numpy(); d_act = (ac != ag).any(1).cpu().numpy()
    newo = (d_obs > 1e-3) & (first_obs < 0); first_obs[newo] = t
    newa = d_act & (first_act < 0); first_act[newa] = t
    if newo.any() and t not in worst_obs:
        i = int(np.nonzero(newo)[0][0]); j = int(torch.argmax((oc[i] - og[i]).abs())); worst_obs[t] = (i, j, float(oc[i, j]), float(og[i, j]))
    drive_c = ac; drive_g = ac if t < a.lock else ag                    # lock: the GPU env receives the CPU policy's actions
    o, r, term, trunc = cpu.step(ac.cpu().numpy().astype(np.int32))
    gpu.act.copy_(drive_g); gpu.step()
    dc = (term | trunc).astype(bool); dg = ((gpu.term | gpu.trunc) > 0).cpu().numpy()
    for i in np.nonzero(dc & alive_c)[0]: res_c[i] = int(r[i] > 0.5 and not trunc[i]); alive_c[i] = False
    for i in np.nonzero(dg & alive_g)[0]: res_g[i] = int(gpu.rew[i].item() > 0.5 and not gpu.trunc[i].item()); alive_g[i] = False
    hc = hc * torch.from_numpy(1.0 - dc.astype(np.float32)).to(dev).unsqueeze(-1); hg = hg * torch.from_numpy(1.0 - dg.astype(np.float32)).to(dev).unsqueeze(-1)
    if not alive_c.any() and not alive_g.any(): break
both = (res_c >= 0) & (res_g >= 0)
fo = first_obs[first_obs >= 0]; fa = first_act[first_act >= 0]
pct = lambda v: "n/a" if len(v) == 0 else f"min {v.min()} p10 {int(np.percentile(v, 10))} median {int(np.median(v))}"
print(f"{os.path.basename(a.ckpt)} {a.scenario} L{a.level} dr {a.dr} {'fp32' if a.fp32 else 'bf16'} lock={a.lock}: {N} envs")
print(f"  obs diverge (>1e-3): {len(fo)}/{N} envs, first tick {pct(fo)}")
print(f"  greedy action differs: {len(fa)}/{N} envs, first tick {pct(fa)}")
for t, (i, j, vc, vg) in sorted(worst_obs.items())[:3]: print(f"  first obs divergence at tick {t}: env {i} obs[{j}] cpu {vc:.5f} gpu {vg:.5f}")
cw_gl = int(((res_c[both] == 1) & (res_g[both] == 0)).sum()); gw_cl = int(((res_c[both] == 0) & (res_g[both] == 1)).sum())
print(f"  outcome flips: cpu-win/gpu-loss {cw_gl}, gpu-win/cpu-loss {gw_cl}  (chaos is symmetric; a lopsided split is a systematic CPU/GPU difference)")
print(f"  first-episode wins: cpu {int((res_c == 1).sum())}/{int((res_c >= 0).sum())}  gpu {int((res_g == 1).sum())}/{int((res_g >= 0).sum())}; outcome differs in {int((res_c[both] != res_g[both]).sum())}/{int(both.sum())} envs")

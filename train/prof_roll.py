import sys, time
import torch
from common import ViperNet, device
from gpu_env import GpuVecEnv
from models.entity_attention import sample_actions

dev = device()
ck = torch.load("train/checkpoints/stage2_bvr_clean.pt", map_location=dev, weights_only=False)
net = ViperNet.from_state_dict(ck["model"]).to(dev); net.load_state_dict(ck["model"]); net.eval()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
env = GpuVecEnv(N, "bvr", 1, seed=3)
h = net.initial_state(N, dev)
for _ in range(20):
    env.act.zero_(); env.step()
obs = env.obs.clone()

def tm(name, f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); print(f"{name:34s} {(time.time()-t0)/n*1000:7.2f} ms  ({N} samples)")

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for kc in (None, 10, 5):
        net.enc.kcap = kc
        tm(f"features kcap={kc}", lambda: net.features(obs))
    net.enc.kcap = None
    z = net.features(obs)
    tm("GRUCell", lambda: net.gru(z, h))
    h2 = net.gru(z, h)
    tm("actor", lambda: net.actor(h2))
    pv = env.privileged()
    tm("privileged kernel", lambda: env.privileged())
    tm("value(h,priv)", lambda: net.value(h2, pv))
    lg = net.actor(h2)
    tm("sample_actions", lambda: sample_actions(lg))
    tm("net.step total", lambda: net.step(obs, h))
    env.act.zero_()
    tm("env.step", lambda: env.step())

# env cost under the actual policy (maneuvering, missiles in flight) rather than zero actions
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    env = GpuVecEnv(N, "bvr", 1, seed=5); h = net.initial_state(N, dev)
    for t in range(200):
        lg, h = net.step(env.obs, h); a, _, _ = sample_actions(lg); env.act.copy_(a.int()); env.step()
        d = ((env.term | env.trunc) > 0).float(); h = h * (1 - d).unsqueeze(-1)
    torch.cuda.synchronize(); t0 = time.time()
    for t in range(30):
        env.step()
    torch.cuda.synchronize(); e1 = (time.time() - t0) / 30 * 1000
    t0 = time.time()
    for t in range(30):
        lg, h = net.step(env.obs, h); a, _, _ = sample_actions(lg); env.act.copy_(a.int()); env.step()
    torch.cuda.synchronize(); e2 = (time.time() - t0) / 30 * 1000
print(f"env.step with policy actions: {e1:.2f} ms/step ({N/e1/1000:.2f} M env-steps/s);  net+sample+env eager: {e2:.2f} ms/step")

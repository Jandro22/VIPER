"""prof_update.py - where does the PPO update spend its time? (one 4096x32 minibatch pass, torch profiler)"""
import sys, time
import torch
from torch.profiler import profile, ProfilerActivity
from common import ViperNet, device
from gpu_env import GpuVecEnv
from models.entity_attention import evaluate_actions

dev = device()
ck = torch.load("train/checkpoints/stage2_bvr_clean.pt", map_location=dev, weights_only=False)
net = ViperNet.from_state_dict(ck["model"]).to(dev); net.load_state_dict(ck["model"])
T, N = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (32, 4096)
env = GpuVecEnv(N, "bvr", 1, seed=3)
obs_b = torch.zeros(T, N, 289, device=dev); priv_b = torch.zeros(T, N, 16, device=dev)
h = net.initial_state(N, dev)
net.eval()
with torch.no_grad():
    for t in range(T):
        obs_b[t] = env.obs; priv_b[t] = env.privileged()
        lg, h = net.step(env.obs, h)
        from models.entity_attention import sample_actions
        a, _, _ = sample_actions(lg); env.act.copy_(a.int()); env.step()
dprev = torch.zeros(T, N, device=dev); h0 = net.initial_state(N, dev)
act = torch.zeros(T, N, 7, dtype=torch.long, device=dev)
net.train(); net.enc.compact = (len(sys.argv) < 2 or sys.argv[1] != "nocompact")
opt = torch.optim.Adam(net.parameters(), lr=1e-5, fused=True)

def one(mb_n):
    mb = torch.randperm(N, device=dev)[:mb_n]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, v, _ = net.unroll(obs_b[:, mb], h0[mb], dprev[:, mb], priv_b[:, mb])
        nlp, ent = evaluate_actions(logits, act[:, mb])
        loss = -nlp.mean() + v.float().pow(2).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

for _ in range(3): one(N // 2)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(4): one(N // 2)
torch.cuda.synchronize(); print(f"minibatch (65k samples) fwd+bwd+step: {(time.time()-t0)/4*1000:.1f} ms  -> an update of 2 epochs x 2 minibatches = {(time.time()-t0)/4*4000:.0f} ms")
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    one(N // 2); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=60))

def tm(f, n=6):
    for _ in range(2): f()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t0) / n * 1000
mb = torch.randperm(N, device=dev)[:N // 2]
o = obs_b[:, mb]
with torch.autocast("cuda", dtype=torch.bfloat16):
    print("features fwd (compact)   %.1f ms" % tm(lambda: net.features(o)))
    net.enc.compact = False
    print("features fwd (full 16)   %.1f ms" % tm(lambda: net.features(o)))
    net.enc.compact = True
    print("unroll fwd               %.1f ms" % tm(lambda: net.unroll(o, h0[mb], dprev[:, mb], priv_b[:, mb])))
    z = net.features(o)
    print("GRU seq only             %.1f ms" % tm(lambda: net.gru_seq(z.reshape(T * (N // 2), -1)[: T * (N // 2)].view(T, N // 2, -1))[0]))
    print("sample_actions+evaluate  %.1f ms" % tm(lambda: evaluate_actions(torch.randn(T, N // 2, 45, device=dev), act[:, mb])))

def fb():
    mb2 = torch.randperm(N, device=dev)[:N // 2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, v, _ = net.unroll(obs_b[:, mb2], h0[mb2], dprev[:, mb2], priv_b[:, mb2])
        nlp, ent = evaluate_actions(logits, act[:, mb2]); loss = -nlp.mean() + v.float().pow(2).mean()
    return loss
print("fwd only (loss)          %.1f ms" % tm(lambda: fb()))
def fbb():
    l = fb(); opt.zero_grad(set_to_none=True); l.backward()
print("fwd+bwd                  %.1f ms" % tm(fbb))
net.enc.compact = False
print("fwd+bwd (full 16 slots)  %.1f ms" % tm(fbb))
for kc in (9, 6):
    net.enc.compact = False; net.enc.kcap = kc
    print(f"fwd+bwd dense kcap={kc}      %.1f ms" % tm(fbb))
net.enc.kcap = None

def fe():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l = net.features(o).float().sum()
    opt.zero_grad(set_to_none=True); l.backward()
net.enc.compact = True; net.enc.kcap = None
print("features-only fwd+bwd compact   %.1f ms" % tm(fe))
net.enc.compact = False
print("features-only fwd+bwd dense16   %.1f ms" % tm(fe))
net.enc.compact = True
def gr():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z2 = z.detach().requires_grad_(True); hh = h0[mb]; outs = []
        for t in range(T):
            hh = net.gru(z2[t], hh); outs.append(hh)
        l = net.actor(torch.stack(outs)).float().sum()
    opt.zero_grad(set_to_none=True); l.backward()
print("GRU loop + actor fwd+bwd        %.1f ms" % tm(gr))

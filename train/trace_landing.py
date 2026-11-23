"""trace_landing.py - step one landing episode with the student while printing teacher vs student actions."""
import sys
import numpy as np
import torch
from common import *

ck, level = sys.argv[1], int(sys.argv[2])
dev = device()
net = load_net(ck, dev); net.eval()
for seed in range(1, 40):
    env = ViperVecEnv(1, 1, "traffic", level, seed=seed, num_threads=1)
    env.reset()
    if env.observations[0, 49 + 1] > 0.5 and env.ticks()[0] < 5:
        break
    env.close()
print("seed", seed, "ticks", env.ticks())
h = net.initial_state(1, dev)
prev_ticks = env.ticks()[0]
for t in range(1200):
    obs = env.observations[0].copy()
    teacher = env.teacher_actions()[0]
    with torch.no_grad():
        lg, h = net.step(torch.from_numpy(obs)[None].to(dev), h)
        a, _, _ = sample_actions(lg, True)
    a = a.cpu().numpy().astype(np.int32)
    if t % 25 == 0 or (a[0] != teacher[0]).any() and t > 600 and t % 5 == 0:
        print(f"t={t:4d} agl={obs[1]*5000:6.1f} V={obs[3]*600:5.1f} pitch={np.degrees(np.arcsin(obs[4])):5.1f} gear={(obs[17]+1)/2:.2f} wow={obs[18]:+.0f} "
              f"loc={obs[35]:+.2f} gs={obs[34]:+.2f} extra={obs[44-5:44].round(2)} T={teacher.tolist()} S={a[0].tolist()}")
    env.step(a)
    tk = env.ticks()[0]
    if tk < prev_ticks:
        print("episode ended at t=", t, "reward", env.rewards[0]); break
    prev_ticks = tk

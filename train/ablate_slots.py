"""ablate_slots.py - landing success at a given level with optional input ablations (diagnostic)."""
import sys
import numpy as np
import torch
from common import *
ck, level, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
dev = device(); net = load_net(ck, dev); net.eval()
env = ViperVecEnv(128, 1, "traffic", level, seed=77); env.reset()
h = net.initial_state(128, dev)
prev_mode = env.observations[:, 49:56].argmax(1).copy()
res = {"takeoff": [0, 0], "land": [0, 0]}
for it in range(60000):
    obs = torch.from_numpy(env.observations).to(dev).clone()
    if mode == "noslots": obs[:, 65:] = 0.0                # all entity slots invalid
    elif mode == "atcland": obs[:, 37:44] = 0.0; obs[:, 37 + 4] = 1.0    # pretend ATC is always CLEARED_LAND
    elif mode == "both": obs[:, 65:] = 0.0; obs[:, 37:44] = 0.0; obs[:, 37 + 4] = 1.0
    lg, h = net.step(obs, h)
    a, _, _ = sample_actions(lg, True)
    _, r, te, tr = env.step(a.cpu().numpy().astype(np.int32))
    done = (te | tr).astype(bool)
    for i in np.nonzero(done)[0]:
        k = "land" if prev_mode[i] == 1 else "takeoff"
        res[k][1] += 1; res[k][0] += int(te[i] and r[i] > 0.5)
    if done.any(): h[torch.from_numpy(done).to(dev)] = 0
    prev_mode = np.where(done, env.observations[:, 49:56].argmax(1), prev_mode)
    if res["land"][1] >= 100: break
print(ck, "level", level, mode, {k: f"{v[0]}/{v[1]}" for k, v in res.items()})

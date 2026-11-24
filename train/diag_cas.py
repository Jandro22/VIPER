import sys
import numpy as np, torch
from collections import Counter
from common import *
import viper_binding as vb
ck, sc, lv = sys.argv[1], sys.argv[2], int(sys.argv[3])
dev = device(); net = load_net(ck, dev); net.eval()
env = ViperVecEnv(64, 1, sc, lv, seed=3); env.reset(); h = net.initial_state(64, dev)
c = Counter(); steps = []; t0 = np.zeros(64)
for it in range(1500):
    o = torch.from_numpy(env.observations).to(dev); lg, h = net.step(o, h); a, _, _ = sample_actions(lg, True)
    _, r, te, tr = env.step(a.cpu().numpy().astype(np.int32)); d = (te | tr).astype(bool)
    if d.any():
        lc = vb.last_crash(env._h)
        for i in np.nonzero(d)[0]:
            c[(int(lc[i][0]), int(lc[i][2] // 100 * 100), env.scenario_of()[i])] += 1; steps.append(it - t0[i]); t0[i] = it
        h[torch.from_numpy(d).to(dev)] = 0
    if sum(c.values()) >= 40: break
print(c.most_common(6)); print("median steps to end", np.median(steps))

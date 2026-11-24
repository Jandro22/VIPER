import sys, collections
import numpy as np, torch
from common import *
import viper_binding as vb
ck = sys.argv[1]; dev = device(); net = load_net(ck, dev); net.eval()
NAMES = {0: "none", 1: "terrain/hull", 2: "sink", 3: "lateral", 4: "nan", 5: "shot_down", 6: "traffic", 7: "friendly"}
for sc in ("bvr", "wvr"):
    N = 96; env = ViperVecEnv(N, 1, sc, 2, seed=123); env.reset(); h = net.initial_state(N, dev)
    cnt = collections.Counter(); n = 0; hl = []
    while n < 240:
        obs = torch.from_numpy(env.observations).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            lg, h = net.step(obs, h)
        a, _, _ = sample_actions(lg, True)
        lc_prev = None
        o, r, t, tr = env.step(a.cpu().numpy().astype(np.int32))
        done = (t | tr).astype(bool)
        if done.any():
            lc = vb.last_crash(env._h)
            for i in np.nonzero(done)[0]:
                n += 1
                if tr[i]: cnt["timeout"] += 1
                elif r[i] > 0.5: cnt["win"] += 1
                else:
                    cnt[NAMES.get(int(lc[i][0]), str(lc[i][0]))] += 1
                    if lc[i][0] == 1 and len(hl) < 14: hl.append((round(float(lc[i][1])), round(float(lc[i][2]))))
            h[torch.from_numpy(done).to(dev)] = 0.0
    print(sc, "hull samples (x,agl)", hl); print(sc, n, {k: round(v / n, 3) for k, v in cnt.most_common()})

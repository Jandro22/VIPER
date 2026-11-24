import sys, collections
import numpy as np, torch
from common import *
import viper_binding as vb
dev = device(); net = load_net(sys.argv[1], dev); net.eval()
sc = sys.argv[2]; found = 0
for seed in range(1, 60):
    env = ViperVecEnv(1, 1, sc, 2, seed=seed, num_threads=1); env.reset(); h = net.initial_state(1, dev); hist = []
    for t in range(3000):
        obs = env.observations[0].copy()
        lg, h = net.step(torch.from_numpy(obs)[None].to(dev), h); a, _, _ = sample_actions(lg, True)
        hist.append((t, obs[1]*5000, -obs[22]*150, np.degrees(np.arcsin(np.clip(obs[4],-1,1))), np.degrees(np.arctan2(obs[6], obs[7])), obs[13]*9, obs[3]*600))
        env.step(a.cpu().numpy().astype(np.int32))
        if env.terminals[0] or env.truncations[0]: break
    lc = vb.last_crash(env._h)[0]
    if env.terminals[0] and lc[0] == 1:
        found += 1; print("seed", seed, "crash t", t, "x", lc[1], "agl", lc[2])
        for r in hist[-14::2]: print("   t=%d agl=%.0f sink=%.0f pitch=%.0f roll=%.0f nz=%.1f V=%.0f" % r)
        if found >= 3: break
    env.close()

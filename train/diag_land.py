"""diag_land.py - termination state of failed landing episodes (terminal vs timeout, tick, agl, V, ILS cues)."""
import sys
import numpy as np
import torch
from common import *
import viper_binding as vb
ck, level, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = device(); net = load_net(ck, dev); net.eval()
E = 32
env = ViperVecEnv(E, 1, "traffic", level, seed=5); env.reset()
h = net.initial_state(E, dev)
last = env.observations.copy(); mode = env.observations[:, 49:56].argmax(1).copy(); shown = 0
for it in range(20000):
    obs = torch.from_numpy(env.observations).to(dev)
    lg, h = net.step(obs, h); a, _, _ = sample_actions(lg, True)
    last = env.observations.copy()
    _, r, te, tr = env.step(a.cpu().numpy().astype(np.int32))
    d = (te | tr).astype(bool)
    if d.any():
        lc = vb.last_crash(env._h)
        for i in np.nonzero(d)[0]:
            if mode[i] == 1 and r[i] < 0.5 and shown < n:
                o = last[i]
                print(f"env{i}: {'TIMEOUT' if tr[i] else 'terminal'} r={r[i]:+.2f} reason={lc[i][0]} x={lc[i][1]:.0f} agl={lc[i][2]:.0f} | "
                      f"V={o[3]*600:.1f} agl_obs={o[1]*5000:.0f} pitch={np.degrees(np.arcsin(o[4])):.1f} gs_dev={o[34]:+.2f} loc={o[35]:+.2f} wow={o[18]:+.0f} "
                      f"rwy_range_obs={o[31]:+.2f}")
                shown += 1
        h[torch.from_numpy(d).to(dev)] = 0
    mode = np.where(d, env.observations[:, 49:56].argmax(1), mode)
    if shown >= n: break
print("max_ticks check: episode limit is 2400 steps (240 s); a 6.5 km final at 78 m/s needs ~85 s")

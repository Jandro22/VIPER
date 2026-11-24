import sys
import numpy as np, torch
from common import *
import viper_binding as vb
ck = sys.argv[1]
dev = device(); net = load_net(ck, dev); net.eval()
for seed in (1, 2, 3, 4):
    env = ViperVecEnv(1, 1, "cas", 1, seed=seed, num_threads=1); env.reset(); h = net.initial_state(1, dev)
    rel = None; rows = []
    for t in range(3000):
        obs = env.observations[0].copy(); teach = env.teacher_actions()[0]
        o = torch.from_numpy(obs)[None].to(dev); lg, h = net.step(o, h); a, _, _ = sample_actions(lg, True)
        a = a.cpu().numpy().astype(np.int32)
        if a[0, 5] != 0 and rel is None: rel = t
        if rel is not None and (t - rel) % 10 == 0 and t - rel < 400:
            rows.append((t - rel, obs[29]*4, obs[49+7], obs[49+8]*180, obs[49+10], obs[1]*5000, 0, teach[1], a[0,1], teach[0], a[0,0]))
        env.step(a)
        if env.terminals[0] or env.truncations[0]: break
    lc = vb.last_crash(env._h)[0]
    print(f"seed{seed} end t={t} reason={lc[0]} rew={env.rewards[0]:+.2f} release_t={rel}")
    for r in rows[:25]: print("  dt=%3d bombs=%.1f rng=%.2f brg=%+.0f dAlt=%+.2f agl=%.0f x=%d troll=%d sroll=%d tpitch=%d spitch=%d" % r)
    env.close()

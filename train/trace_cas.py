import sys
import numpy as np, torch
from common import *
import viper_binding as vb
ck = sys.argv[1]
dev = device(); net = load_net(ck, dev); net.eval()
for seed in (1, 2, 3):
    env = ViperVecEnv(1, 1, "cas", 1, seed=seed, num_threads=1); env.reset(); h = net.initial_state(1, dev)
    minagl = 1e9; tw = 0; sw = 0; rows = []
    for t in range(3000):
        obs = env.observations[0].copy(); teach = env.teacher_actions()[0]
        o = torch.from_numpy(obs)[None].to(dev); lg, h = net.step(o, h); a, _, _ = sample_actions(lg, True)
        a = a.cpu().numpy().astype(np.int32)
        minagl = min(minagl, obs[1] * 5000)
        if teach[5] != 0: tw += 1; rows.append((t, obs[1] * 5000, obs[29] * 4, teach[5], a[0, 5], teach[0], a[0, 0]))
        if a[0, 5] != 0: sw += 1
        env.step(a)
        if env.rewards[0] != 0 and (env.terminals[0] or env.truncations[0]): break
    lc = vb.last_crash(env._h)[0]
    print(f"seed{seed}: ended t={t} reason={lc[0]} x={lc[1]:.0f} agl={lc[2]:.0f} reward={env.rewards[0]:+.2f} min_agl={minagl:.0f} teacher_weapon_frames={tw} student_weapon_frames={sw}")
    for r in rows[:4]: print("   t=%d agl=%.0f bombs_obs=%.1f teacher_w=%d student_w=%d teacher_pitch=%d student_pitch=%d" % r)
    env.close()

import numpy as np
from common import *
import viper_binding as vb
for seed in (1, 2, 3):
    env = ViperVecEnv(1, 1, "cas", 1, seed=seed, num_threads=1); env.reset()
    rel = None
    for t in range(3000):
        obs = env.observations[0].copy(); a = env.teacher_actions().copy()
        if a[0,5] != 0 and rel is None: rel = t; print(" first weapon t=%d agl=%.0f cue34=%+.3f lat=%+.3f brg=%+.2f gs=%.0f" % (t, obs[1]*5000, obs[34], obs[35]*500, obs[49+8]*180, obs[3]*600))
        if rel is not None and (t-rel) % 20 == 0 and t-rel < 200: print("   dt=%d agl=%.0f rng=%.2f brg=%+.0f bombs=%.1f" % (t-rel, obs[1]*5000, obs[49+7], obs[49+8]*180, obs[29]*4))
        env.step(a.astype(np.int32))
        if env.terminals[0] or env.truncations[0]: break
    print(f"seed{seed} scripted end t={t} rew={env.rewards[0]:+.2f} release_t={rel} reason={vb.last_crash(env._h)[0][0]}")
    env.close()

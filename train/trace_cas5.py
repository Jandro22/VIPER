import numpy as np
from common import *
env = ViperVecEnv(1, 1, "cas", 1, seed=1, num_threads=1); env.reset()
for t in range(700):
    obs = env.observations[0].copy(); a = env.teacher_actions().copy()
    env.step(a.astype(np.int32))
    r = float(env.rewards[0])
    if abs(r) > 0.02: print(t, "rew %+.3f" % r, "cue %+.2f" % obs[34], "bombs", obs[29]*4)
    if env.terminals[0] or env.truncations[0]: print("end", t); break

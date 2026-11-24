import numpy as np
from common import *
import viper_binding as vb
env = ViperVecEnv(1, 1, "cas", 1, seed=1, num_threads=1); env.reset()
for t in range(400):
    obs = env.observations[0].copy(); a = env.teacher_actions().copy()
    if t % 10 == 0 or a[0,5] != 0: print(t, "cue34=%+.3f lat=%+.1f agl=%.0f gs=%.0f w=%d bombs=%.0f" % (obs[34], obs[35]*500, obs[1]*5000, obs[3]*600, a[0,5], obs[29]*4))
    env.step(a.astype(np.int32))
    if env.terminals[0] or env.truncations[0]: print("end", t, vb.last_crash(env._h)[0]); break

import sys, numpy as np
from common import *
import viper_binding as vb
sc, lv = sys.argv[1], int(sys.argv[2]); N = 64
env = ViperVecEnv(N, 1, sc, lv, seed=7, num_threads=8); env.reset()
done = succ = 0
for t in range(6000):
    a = env.teacher_actions().astype(np.int32); env.step(a)
    d = (env.terminals | env.truncations) > 0
    done += int(d.sum()); succ += int(((env.rewards > 0.5) & d).sum())
    if done >= 240: break
print(sc, lv, "log", vb.log(env._h))

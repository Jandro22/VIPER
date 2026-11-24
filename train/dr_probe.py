import sys, os, collections
import numpy as np
from common import *
import viper_binding as vb
sc = sys.argv[1]; lv = int(sys.argv[2]); dr = float(sys.argv[3]); EPS = int(sys.argv[4]) if len(sys.argv) > 4 else 120
N = 48
env = ViperVecEnv(N, 1, sc, lv, seed=5); env.reset(); vb.set_dr_scale(env._h, dr, 1)
NAMES = {0: "none", 1: "hull/terrain", 2: "sink", 3: "lateral", 4: "nan", 5: "shot", 6: "traffic", 7: "friendly"}
cnt = collections.Counter(); n = 0; ex = []
while n < EPS:
    a = env.teacher_actions().astype(np.int32)
    o, r, t, tr = env.step(a)
    d = (t | tr).astype(bool)
    if d.any():
        lc = vb.last_crash(env._h)
        for i in np.nonzero(d)[0]:
            n += 1
            if tr[i]: cnt["timeout"] += 1
            elif r[i] > 0.5: cnt["success"] += 1
            else:
                k = NAMES.get(int(lc[i][0]), "?"); cnt[k] += 1
                if len(ex) < 8: ex.append((k, round(float(lc[i][1])), round(float(lc[i][2]))))
print(sc, "L%d dr=%.2f" % (lv, dr), dict(cnt), "| failures (reason,x,agl):", ex)

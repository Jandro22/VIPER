"""diag_teacher_leak.py - does querying the scripted teacher change what a policy sees?

`viper_autopilot_action()` is called on the live env to label states during BC. If it writes into state that write_obs() reads (e.g. JetState.target ->
entity-slot flag f[10] "this is my designated target"), the clone is trained on observations that never occur at evaluation time. This runs the same
policy on the same first episodes twice: (a) normally, (b) calling env.teacher_actions() before every step and DISCARDING the result.
(b) differing from (a) means the query has observable side effects. usage: python train/diag_teacher_leak.py ckpt.pt [--dr 0 1]"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer")); sys.path.insert(0, HERE)
from common import ViperVecEnv
import viper_binding as vb
import eval_matrix as em

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--scenario", default="sead"); ap.add_argument("--level", type=int, default=2)
ap.add_argument("--dr", type=float, nargs="+", default=[0.0, 1.0]); ap.add_argument("--envs", type=int, default=512)
a = ap.parse_args(); N = a.envs
for dr in a.dr:
    res = []
    for query in (False, True):
        env = ViperVecEnv(N, 1, a.scenario, a.level, seed=1000); env.reset(); vb.set_dr_scale(env._h, float(dr), 1)
        agent = em.Agent(a.ckpt, N); agent.reset(); done = np.zeros(N, bool); win = np.zeros(N, bool); flag = n = 0
        for _ in range(6000):
            if query: env.teacher_actions()
            o = np.asarray(env.observations)
            slots = o[:, 65:].reshape(N, 16, 14)                       # 49 ownship + 16 intent, then 16 x 14 entity slots
            flag += float(((slots[:, :, 0] > 0.5) & (slots[:, :, 10] > 0.5)).any(1).mean()); n += 1
            _, r, t, tr = env.step(agent.step_actions(env)); d = (t | tr).astype(bool); fin = d & ~done
            win |= fin & (r > 0.5) & ~tr.astype(bool); done |= fin; agent.done(d)
            if done.all(): break
        env.close(); res.append((win.mean(), flag / n))
    print(f"{os.path.basename(a.ckpt)} {a.scenario} dr {dr:g}: plain eval {res[0][0]:.1%} (ticks with a designated-target flag {res[0][1]:.0%}) | "
          f"teacher queried each step {res[1][0]:.1%} (flag {res[1][1]:.0%})")

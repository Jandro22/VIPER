"""eval_lookahead.py - A/B: pure policy vs policy + test-time C99 lookahead (3 s, 6 candidate escapes) on a missile launch warning.
usage: python train/eval_lookahead.py [ckpt] [scenario] [episodes]"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import load_net, ViperVecEnv, device, ROOT
import viper_binding as vb
from models.entity_attention import sample_actions

ck = sys.argv[1] if len(sys.argv) > 1 else "unified_gpu_v6.pt"
sc = sys.argv[2] if len(sys.argv) > 2 else "bvr"
EPS = int(sys.argv[3]) if len(sys.argv) > 3 else 192
dev = device()
net = load_net(ck if os.path.exists(ck) else os.path.join(ROOT, "train", "checkpoints", ck), dev).eval()
HOLD, HORIZON, MARGIN = 15, 30, 3.0
from export_c99 import export
NNC = vb.nn_load(export(ck if os.path.exists(ck) else os.path.join(ROOT, 'train', 'checkpoints', ck), os.path.join(ROOT, 'train', 'checkpoints', '_la.vnn')))


def run(use_la):
    N = 48
    env = ViperVecEnv(N, 1, sc, 2, seed=321)
    env.reset()
    h = net.initial_state(N, dev)
    hold = [None] * N
    cool = [0] * N
    done_n = win = 0
    calls = used = 0
    t_la = 0.0
    while done_n < EPS:
        obs = torch.from_numpy(env.observations).to(dev)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            lg, h = net.step(obs, h)
        a = sample_actions(lg, True)[0].cpu().numpy().astype(np.int32)
        if use_la:
            for i in range(N):
                cool[i] -= 1
                if hold[i] is None and cool[i] <= 0:
                    if vb.agent_debug(env._h, i)[2] == 3:               # RWR launch warning
                        t0 = time.perf_counter()
                        best, scores = vb.lookahead(env._h, i, 0, HORIZON, HOLD, NNC, h[i].float().cpu().numpy().tobytes())
                        t_la += time.perf_counter() - t0
                        calls += 1
                        cool[i] = 10
                        if best != 0 and scores[best] > scores[0] + MARGIN:
                            hold[i] = [best, 0]
                            used += 1
                if hold[i] is not None:
                    k, s = hold[i]
                    ca = vb.la_action(k, s, HOLD)
                    if ca is None:
                        hold[i] = None
                    else:
                        a[i, :] = ca
                        hold[i][1] += 1
        _, r, t, tr = env.step(a)
        d = (t | tr).astype(bool)
        for i in np.nonzero(d)[0]:
            done_n += 1
            win += int(r[i] > 0.5 and not tr[i])
            hold[i] = None
        if d.any():
            h[torch.from_numpy(d).to(dev)] = 0.0
    env.close()
    return win / done_n, done_n, calls, used, (t_la / max(calls, 1)) * 1e3


for use in (False, True):
    w, n, c, u, ms = run(use)
    print(f"{'policy+lookahead' if use else 'policy only     '} {sc}: win {w:.3f} over {n} eps" + (f" | lookahead calls {c}, overrides {u}, {ms:.2f} ms/call" if use else ""))

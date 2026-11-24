"""common.py - shared helpers for BC / PPO / eval scripts."""
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from viper_puffer import ViperVecEnv, ACT_BINS, OBS_DIM, SCENARIOS  # noqa: E402,F401
from models.entity_attention import ViperNet, sample_actions, OWN_DIM  # noqa: E402,F401

MODE_NAMES = ["takeoff", "land", "escort", "air", "sead", "cas", "rtb"]


def load_config(path):
    """Tiny flat `key: value` YAML reader (no pyyaml dependency)."""
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line or ":" not in line:
                continue
            k, v = [x.strip() for x in line.split(":", 1)]
            for cast in (int, float):
                try:
                    v = cast(v)
                    break
                except ValueError:
                    continue
            else:
                if v.lower() in ("true", "false"):
                    v = v.lower() == "true"
            cfg[k] = v
    return cfg


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_net(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    net = ViperNet.from_state_dict(sd).to(dev)
    net.load_state_dict(sd)
    return net


@torch.no_grad()
def evaluate(net, dev, scenario="traffic", level=0, n_envs=128, episodes=400, deterministic=True, seed=123,
             acmi_dir=None, acmi_count=4, max_vec_steps=200000, num_agents=1):
    """Roll the policy; classify every finished episode as success / crash / timeout, per mission mode."""
    env = ViperVecEnv(n_envs, num_agents, scenario, level, seed=seed)
    env.reset()
    net.eval()
    h = net.initial_state(env.total_agents, dev)
    amp_enabled = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    res = {}
    done_total = 0
    rec_n = 0
    recording = False
    mode_prev = env.observations[:, OWN_DIM:OWN_DIM + 7].argmax(1).copy()
    t0 = time.time()
    for it in range(max_vec_steps):
        obs = torch.from_numpy(env.observations).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits, h = net.step(obs, h)
        a, _, _ = sample_actions(logits, deterministic)
        o, r, t, tr = env.step(a.cpu().numpy().astype(np.int32))
        done = (t | tr).astype(bool)
        if acmi_dir and recording:
            recording = env.acmi_record()
        for i in np.nonzero(done)[0]:
            m = MODE_NAMES[int(mode_prev[i])]
            kind = "timeout" if tr[i] else ("success" if r[i] > 0.5 else "crash")
            d = res.setdefault(m, {"success": 0, "crash": 0, "timeout": 0})
            d[kind] += 1
            done_total += 1
        if done.any():
            h[torch.from_numpy(done).to(dev)] = 0.0
        mode_prev = np.where(done, env.observations[:, OWN_DIM:OWN_DIM + 7].argmax(1), mode_prev)
        if acmi_dir and not recording and rec_n < acmi_count and env.observations[0, OWN_DIM:OWN_DIM + 7].max() > 0:
            os.makedirs(acmi_dir, exist_ok=True)
            mname = MODE_NAMES[int(env.observations[0, OWN_DIM:OWN_DIM + 7].argmax())]
            env.acmi_start(0, os.path.join(acmi_dir, f"ep{rec_n}_{mname}.acmi"), f"VIPER {scenario} {mname}")
            recording = True
            rec_n += 1
        if done_total >= episodes:
            break
    env.close()
    tot = {"success": 0, "crash": 0, "timeout": 0}
    for d in res.values():
        for k in tot:
            tot[k] += d[k]
    n = max(1, sum(tot.values()))
    res["all"] = dict(tot, rate=tot["success"] / n, n=n, seconds=time.time() - t0)
    for m, d in res.items():
        if m != "all":
            d["rate"] = d["success"] / max(1, d["success"] + d["crash"] + d["timeout"])
            d["n"] = d["success"] + d["crash"] + d["timeout"]
    return res


def print_eval(res):
    for m, d in res.items():
        print(f"  {m:8s} n={d['n']:4d} success={d['success']:4d} crash={d['crash']:4d} timeout={d['timeout']:3d}  rate={d['rate']:.1%}")

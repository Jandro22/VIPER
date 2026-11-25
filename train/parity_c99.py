"""parity_c99.py - export a checkpoint to the C99 .bin format and verify it against PyTorch (logits, GRU state, greedy actions).

  python train/parity_c99.py train/checkpoints/exp3a_sead_dr.pt --scenario sead --level 2     # writes train/checkpoints/c99/exp3a_sead_dr.bin
Uses the already-built build/viper_nn.dll (build it with the cl line in build/cycle3_2a_parity.py if it is missing). Exit code 1 on any failure."""
import argparse
import ctypes
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
from common import ViperVecEnv, ViperNet
from export_c99 import export
from models.entity_attention import sample_actions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--scenario", default="mixed"); ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--obs", type=int, default=300); ap.add_argument("--out-dir", default=os.path.join(ROOT, "train", "checkpoints", "c99"))
    a = ap.parse_args()
    dll = os.path.join(ROOT, "build", "viper_nn.dll")
    if not os.path.isfile(dll): raise SystemExit(f"{dll} missing")
    L = ctypes.CDLL(dll); L.viper_nn_load.restype = ctypes.c_void_p; L.viper_nn_load.argtypes = [ctypes.c_char_p]; L.viper_nn_step.argtypes = [ctypes.c_void_p] * 5
    env = ViperVecEnv(1, 1, a.scenario, a.level, seed=11, num_threads=1); env.reset(); rng = np.random.default_rng(1); obs = []
    for _ in range(a.obs):
        obs.append(np.array(env.observations[0], dtype=np.float32))
        env.step(np.array([[5, 5, 6, 4, 0, 0, 0]], np.int32) + (rng.random((1, 7)) < 0.2).astype(np.int32) * rng.integers(-1, 2, (1, 7)).clip(0))
    env.close(); fails = 0
    os.makedirs(a.out_dir, exist_ok=True)
    for ck in a.checkpoints:
        stem = os.path.splitext(os.path.basename(ck))[0]; out = os.path.join(a.out_dir, stem + ".bin")
        export(ck, out)
        sd = torch.load(ck, map_location="cpu", weights_only=False); sd = sd["model"] if "model" in sd else sd
        net = ViperNet.from_state_dict(sd); net.load_state_dict(sd); net.eval()
        nn_c = L.viper_nn_load(out.encode()); assert nn_c, f"viper_nn_load failed for {out}"
        h = net.initial_state(1, torch.device("cpu")); hc = np.zeros(net.hidden, np.float32); err, agree = 0.0, 0
        for o in obs:
            with torch.no_grad(): lg, h = net.step(torch.from_numpy(o)[None], h)
            lc = np.zeros(45, np.float32); ac = np.zeros(7, np.int32)
            L.viper_nn_step(nn_c, o.ctypes.data, hc.ctypes.data, lc.ctypes.data, ac.ctypes.data)
            err = max(err, float(np.abs(lc - lg[0].numpy()).max()), float(np.abs(hc - h[0].numpy()).max()))
            agree += int((sample_actions(lg, True)[0][0].numpy().astype(np.int32) == ac).all())
        ok = err < 1e-4 and agree == len(obs); fails += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {stem}: wrote {out} ({os.path.getsize(out)} B); max|logit/state err| {err:.2e}, greedy agreement {agree}/{len(obs)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

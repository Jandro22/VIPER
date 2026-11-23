"""sweep_optuna.py - hyper-parameter sweep for train_pufferl.py (PufferLib Protein is unavailable here).

Uses Optuna (TPE) when installed, otherwise a Sobol-like quasi-random search that refines around the best trial.
Objective = TRUE mission completion rate over the trainer's last episodes (not the shaped reward).
usage: python train/sweep_optuna.py --config train/configs/stage1_flight_traffic.yaml --init train/checkpoints/bc_l3.pt
                                    --trials 8 --steps 15000000
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPACE = {                      # name: (low, high, log-scale)
    "lr": (3e-5, 5e-4, True),
    "ent_coef": (5e-4, 1e-2, True),
    "gae_lambda": (0.9, 0.99, False),
    "clip": (0.1, 0.3, False),
}


def run_trial(config, init, steps, params, tag, extra=()):
    with open(config) as f:
        lines = [l for l in f.read().splitlines() if l.split(":")[0].strip() not in params]
    lines += [f"{k}: {v}" for k, v in params.items()]
    lines = [l for l in lines if not l.startswith("name:")] + [f"name: sweep_{tag}"]
    tmp = os.path.join(tempfile.gettempdir(), f"viper_sweep_{tag}.yaml")
    open(tmp, "w").write("\n".join(lines) + "\n")
    cmd = [sys.executable, os.path.join(HERE, "train_pufferl.py"), "--config", tmp, "--total-steps", str(steps), *extra]
    if init:
        cmd += ["--init", init]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.search(r"RESULT mission_rate=([0-9.]+)", out)
    return float(m.group(1)) if m else 0.0


def sample(rng, u):
    return {k: float(np.exp(lo_hi[0] * 0 + np.log(lo_hi[0]) + u[i] * (np.log(lo_hi[1]) - np.log(lo_hi[0])))) if lo_hi[2]
            else float(lo_hi[0] + u[i] * (lo_hi[1] - lo_hi[0])) for i, (k, lo_hi) in enumerate(SPACE.items())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--steps", type=int, default=15_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    results = []
    try:
        import optuna
        def objective(trial):
            p = {k: (trial.suggest_float(k, lo, hi, log=lg)) for k, (lo, hi, lg) in SPACE.items()}
            return run_trial(a.config, a.init, a.steps, p, f"t{trial.number}")
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=a.seed))
        study.optimize(objective, n_trials=a.trials)
        print("best", study.best_value, study.best_params)
    except ImportError:
        print("optuna not installed -> Sobol-style quasi-random search with local refinement")
        rng = np.random.default_rng(a.seed)
        d = len(SPACE)
        best, best_u = -1.0, None
        for t in range(a.trials):
            if best_u is None or t < a.trials // 2:
                u = (rng.random(d) + t * 0.6180339887) % 1.0               # low-discrepancy-ish
            else:
                u = np.clip(best_u + rng.normal(0, 0.12, d), 0, 1)         # refine around the incumbent
            params = sample(rng, u)
            score = run_trial(a.config, a.init, a.steps, params, f"t{t}")
            results.append({"trial": t, "score": score, **params})
            print(json.dumps(results[-1]), flush=True)
            if score > best:
                best, best_u = score, u
        top = max(results, key=lambda r: r["score"])
        print("best", json.dumps(top))

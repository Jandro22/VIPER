"""common.py - shared helpers for the training and evaluation scripts."""
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "puffer"))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import LEVELS, SCENARIOS, METRIC_NAMES  # noqa: E402,F401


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


def discount(dt, tau):
    """per-decision discount for a horizon given in SECONDS (design doc 8.2): changing the brain rate keeps the problem."""
    return math.exp(-dt / tau)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - h) / d, (c + h) / d


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t_interval(values):
    """mean and 95 % t-interval over training seeds."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < 2:
        return float(v.mean()), float("nan"), float("nan")
    half = _T95.get(n - 1, 1.96) * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)

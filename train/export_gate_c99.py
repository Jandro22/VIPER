"""Export a trained soft specialist gate for core/src/viper_router.c.
Usage: python train/export_gate_c99.py soft_gate.pt [gate.vgt]
"""
import os
import struct
import sys

import numpy as np
import torch


def export(checkpoint, output):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    hidden = int(sd["fc1.weight"].shape[0])
    experts = int(sd["gate.weight"].shape[0])
    if experts != 5 or sd["fc1.weight"].shape[1] != 289:
        raise ValueError("expected a 289-input gate over five specialists")
    names = ["fc1.weight", "fc1.bias", "gate.weight", "gate.bias"]
    with open(output, "wb") as f:
        f.write(b"VGT1"); f.write(struct.pack("2i", hidden, experts))
        for name in names:
            f.write(np.ascontiguousarray(sd[name].float().numpy()).ravel().tobytes())
    return output


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(src), "gate.vgt")
    print("wrote", export(src, dst), os.path.getsize(dst), "bytes")

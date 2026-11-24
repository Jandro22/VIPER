"""export_onnx.py - export the deployable actor (no critic, no privileged state) to ONNX.

inputs : obs [B,289] float32, h_in [B,128] float32
outputs: 7 factorised logits tensors (branch bins 11,11,7,5,2,5,4) + h_out [B,128]
usage  : python train/models/export_onnx.py --ckpt train/checkpoints/stage3_final.pt --out train/checkpoints/viper_pilot.onnx
"""
import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.entity_attention import ViperNet, ActorOnly, ACT_BINS, OBS_DIM  # noqa: E402


class ExportActor(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.actor = ActorOnly(net)

    def forward(self, obs, h_in):
        logits, h_out = self.actor(obs, h_in)
        return (*torch.split(logits, list(ACT_BINS), dim=-1), h_out)


def export(ckpt, out, opset=17):
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        net = ViperNet.from_state_dict(sd)          # works for both the 331k and the --fast-net (91k) presets
        net.load_state_dict(sd)
    else:
        net = ViperNet()
    net.eval()
    m = ExportActor(net).eval()
    obs = torch.rand(2, OBS_DIM) * 2 - 1
    h = torch.zeros(2, net.hidden)
    names_out = [f"logits_{i}" for i in range(len(ACT_BINS))] + ["h_out"]
    axes = {"obs": {0: "B"}, "h_in": {0: "B"}, **{n: {0: "B"} for n in names_out}}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.onnx.export(m, (obs, h), out, input_names=["obs", "h_in"], output_names=names_out, dynamic_axes=axes,
                      opset_version=opset, dynamo=False)
    return net, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default="train/checkpoints/viper_pilot.onnx")
    a = ap.parse_args()
    _, out = export(a.ckpt, a.out)
    print("exported", out, f"{os.path.getsize(out) / 1e6:.2f} MB")

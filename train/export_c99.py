"""export_c99.py - write the actor weights of a ViperNet checkpoint as a flat float32 blob for core/src/viper_nn.c.
usage: python train/export_c99.py unified_gpu_v6.pt [out.vnn]"""
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import ViperNet, ROOT


def export(ck, out):
    p = ck if os.path.exists(ck) else os.path.join(ROOT, "train", "checkpoints", ck)
    sd = torch.load(p, map_location="cpu", weights_only=False)
    sd = sd["model"] if "model" in sd else sd
    net = ViperNet.from_state_dict(sd)
    net.load_state_dict(sd)
    s = {k: v.detach().float().numpy() for k, v in net.state_dict().items()}
    fl = lambda a: np.ascontiguousarray(a, dtype=np.float32).ravel()
    if net.architecture == "legacy":
        names = ["enc.mlp.0.weight", "enc.mlp.0.bias", "enc.mlp.2.weight", "enc.mlp.2.bias", "enc.gate.weight", "enc.gate.bias",
                 "enc.out.0.weight", "enc.out.0.bias", "fuse.0.weight", "fuse.0.bias", "fuse.1.weight", "fuse.1.bias",
                 "fuse.3.weight", "fuse.3.bias", "fuse.4.weight", "fuse.4.bias", "gru.weight_ih", "gru.weight_hh", "gru.bias_ih",
                 "gru.bias_hh", "actor.weight", "actor.bias"]
        with open(out, "wb") as f:
            f.write(b"VNN1")
            f.write(struct.pack("4i", net.hidden, net.enc.d, net.enc.ctx, s["fuse.0.weight"].shape[0]))
            for k in names: f.write(fl(s[k]).tobytes())
    else:
        token_e, task_e = net.enc.n_experts, net.task_moe.n_experts
        with open(out, "wb") as f:
            f.write(b"VNN2")
            f.write(struct.pack("7i", net.hidden, net.enc.d, net.enc.ctx, s["fuse.0.weight"].shape[0],
                                token_e, task_e, int(net.use_gru)))
            names = ["enc.token_embed.weight", "enc.token_embed.bias", "enc.token_router.weight", "enc.token_router.bias"]
            for i in range(token_e): names += [f"enc.token_experts.{i}.weight", f"enc.token_experts.{i}.bias"]
            names += ["enc.gate.weight", "enc.gate.bias", "enc.self_q.weight", "enc.self_k.weight", "enc.self_v.weight",
                      "enc.self_out.weight", "enc.self_out.bias", "enc.query.weight", "enc.query.bias",
                      "enc.cross_key.weight", "enc.cross_value.weight", "enc.out.0.weight", "enc.out.0.bias",
                      "fuse.0.weight", "fuse.0.bias", "fuse.1.weight", "fuse.1.bias",
                      "fuse.3.weight", "fuse.3.bias", "fuse.4.weight", "fuse.4.bias",
                      "task_moe.router.weight", "task_moe.router.bias"]
            for i in range(task_e):
                names += [f"task_moe.experts.{i}.0.weight", f"task_moe.experts.{i}.0.bias",
                          f"task_moe.experts.{i}.1.weight", f"task_moe.experts.{i}.1.bias",
                          f"task_moe.experts.{i}.3.weight", f"task_moe.experts.{i}.3.bias"]
            if net.use_gru:
                names += ["gru.weight_ih", "gru.weight_hh", "gru.bias_ih", "gru.bias_hh"]
            else:
                names += ["head_proj.0.weight", "head_proj.0.bias"]
            names += ["actor.weight", "actor.bias"]
            for k in names: f.write(fl(s[k]).tobytes())
    return out


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "train", "checkpoints", "viper_pilot.vnn")
    print("wrote", export(sys.argv[1], out), os.path.getsize(out), "bytes")

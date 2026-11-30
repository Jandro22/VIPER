"""export_c99.py - write a typed-entity brain checkpoint as the C99 .bin read by core/src/viper_nn.c: a header with the interface
schema hash, then the weights in the library's order.  A brain with none of the amendment 6 options is written as VNN3,
byte for byte as before; residual blocks, a hidden size other than 128 x width, or --fp16 give a VNN4 file (float16 halves the
size; the runtime widens it to float32 at load).
usage: python train/export_c99.py ckpt.pt out.bin [--fp16]"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iface import SCHEMA_HASH, OWN_DIM, ENT_DIM  # noqa: E402
from models.entity_attention import load_policy  # noqa: E402


def export(net, path, fp16=False):
    if net.arch != "brain":
        raise ValueError("only the typed-entity brain is deployable; the legacy encoder exists for the ablation ladder only")
    L = lambda m: [m.weight, m.bias]
    t = [net.type_w, net.type_b] + L(net.l1) + L(net.l2) + [net.type_emb]
    if net.self_attn:
        t += [net.sq.weight, net.sk.weight, net.sv.weight] + L(net.so)
    t += L(net.o1) + L(net.o2) + L(net.wq) + [net.wk.weight, net.wv.weight] + L(net.wo)
    t += [net.gru.weight_ih, net.gru.weight_hh, net.gru.bias_ih, net.gru.bias_hh, net.wp.weight, net.null_w, net.null_e, net.head_w, net.head_b]
    for blk in net.trunk_blocks:
        t += [blk.ln.weight, blk.ln.bias] + L(blk.w1) + L(blk.w2)
    flags = int(net.self_attn) | (2 if net.radar_head else 0) | (4 if net.commit_head else 0)
    v4 = bool(fp16) or net.blocks > 0 or net.hidden != int(128 * net.width)
    with open(path, "wb") as f:
        if v4:
            f.write(b"VNN4")
            f.write(struct.pack("<11I", 4, SCHEMA_HASH, net.d_in, net.d, net.o, net.hidden, flags, OWN_DIM, ENT_DIM, net.blocks, int(bool(fp16))))
        else:
            f.write(b"VNN3")
            f.write(struct.pack("<9I", 3, SCHEMA_HASH, net.d_in, net.d, net.o, net.hidden, flags, OWN_DIM, ENT_DIM))
        for p in t:
            f.write(np.ascontiguousarray(p.detach().cpu().float().numpy(), dtype="<f2" if fp16 else "<f4").tobytes())
    return sum(p.numel() for p in t)


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--fp16"]
    if len(args) != 2:
        raise SystemExit(__doc__)
    net, _ = load_policy(args[0], "cpu")
    n = export(net, args[1], fp16="--fp16" in sys.argv)
    print(f"wrote {args[1]}: {n:,} weights ({os.path.getsize(args[1]):,} bytes)")

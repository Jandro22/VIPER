"""export_c99.py - write a typed-entity brain checkpoint as the C99 .bin read by core/src/viper_nn.c: a header with the interface
schema hash, then the weights in the library's order.  A brain with none of the amendment 6 options is written as VNN3,
byte for byte as before; residual blocks, a hidden size other than 128 x width, or --fp16 give a VNN4 file (float16 halves the
size; the runtime widens it to float32 at load).  A brain that reads the observation extension, or --v5, gives VNN5: VNN4 plus
a declaration of every input and output shape, which the runtime checks against its own.  Mission conditioning (flag bit
8) and the layer-normalised GRU (bit 16) are VNN5 only; their weights follow the blocks.
usage: python train/export_c99.py ckpt.pt out.bin [--fp16] [--v5]"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iface import (SCHEMA_HASH, OWN_DIM, ENT_DIM, BASE_OBS_DIM, EXT_VERSION, EXT_DIM, N_SLOTS, N_TYPES, MASK_DIM,  # noqa: E402
                   NB, ACT_BINS)
from models.entity_attention import load_policy  # noqa: E402


def export(net, path, fp16=False, v5=False):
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
    if net.film is not None:
        t += L(net.film)
    if net.ln_gru:
        t += [net.ln_gain, net.ln_bias]
    flags = (int(net.self_attn) | (2 if net.radar_head else 0) | (4 if net.commit_head else 0) | (8 if net.film is not None else 0)
             | (16 if net.ln_gru else 0))
    v5 = bool(v5) or net.ext or net.ln_gru                    # the newer flag bits are only defined in VNN5
    v4 = bool(fp16) or net.blocks > 0 or net.hidden != int(128 * net.width)
    head = [SCHEMA_HASH, net.d_in, net.d, net.o, net.hidden, flags, OWN_DIM, ENT_DIM]
    with open(path, "wb") as f:
        if v5:
            ext = EXT_DIM if net.ext else 0
            shapes = [EXT_VERSION if ext else 0, ext, BASE_OBS_DIM + ext, N_SLOTS, N_TYPES, MASK_DIM, NB, *ACT_BINS]
            words = [5, *head, net.blocks, int(bool(fp16)), *shapes]
            f.write(b"VNN5")
        elif v4:
            words = [4, *head, net.blocks, int(bool(fp16))]
            f.write(b"VNN4")
        else:
            words = [3, *head]
            f.write(b"VNN3")
        f.write(struct.pack(f"<{len(words)}I", *words))
        for p in t:
            f.write(np.ascontiguousarray(p.detach().cpu().float().numpy(), dtype="<f2" if fp16 else "<f4").tobytes())
    return sum(p.numel() for p in t)


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x not in ("--fp16", "--v5")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    net, _ = load_policy(args[0], "cpu")
    n = export(net, args[1], fp16="--fp16" in sys.argv, v5="--v5" in sys.argv)
    print(f"wrote {args[1]}: {n:,} weights ({os.path.getsize(args[1]):,} bytes)")

"""brain_recur.py - the typed-entity brain's recurrent core over a whole training sequence, with a hand-written backward pass.

Per step it is exactly ViperPolicy.recur():  q = wq([o, h]);  c = attention(q, K, V, valid);  h = GRUCell([o, wo(c) * any], h).
Left to autograd, the 64-step loop spends almost all its time on bookkeeping for hundreds of small operations.  Here every
product that does not need h is computed once for all steps, the loop does the dozen that do, and every weight gradient is one
large matrix product after the loop.  Full float32 precision.  Checked against the autograd loop by tests/test_policy_fast.py."""
import torch

NEG = -1.0e4


class BrainUnroll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, K, V, valid, h0, done_prev, wq_w, wq_b, wo_w, wo_b, w_ih, w_hh, b_ih, b_hh):
        """o [T,B,O]; K, V [T,B,heads,slots,hd]; valid [T,B,slots] bool; h0 [B,H]; done_prev [T,B] -> H [T,B,H]."""
        with torch.autocast("cuda", enabled=False):                      # callers train under bf16 autocast; this runs in float32
            return BrainUnroll._forward(ctx, o, K, V, valid, h0, done_prev, wq_w, wq_b, wo_w, wo_b, w_ih, w_hh, b_ih, b_hh)

    @staticmethod
    def backward(ctx, dH):
        with torch.autocast("cuda", enabled=False):
            return BrainUnroll._backward(ctx, dH)

    @staticmethod
    def _forward(ctx, o, K, V, valid, h0, done_prev, wq_w, wq_b, wo_w, wo_b, w_ih, w_hh, b_ih, b_hh):
        T, B, O = o.shape
        nh, S, hd = K.shape[2:]
        d, H = nh * hd, h0.shape[1]
        scale = hd ** -0.5
        o, K, V, h = o.float(), K.float(), V.float(), h0.float()
        any_ = valid.any(-1, keepdim=True).float()                                        # [T,B,1]
        w_o, w_c = w_ih[:, :O], w_ih[:, O:]
        M, m_b = w_c @ wo_w, w_c @ wo_b                                                   # attention result -> GRU gates
        qo = o @ wq_w[:, :O].t() + wq_b                                                   # [T,B,d]
        xo = o @ w_o.t() + b_ih                                                           # [T,B,3H]
        W_h = torch.cat([wq_w[:, O:], w_hh], dim=0)                                       # [d + 3H, H]
        W_ht, Mt = W_h.t(), M.t()
        bias_h = torch.cat([torch.zeros_like(wq_b), b_hh])
        keep = (1.0 - done_prev.float()).unsqueeze(-1)                                    # [T,B,1]
        bad = ~valid[:, :, None, None, :]                                                 # [T,B,1,1,S]
        Kt = K.transpose(-1, -2)                                                          # [T,B,nh,hd,S]
        steps = [[] for _ in range(8)]
        out = []
        for t, (kp, qo_t, Kt_t, bad_t, V_t, any_t, xo_t) in enumerate(zip(keep.unbind(0), qo.unbind(0), Kt.unbind(0), bad.unbind(0),
                                                                          V.unbind(0), any_.unbind(0), xo.unbind(0))):
            h = h * kp
            gh = torch.addmm(bias_h, h, W_ht)                                             # [B, d + 3H]
            q = (qo_t + gh[:, :d]).view(B, nh, 1, hd)
            w = torch.softmax((torch.matmul(q, Kt_t) * scale).masked_fill(bad_t, NEG), dim=-1)      # [B,nh,1,S]
            c = torch.matmul(w, V_t.view(B, nh, S, hd)).view(B, d)
            gx = xo_t + torch.addmm(m_b, c, Mt) * any_t
            hr, hz, hn = gh[:, d:].chunk(3, dim=1)
            xr, xz, xn = gx.chunk(3, dim=1)
            r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
            n = torch.tanh(torch.addcmul(xn, r, hn))
            for lst, v in zip(steps, (h, q, w, c, r, z, n, hn)):
                lst.append(v)
            h = torch.lerp(n, h, z)
            out.append(h)
        H_all = torch.stack(out)
        ctx.save_for_backward(o, K, V, valid, any_, keep, wq_w, wo_w, wo_b, w_o, w_c, M, W_h, *[torch.stack(s) for s in steps])
        ctx.dims = (T, B, O, nh, S, hd, d, H)
        return H_all

    @staticmethod
    def _backward(ctx, dH):
        (o, K, V, valid, any_, keep, wq_w, wo_w, wo_b, w_o, w_c, M, W_h, h_in, q, w, c, r, z, n, hn) = ctx.saved_tensors
        T, B, O, nh, S, hd, d, H = ctx.dims
        scale = hd ** -0.5
        dH = dH.float()
        q = q.view(T, B, nh, 1, hd)
        dsig_r, dsig_z, dtanh, dz_k, dn_k = r * (1 - r), z * (1 - z), 1 - n * n, h_in - n, 1 - z
        Vt = V.transpose(-1, -2)                                                          # [T,B,nh,hd,S]
        good = valid[:, :, None, None, :].float()
        per = [dH.unbind(0), h_in.unbind(0), w.unbind(0), K.unbind(0), Vt.unbind(0), good.unbind(0), any_.unbind(0), keep.unbind(0),
               r.unbind(0), z.unbind(0), hn.unbind(0), dsig_r.unbind(0), dsig_z.unbind(0), dtanh.unbind(0), dz_k.unbind(0), dn_k.unbind(0)]
        d_gx, d_gate_h, d_q, d_s, d_c = [None] * T, [None] * T, [None] * T, [None] * T, [None] * T
        carry = torch.zeros(B, H, device=dH.device)
        for t in range(T - 1, -1, -1):
            dh_out, _, w_t, K_t, Vt_t, good_t, any_t, keep_t, r_t, z_t, hn_t, sr, sz, tn, kz, kn = (p[t] for p in per)
            g = dh_out + carry
            dn = g * kn * tn                                                              # wrt xn + r * hn
            dr = dn * hn_t * sr
            dz = g * kz * sz
            dgx = torch.cat([dr, dz, dn], dim=1)
            dghh = torch.cat([dr, dz, dn * r_t], dim=1)
            dc = (dgx * any_t) @ M                                                        # [B,d]
            dw = torch.matmul(dc.view(B, nh, 1, hd), Vt_t.view(B, nh, hd, S))             # [B,nh,1,S]
            ds = w_t * (dw - (w_t * dw).sum(-1, keepdim=True)) * good_t
            dq = (torch.matmul(ds, K_t.view(B, nh, S, hd)) * scale).view(B, d)
            carry = torch.addmm(g * z_t, torch.cat([dq, dghh], dim=1), W_h) * keep_t
            d_gx[t], d_gate_h[t], d_q[t], d_s[t], d_c[t] = dgx, dghh, dq, ds, dc
        d_gx, d_gate_h, d_q = torch.stack(d_gx), torch.stack(d_gate_h), torch.stack(d_q)
        d_s, d_c = torch.stack(d_s), torch.stack(d_c).view(T, B, nh, 1, hd)
        F = lambda x: x.reshape(T * B, -1)
        c2 = (F(c) @ wo_w.t() + wo_b) * F(any_)                                           # the attention features the GRU saw
        d_c2 = (F(d_gx) @ w_c) * F(any_)
        g_wq = torch.cat([F(d_q).t() @ F(o), F(d_q).t() @ F(h_in)], dim=1)
        g_wq_b = F(d_q).sum(0)
        g_wo, g_wo_b = d_c2.t() @ F(c), d_c2.sum(0)
        g_wih = torch.cat([F(d_gx).t() @ F(o), F(d_gx).t() @ c2], dim=1)
        g_whh = F(d_gate_h).t() @ F(h_in)
        g_bih, g_bhh = F(d_gx).sum(0), F(d_gate_h).sum(0)
        d_o = (F(d_q) @ wq_w[:, :O] + F(d_gx) @ w_o).view(T, B, O)
        d_K = d_s.permute(0, 1, 2, 4, 3) * q * scale                                      # [T,B,nh,S,hd]
        d_V = w.permute(0, 1, 2, 4, 3) * d_c
        return (d_o, d_K, d_V, None, carry, None, g_wq, g_wq_b, g_wo, g_wo_b, g_wih, g_whh, g_bih, g_bhh)

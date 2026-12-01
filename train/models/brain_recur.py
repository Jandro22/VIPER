"""brain_recur.py - the typed-entity brain's recurrent core over a whole training sequence, with a hand-written backward pass.

Per step it is exactly ViperPolicy.recur():  q = wq([o, h]);  c = attention(q, K, V, valid);  h = GRUCell([o, wo(c) * any], h).
Left to autograd, the 64-step loop spends almost all its time on bookkeeping for hundreds of small operations.  Here every
product that does not need h is computed once for all steps, the loop does the dozen that do, and every weight gradient is one
large matrix product after the loop.  Full float32 precision.  Checked against the autograd loop by tests/test_policy_fast.py.
With ln_gain / ln_bias (the layer-normalised GRU) each of the six H-wide gate pre-activations is normalised first."""
import torch

NEG = -1.0e4
LN_EPS = 1.0e-5


def layer_norm_parts(x, gain, bias):
    """x [B, 3H]: each of its three H-wide parts normalised, then scaled and shifted by its own gain and bias [3H] ->
    (result [B, 3H], the normalised values [B,3,H] and inverse deviations [B,3,1] that the backward pass needs)."""
    B, n = x.shape
    p = x.reshape(B, 3, n // 3)
    d = p - p.mean(-1, keepdim=True)
    inv = torch.rsqrt(d.square().mean(-1, keepdim=True) + LN_EPS)
    unit = d * inv
    return (unit * gain.view(3, -1) + bias.view(3, -1)).reshape(B, n), unit, inv


def layer_norm_back(dy, unit, inv, gain):
    """the gradient wrt layer_norm_parts' input, given dy [B,3H] wrt its result."""
    B = dy.shape[0]
    g = dy.reshape(B, 3, -1) * gain.view(3, -1)
    return (inv * (g - g.mean(-1, keepdim=True) - unit * (g * unit).mean(-1, keepdim=True))).reshape(B, -1)


class BrainUnroll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, K, V, valid, h0, done_prev, wq_w, wq_b, wo_w, wo_b, w_ih, w_hh, b_ih, b_hh, ln_gain=None, ln_bias=None):
        """o [T,B,O]; K, V [T,B,heads,slots,hd]; valid [T,B,slots] bool; h0 [B,H]; done_prev [T,B] -> H [T,B,H].
        ln_gain, ln_bias [6H]: the normalised GRU's gains and shifts (both or neither)."""
        with torch.autocast("cuda", enabled=False):                      # callers train under bf16 autocast; this runs in float32
            return BrainUnroll._forward(ctx, o, K, V, valid, h0, done_prev, wq_w, wq_b, wo_w, wo_b, w_ih, w_hh, b_ih, b_hh,
                                        ln_gain, ln_bias)

    @staticmethod
    def backward(ctx, dH):
        with torch.autocast("cuda", enabled=False):
            return BrainUnroll._backward(ctx, dH)

    @staticmethod
    def _forward(ctx, o, K, V, valid, h0, done_prev, wq_w, wq_b, wo_w, wo_b, w_ih, w_hh, b_ih, b_hh, ln_gain, ln_bias):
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
        norm = ln_gain is not None
        if norm:
            ln_gain, ln_bias = ln_gain.float(), ln_bias.float()
        steps = [[] for _ in range(8)]
        ln_steps = [[] for _ in range(4)]
        out = []
        for t, (kp, qo_t, Kt_t, bad_t, V_t, any_t, xo_t) in enumerate(zip(keep.unbind(0), qo.unbind(0), Kt.unbind(0), bad.unbind(0),
                                                                          V.unbind(0), any_.unbind(0), xo.unbind(0))):
            h = h * kp
            gh = torch.addmm(bias_h, h, W_ht)                                             # [B, d + 3H]
            q = (qo_t + gh[:, :d]).view(B, nh, 1, hd)
            w = torch.softmax((torch.matmul(q, Kt_t) * scale).masked_fill(bad_t, NEG), dim=-1)      # [B,nh,1,S]
            c = torch.matmul(w, V_t.view(B, nh, S, hd)).view(B, d)
            gx = xo_t + torch.addmm(m_b, c, Mt) * any_t
            gm = gh[:, d:]
            if norm:
                gm, uh, ih = layer_norm_parts(gm, ln_gain[3 * H:], ln_bias[3 * H:])
                gx, ux, ix = layer_norm_parts(gx, ln_gain[:3 * H], ln_bias[:3 * H])
                for lst, v in zip(ln_steps, (ux, ix, uh, ih)):
                    lst.append(v)
            hr, hz, hn = gm.chunk(3, dim=1)
            xr, xz, xn = gx.chunk(3, dim=1)
            r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
            n = torch.tanh(torch.addcmul(xn, r, hn))
            for lst, v in zip(steps, (h, q, w, c, r, z, n, hn)):
                lst.append(v)
            h = torch.lerp(n, h, z)
            out.append(h)
        H_all = torch.stack(out)
        saved = [o, K, V, valid, any_, keep, wq_w, wo_w, wo_b, w_o, w_c, M, W_h, *[torch.stack(s) for s in steps]]
        if norm:
            saved += [ln_gain, *[torch.stack(s) for s in ln_steps]]
        ctx.save_for_backward(*saved)
        ctx.dims = (T, B, O, nh, S, hd, d, H, norm)
        return H_all

    @staticmethod
    def _backward(ctx, dH):
        T, B, O, nh, S, hd, d, H, norm = ctx.dims
        saved = ctx.saved_tensors
        (o, K, V, valid, any_, keep, wq_w, wo_w, wo_b, w_o, w_c, M, W_h, h_in, q, w, c, r, z, n, hn) = saved[:21]
        if norm:
            ln_gain, ux, ix, uh, ih = saved[21:]
            g_gain, g_bias = torch.zeros(6 * H, device=dH.device), torch.zeros(6 * H, device=dH.device)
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
            if norm:                                                                      # back through the six normalisations
                g_gain[:3 * H] += (dgx.view(B, 3, H) * ux[t]).sum(0).reshape(-1); g_bias[:3 * H] += dgx.sum(0)
                g_gain[3 * H:] += (dghh.view(B, 3, H) * uh[t]).sum(0).reshape(-1); g_bias[3 * H:] += dghh.sum(0)
                dgx = layer_norm_back(dgx, ux[t], ix[t], ln_gain[:3 * H])
                dghh = layer_norm_back(dghh, uh[t], ih[t], ln_gain[3 * H:])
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
        grads = (d_o, d_K, d_V, None, carry, None, g_wq, g_wq_b, g_wo, g_wo_b, g_wih, g_whh, g_bih, g_bhh)
        return grads + (g_gain, g_bias) if norm else grads

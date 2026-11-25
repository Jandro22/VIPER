"""entity_attention.py - Gated-DeepSets entity encoder + GRU actor with an asymmetric (CTDE) critic.

obs layout (289) = ownship/airspace 49 | commander intent 16 | 16 entity slots x 14 (slot[0] = valid mask)
Actor : entity encoder -> fusion MLP -> GRUCell(128) -> 7 factorised categorical heads (11,11,7,5,2,5,4)
Critic: GRU output + privileged encoder (16 critic-only floats) -> scalar value (training only)
Export path (`ActorOnly`) contains no critic / privileged inputs and is ONNX friendly (GRUCell, no loops).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.rnn import pack_sequence, pad_packed_sequence

OBS_DIM = 289
UNROLL_LOOP = True          # short horizons: plain GRUCell loop instead of the segment/cuDNN path (exact, no host sync)
UNROLL_LOOP_MAX_T = 8       # at T=16 x 4096-env minibatches the fused cuDNN segment path is ~3% faster; the loop wins for T <= 8
OWN_DIM = 49
INTENT_DIM = 16
HEAD_DIM = OWN_DIM + INTENT_DIM          # 65
SLOTS = 16
SLOT_DIM = 14
PRIV_DIM = 16
ACT_BINS = (11, 11, 7, 5, 2, 5, 4)
N_LOGITS = sum(ACT_BINS)                 # 45


class EntityEncoder(nn.Module):
    """Gated DeepSets pooling: shared per-entity MLP (14->64->64), then masked mean and masked max pooling over the
    16 slots -> 128-d context. Permutation invariant, handles any number of valid entities (including zero, which
    yields an all-zero context), and costs a handful of kernels instead of two attention blocks."""

    def __init__(self, d=64, ctx=128):
        super().__init__()
        self.d, self.ctx = d, ctx
        self.compact = False      # exact compact path for training updates: only the valid slots are pushed through the entity MLP (dynamic shapes, 1 host sync)
        self.kcap = None          # slots are priority-sorted with the valid ones first: processing only slots[:kcap] is exact when kcap >= max valid
        self.mlp = nn.Sequential(nn.Linear(SLOT_DIM, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.gate = nn.Linear(HEAD_DIM, d)               # ownship-conditioned gate on entity features
        self.out = nn.Sequential(nn.Linear(2 * d, ctx), nn.SiLU())

    def _forward_compact(self, head, slots):
        valid = slots[..., 0] > 0.5                                    # [B,16]
        b_idx, s_idx = valid.nonzero(as_tuple=True)                    # [M]  (host sync)
        B = head.shape[0]
        g = torch.sigmoid(self.gate(head))                             # [B,d] ownship-conditioned gate, once per sample
        e = self.mlp(slots[b_idx, s_idx]) * g[b_idx]                   # [M,d]
        cnt = valid.sum(1).clamp(min=1).unsqueeze(-1).to(e.dtype)
        mean = torch.zeros(B, e.shape[-1], dtype=e.dtype, device=e.device).index_add_(0, b_idx, e) / cnt
        mx = torch.zeros(B, e.shape[-1], dtype=e.dtype, device=e.device).scatter_reduce(0, b_idx.unsqueeze(-1).expand(-1, e.shape[-1]), e, reduce="amax", include_self=False)
        return self.out(torch.cat([mean, mx], dim=-1))

    def forward(self, head, slots):
        if self.compact: return self._forward_compact(head, slots)
        if self.kcap is not None: slots = slots[:, :self.kcap]
        valid = (slots[..., 0] > 0.5).unsqueeze(-1)                    # [B,16,1]
        e = self.mlp(slots) * torch.sigmoid(self.gate(head)).unsqueeze(1)
        vf = valid.to(e.dtype)
        n = vf.sum(1).clamp(min=1.0)
        mean = (e * vf).sum(1) / n
        mx = e.masked_fill(~valid, -1e4).max(1).values
        mx = mx * (valid.any(1)).to(e.dtype)                           # no valid entity -> 0
        return self.out(torch.cat([mean, mx], dim=-1))


class TokenMoEEntityEncoder(nn.Module):
    """Entity-token encoder with masked self-attention and ownship cross-attention.

    A soft token router blends small maneuver/semantic experts per entity.  The
    output stays permutation-invariant while retaining threat-to-threat
    relationships until the ownship query pools the tokens.
    """
    def __init__(self, d=64, ctx=128, experts=4):
        super().__init__()
        self.d, self.ctx, self.n_experts = d, ctx, experts
        self.kcap = None       # optional exact prefix cap; observation slots are sorted valid-first
        self.compact = False   # training updates: exact count-bucketed path (see forward)
        self.track_stats = False   # telemetry: keep detached routing stats in `last_route_stats` (off = zero overhead)
        self.last_route_stats = None
        self.token_embed = nn.Linear(SLOT_DIM, d)
        self.token_router = nn.Linear(d, experts)
        self.token_experts = nn.ModuleList(nn.Linear(d, d) for _ in range(experts))
        self.gate = nn.Linear(HEAD_DIM, d)
        self.self_q = nn.Linear(d, d, bias=False)
        self.self_k = nn.Linear(d, d, bias=False)
        self.self_v = nn.Linear(d, d, bias=False)
        self.self_out = nn.Linear(d, d)
        self.query = nn.Linear(HEAD_DIM, d)
        self.cross_key = nn.Linear(d, d, bias=False)
        self.cross_value = nn.Linear(d, d, bias=False)
        self.out = nn.Sequential(nn.Linear(d, ctx), nn.SiLU())

    def _core(self, head, slots):
        valid = slots[..., 0] > 0.5
        mask = valid.unsqueeze(-1)
        K = slots.shape[1]
        tokens = F.silu(self.token_embed(slots))
        tw = torch.softmax(self.token_router(tokens).float(), dim=-1).to(tokens.dtype)
        if self.track_stats:
            with torch.no_grad():
                twf = tw.float(); self._ent_acc = self._ent_acc + (-(twf * torch.log(twf.clamp_min(1e-9))).sum(-1) * valid.float()).sum()
        # all token experts in ONE batched matmul (no Python loop over experts): [B,K,d] x [E,d,d] -> [B,K,E,d]
        E = self.n_experts
        Wx = torch.cat([ex.weight for ex in self.token_experts]).to(tokens.dtype)            # [E*d, d]
        Bx = torch.cat([ex.bias for ex in self.token_experts]).to(tokens.dtype)              # [E*d]
        te = F.silu(F.linear(tokens, Wx, Bx)).unflatten(-1, (E, self.d))                      # one GEMM -> [B,K,E,d]
        tokens = (te * tw.unsqueeze(-1)).sum(-2)
        tokens = tokens * torch.sigmoid(self.gate(head)).unsqueeze(1)

        # q, k, v from ONE matmul (concatenated weights; parameter names/shapes are unchanged)
        qkv = F.linear(tokens, torch.cat([self.self_q.weight, self.self_k.weight, self.self_v.weight]).to(tokens.dtype))
        q, k, v = qkv.chunk(3, dim=-1)
        scale = self.d ** -0.5
        if K <= 4:   # tiny token counts: broadcast-multiply-reduce beats a batched matmul over tens of thousands of 3x3 problems
            score = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
        else:
            score = torch.matmul(q, k.transpose(-1, -2)) * scale
        score = score.masked_fill(~valid.unsqueeze(1), -1e4)
        attn = torch.softmax(score.float(), dim=-1).to(tokens.dtype)
        ctx_tok = (attn.unsqueeze(-1) * v.unsqueeze(1)).sum(2) if K <= 4 else torch.matmul(attn, v)
        tokens = (tokens + self.self_out(ctx_tok)) * mask.to(tokens.dtype)

        cq = self.query(head)                                                   # [B,d]
        ck = F.linear(tokens, self.cross_key.weight.to(tokens.dtype)); cv = F.linear(tokens, self.cross_value.weight.to(tokens.dtype))
        cs = (cq.unsqueeze(1) * ck).sum(-1) * scale                             # [B,K]
        cs = cs.masked_fill(~valid, -1e4)
        cw = torch.softmax(cs.float(), dim=-1).to(tokens.dtype)
        pooled = (cw.unsqueeze(-1) * cv).sum(1)
        pooled = pooled * valid.any(-1, keepdim=True).to(pooled.dtype)
        return self.out(pooled), (tw * mask.to(tw.dtype)).sum((0, 1)), valid.sum()

    def forward(self, head, slots):
        if self.kcap is not None: slots = slots[:, :self.kcap]
        if self.track_stats: self._ent_acc = head.new_zeros((), dtype=torch.float32)
        if self.compact and head.shape[0] >= 2048:
            # exact count-bucketed path for training updates: slots are sorted valid-first, so a sample with n valid entities only needs its
            # first n slots. Most samples hold <= 3 entities; the few crowded ones get their own (wider) pass. One host sync per call.
            cnt = (slots[..., 0] > 0.5).sum(-1)
            small = cnt <= 3
            idx_s = small.nonzero().squeeze(-1); idx_b = (~small).nonzero().squeeze(-1)
            parts = []
            if idx_s.numel(): parts.append((idx_s, self._core(head[idx_s], slots[:, :3][idx_s])))
            if idx_b.numel(): parts.append((idx_b, self._core(head[idx_b], slots[:, :int(cnt[idx_b].max())][idx_b])))
            ctx = head.new_zeros(head.shape[0], parts[0][1][0].shape[-1], dtype=parts[0][1][0].dtype)
            rs, nv = 0.0, 0
            for idx, (c_, r_, n_) in parts:
                ctx = ctx.index_copy(0, idx, c_); rs = rs + r_; nv = nv + n_
        else:
            ctx, rs, nv = self._core(head, slots)
        denom = nv.clamp_min(1).to(rs.dtype) if torch.is_tensor(nv) else rs.new_tensor(max(nv, 1))
        mean_route = rs / denom
        balance = self.n_experts * mean_route.square().sum() - 1.0
        if self.track_stats:
            self.last_route_stats = {"mean": mean_route.detach().float(), "sample_entropy": (self._ent_acc / denom.float()).detach()}
        return ctx, balance.clamp_min(0.0)


class SoftMoE(nn.Module):
    """Dense soft task router; all experts remain differentiable under PPO."""
    def __init__(self, dim, experts=4):
        super().__init__()
        self.dim, self.n_experts = dim, experts
        self.track_stats = False
        self.last_route_stats = None
        self.router = nn.Linear(dim, experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(),
                                                   nn.Linear(dim, dim)) for _ in range(experts))

    def forward(self, x):
        w = torch.softmax(self.router(x).float(), dim=-1).to(x.dtype)
        # every expert in two batched contractions (stacked weights, per-expert LayerNorm done by hand): no Python loop, no [..,E,d] stack
        E, D = self.n_experts, self.dim
        W1 = torch.cat([ex[0].weight for ex in self.experts]).to(x.dtype)                     # [E*D, D]
        b1 = torch.cat([ex[0].bias for ex in self.experts]).to(x.dtype)
        g = torch.stack([ex[1].weight for ex in self.experts]); be = torch.stack([ex[1].bias for ex in self.experts])        # [E,D]
        W2 = torch.cat([ex[3].weight for ex in self.experts], dim=1).to(x.dtype)               # [D, E*D]  (experts concatenated along the input dim)
        b2 = torch.stack([ex[3].bias for ex in self.experts]).to(x.dtype)                      # [E,D]
        h = F.linear(x, W1, b1).unflatten(-1, (E, D))                                          # GEMM 1 -> [...,E,D]
        with torch.autocast("cuda", enabled=False):                                             # fused LayerNorm kernel in the activation dtype (fp32 statistics inside)
            h = F.silu(torch.addcmul(be.to(h.dtype), F.layer_norm(h, (D,)), g.to(h.dtype)))     # per-expert affine in one pass
        mixed = F.linear((h * w.unsqueeze(-1)).flatten(-2), W2) + torch.matmul(w, b2)           # GEMM 2 contracts experts and features together
        mean_w = w.float().mean(tuple(range(w.ndim - 1)))
        balance = self.n_experts * mean_w.square().sum() - 1.0
        if self.track_stats:
            with torch.no_grad():
                wf = w.float(); self.last_route_stats = {"mean": mean_w.detach(), "sample_entropy": (-(wf * torch.log(wf.clamp_min(1e-9))).sum(-1)).mean()}
        return x + mixed, balance.clamp_min(0.0)


class ViperNet(nn.Module):
    def __init__(self, hidden=128, d=64, ctx=128, trunk=256, priv=128, use_gru=True,
                 architecture="token_moe", token_experts=4, task_experts=4):
        super().__init__()
        self.hidden = hidden
        self.use_gru = use_gru
        self.architecture = architecture
        self.enc = (TokenMoEEntityEncoder(d=d, ctx=ctx, experts=token_experts)
                    if architecture == "token_moe" else EntityEncoder(d=d, ctx=ctx))
        self.fuse = nn.Sequential(nn.Linear(HEAD_DIM + ctx, trunk), nn.LayerNorm(trunk), nn.SiLU(),
                                  nn.Linear(trunk, trunk), nn.LayerNorm(trunk), nn.SiLU())
        self.task_moe = SoftMoE(trunk, task_experts) if architecture == "token_moe" else None
        if use_gru:
            self.gru = nn.GRUCell(trunk, hidden)
            # PPO/BC updates use cuDNN's fused sequence kernel. Share the exact
            # GRUCell parameters so one-step inference/export remains unchanged.
            self.gru_seq = nn.GRU(trunk, hidden)
            self.gru_seq.weight_ih_l0 = self.gru.weight_ih
            self.gru_seq.weight_hh_l0 = self.gru.weight_hh
            self.gru_seq.bias_ih_l0 = self.gru.bias_ih
            self.gru_seq.bias_hh_l0 = self.gru.bias_hh
            self.gru_seq._init_flat_weights()
        else:
            # reactive (Markovian) variant: no recurrence, so a whole [T,B] rollout is one flat matmul (no segment/unroll machinery)
            self.head_proj = nn.Sequential(nn.Linear(trunk, hidden), nn.SiLU())
        self.actor = nn.Linear(hidden, N_LOGITS)
        self.priv = nn.Sequential(nn.Linear(PRIV_DIM, priv), nn.SiLU())
        self.critic = nn.Sequential(nn.Linear(hidden + priv, priv), nn.SiLU(), nn.Linear(priv, 1))
        self.aux_head = nn.Linear(hidden, 6) if architecture == "token_moe" else None
        self.last_aux_prediction = None
        self.last_balance_loss = None
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def load_state_dict(self, state_dict, strict=True):
        """Load older GRUCell checkpoints that predate the shared sequence-GRU alias."""
        if self.use_gru and "gru.weight_ih" in state_dict and "gru_seq.weight_ih_l0" not in state_dict:
            metadata = getattr(state_dict, "_metadata", None)
            state_dict = state_dict.copy()
            if metadata is not None: state_dict._metadata = metadata
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                state_dict[f"gru_seq.{name}_l0"] = state_dict[f"gru.{name}"]
        return super().load_state_dict(state_dict, strict=strict)

    @classmethod
    def fast(cls):
        """--fast-net preset: ~100k parameters (entity 32, trunk 128, GRU 64)."""
        return cls(hidden=64, d=32, ctx=64, trunk=128, priv=64)

    @classmethod
    def mlp(cls):
        """Reactive 91k-class preset without the GRU (Traffic / WVR / CAS are Markovian once rates are observed)."""
        return cls(hidden=64, d=32, ctx=64, trunk=128, priv=64, use_gru=False)

    @classmethod
    def from_state_dict(cls, sd):
        """Rebuild legacy DeepSets checkpoints and current token/soft-MoE checkpoints."""
        use_gru = "gru.weight_hh" in sd
        hidden = sd["gru.weight_hh"].shape[1] if use_gru else sd["head_proj.0.weight"].shape[0]
        if "enc.token_embed.weight" not in sd:
            d = sd["enc.mlp.0.weight"].shape[0]
            return cls(hidden=hidden, d=d, ctx=sd["enc.out.0.weight"].shape[0],
                       trunk=sd["fuse.0.weight"].shape[0], priv=sd["priv.0.weight"].shape[0],
                       use_gru=use_gru, architecture="legacy")
        d = sd["enc.token_embed.weight"].shape[0]
        token_experts = max(int(k.split(".")[2]) for k in sd if k.startswith("enc.token_experts.")) + 1
        task_experts = max(int(k.split(".")[2]) for k in sd if k.startswith("task_moe.experts.")) + 1
        return cls(hidden=hidden, d=d, ctx=sd["enc.out.0.weight"].shape[0],
                   trunk=sd["fuse.0.weight"].shape[0], priv=sd["priv.0.weight"].shape[0],
                   use_gru=use_gru, architecture="token_moe", token_experts=token_experts, task_experts=task_experts)

    @classmethod
    def upgrade_from_state_dict(cls, sd, router_std=0.02, expert_noise=0.03):
        """Initialize the token-MoE architecture from matching legacy actor/critic weights."""
        old = cls.from_state_dict(sd)
        if old.architecture == "token_moe":
            old.load_state_dict(sd)
            return old
        net = cls(hidden=old.hidden, d=old.enc.d, ctx=old.enc.ctx, trunk=old.fuse[0].out_features,
                  priv=old.priv[0].out_features, use_gru=old.use_gru, architecture="token_moe")
        dst = {k: v.clone() for k, v in net.state_dict().items()}
        for k, v in sd.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
        dst["enc.token_embed.weight"] = sd["enc.mlp.0.weight"]
        dst["enc.token_embed.bias"] = sd["enc.mlp.0.bias"]
        dst["enc.gate.weight"] = sd["enc.gate.weight"]
        dst["enc.gate.bias"] = sd["enc.gate.bias"]
        for i in range(4):
            w = sd["enc.mlp.2.weight"]
            dst[f"enc.token_experts.{i}.weight"] = w + torch.randn_like(w) * (expert_noise * w.std())
            dst[f"enc.token_experts.{i}.bias"] = sd["enc.mlp.2.bias"].clone()
        dst["enc.token_router.weight"].normal_(0.0, router_std); dst["enc.token_router.bias"].zero_()
        for name in ("self_q", "self_k", "self_v", "self_out"):
            dst[f"enc.{name}.weight"].zero_()
            if f"enc.{name}.bias" in dst: dst[f"enc.{name}.bias"].zero_()
        dst["enc.query.weight"] = sd["enc.gate.weight"]
        dst["enc.query.bias"] = sd["enc.gate.bias"]
        dst["enc.cross_key.weight"].zero_()
        dst["enc.cross_value.weight"].copy_(torch.eye(old.enc.d))
        dst["enc.out.0.weight"].copy_(sd["enc.out.0.weight"][:, :old.enc.d])
        dst["enc.out.0.bias"].copy_(sd["enc.out.0.bias"])
        if old.use_gru:
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                dst[f"gru_seq.{name}_l0"] = sd[f"gru.{name}"].clone()
        dst["task_moe.router.weight"].normal_(0.0, router_std); dst["task_moe.router.bias"].zero_()
        for i in range(4):
            dst[f"task_moe.experts.{i}.3.weight"].normal_(0.0, 0.0005)
            dst[f"task_moe.experts.{i}.3.bias"].zero_()
        net.load_state_dict(dst)
        return net

    # ---- pieces ----
    def features(self, obs):
        head = obs[..., :HEAD_DIM]
        slots = obs[..., HEAD_DIM:].reshape(*obs.shape[:-1], SLOTS, SLOT_DIM)
        lead = obs.shape[:-1]
        flat_h = head.reshape(-1, HEAD_DIM)
        flat_s = slots.reshape(-1, SLOTS, SLOT_DIM)
        if self.architecture == "token_moe":
            ctx, token_balance = self.enc(flat_h, flat_s)
        else:
            ctx = self.enc(flat_h, flat_s)
            token_balance = None
        z = self.fuse(torch.cat([flat_h, ctx], dim=-1))
        if self.task_moe is not None:
            z, task_balance = self.task_moe(z)
            self.last_balance_loss = task_balance + token_balance
        else:
            self.last_balance_loss = z.new_zeros(())
        return z.reshape(*lead, -1)

    def step(self, obs, h):
        """One decision step. obs [B,289], h [B,128] -> logits [B,45], h'."""
        z = self.features(obs)
        h2 = self.gru(z, h) if self.use_gru else self.head_proj(z)
        self.last_aux_prediction = self.aux_head(h2) if self.aux_head is not None else None
        return self.actor(h2), h2

    def value(self, h, priv=None):
        if priv is None:
            priv = h.new_zeros(h.shape[0], PRIV_DIM)
        return self.critic(torch.cat([h, self.priv(priv)], dim=-1)).squeeze(-1)

    def unroll(self, obs, h0, done_prev, priv=None, detach_value=False):
        """obs [T,B,289]; h0 [B,128]; done_prev [T,B] = 1 if the episode ended at t-1 (hidden reset before step t).
        Exact reset semantics with ONE fused cuDNN GRU call: each env's time axis is cut at its resets into
        segments, segments are padded into [Lmax,S,*], run in parallel, and scattered back (all index math is
        vectorised numpy - no per-segment Python loop)."""
        T, B = obs.shape[:2]
        z = self.features(obs)                                       # [T,B,256]
        if not self.use_gru:
            H = self.head_proj(z)
            logits = self.actor(H)
            self.last_aux_prediction = self.aux_head(H) if self.aux_head is not None else None
            Hc = H.detach() if detach_value else H
            pv = self.priv(priv if priv is not None else H.new_zeros(*H.shape[:2], PRIV_DIM))
            return logits, self.critic(torch.cat([Hc, pv], dim=-1)).squeeze(-1), H[-1]
        if T <= UNROLL_LOOP_MAX_T and UNROLL_LOOP:                                  # re-merged from b0df5b5: no host sync, no segment indexing
            h = h0; outs = []
            for t in range(T):
                h = self.gru(z[t], h * (1.0 - done_prev[t]).unsqueeze(-1).to(z.dtype))
                outs.append(h)
            H = torch.stack(outs)
            logits = self.actor(H)
            self.last_aux_prediction = self.aux_head(H) if self.aux_head is not None else None
            Hc = H.detach() if detach_value else H
            pv = self.priv(priv if priv is not None else H.new_zeros(T, B, PRIV_DIM))
            return logits, self.critic(torch.cat([Hc, pv], dim=-1)).squeeze(-1), H[-1]
        reset = done_prev.detach().bool().cpu().numpy()              # [T,B]
        starts = reset.copy(); starts[0, :] = True
        cnt = np.cumsum(starts, axis=0) - 1
        n_seg = cnt[-1] + 1
        offs = np.concatenate([[0], np.cumsum(n_seg)[:-1]]).astype(np.int64)
        sid = cnt + offs[None, :]
        S = int(n_seg.sum())
        t_idx = np.broadcast_to(np.arange(T)[:, None], (T, B))
        start_t = np.zeros(S, dtype=np.int64)
        start_t[sid[starts]] = t_idx[starts]
        pos = t_idx - start_t[sid]
        Lmax = int(pos.max()) + 1
        keep = np.zeros(S, dtype=np.float32)
        keep[offs] = (~reset[0]).astype(np.float32)                  # only the first segment of an env continues from h0
        env_of_seg = np.repeat(np.arange(B), n_seg)
        dev = z.device
        sid_t = torch.from_numpy(sid).to(dev, non_blocking=True)
        pos_t = torch.from_numpy(np.ascontiguousarray(pos)).to(dev, non_blocking=True)
        P = z.new_zeros(Lmax, S, z.shape[-1])
        P[pos_t, sid_t] = z
        h_init = (h0[torch.from_numpy(env_of_seg).to(dev)] * torch.from_numpy(keep).to(dev).unsqueeze(-1)).to(z.dtype)
        out, _ = self.gru_seq(P, h_init.unsqueeze(0).contiguous())
        H = out[pos_t, sid_t]                                        # [T,B,128]
        h_T = H[-1]
        logits = self.actor(H)
        self.last_aux_prediction = self.aux_head(H) if self.aux_head is not None else None
        Hc = H.detach() if detach_value else H
        pv = self.priv(priv if priv is not None else H.new_zeros(T, B, PRIV_DIM))
        v = self.critic(torch.cat([Hc, pv], dim=-1)).squeeze(-1)
        return logits, v, h_T

    def initial_state(self, batch, device):
        return torch.zeros(batch, self.hidden, device=device)


class ActorOnly(nn.Module):
    """Deployment graph: (obs, h_in) -> (action_logits, h_out). No critic, no privileged state."""

    def __init__(self, net: ViperNet):
        super().__init__()
        self.net = net

    def forward(self, obs, h_in):
        return self.net.step(obs, h_in)


# ---- action distribution helpers (factorised MultiDiscrete) ----
def split_logits(logits):
    return torch.split(logits, ACT_BINS, dim=-1)


_PAD_IDX = {}


def _pad_index(device):
    """[7,11] gather index + validity mask turning 7 ragged branches into one padded [B,7,11] tensor."""
    if device not in _PAD_IDX:
        idx = torch.zeros(len(ACT_BINS), max(ACT_BINS), dtype=torch.long)
        ok = torch.zeros(len(ACT_BINS), max(ACT_BINS), dtype=torch.bool)
        o = 0
        for i, n in enumerate(ACT_BINS):
            idx[i, :n] = torch.arange(o, o + n); ok[i, :n] = True; o += n
        _PAD_IDX[device] = (idx.to(device), ok.to(device))
    return _PAD_IDX[device]


for _d in ([torch.device('cpu')] + ([torch.device('cuda', torch.cuda.current_device())] if torch.cuda.is_available() else [])):
    _pad_index(_d)      # build outside inference_mode so training can reuse the cached tensors


def padded_logp(logits):
    idx, ok = _pad_index(logits.device)
    pad = logits[..., idx].float().masked_fill(~ok, -1e4)         # [...,7,11]
    return torch.log_softmax(pad, dim=-1)


def sample_actions(logits, deterministic=False):
    """All 7 branches in a handful of kernels: padded log-softmax + Gumbel-max."""
    lp = padded_logp(logits)
    if deterministic:
        a = lp.argmax(-1)
    else:
        u = torch.rand_like(lp).clamp_(1e-9, 1.0)
        a = (lp - torch.log(-torch.log(u))).argmax(-1)
    logp = lp.gather(-1, a.unsqueeze(-1)).squeeze(-1).sum(-1)
    ent = -(lp.exp() * lp).sum(-1).sum(-1)
    return a, logp, ent


# entropy weight per branch: the near-deterministic discrete triggers (brake/rudder, gear, weapon, CM) must not be
# paid to randomise; stick/throttle keep full weight
_ENTW = {}
ENT_W = (1.0, 1.0, 1.0, 0.1, 0.1, 0.25, 0.25)


def evaluate_actions(logits, actions):
    lp = padded_logp(logits)
    logp = lp.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1).sum(-1)
    key = (lp.device, lp.dtype)
    if key not in _ENTW:
        _ENTW[key] = torch.tensor(ENT_W, device=lp.device, dtype=lp.dtype)      # cached so CUDA-graph capture never copies host data
    w = _ENTW[key]
    ent = (-(lp.exp() * lp).sum(-1) * w).sum(-1)
    return logp, ent


def bc_loss(logits, actions, sample_weight=None):
    loss = 0.0
    for i, l in enumerate(split_logits(logits)):
        ce = F.cross_entropy(l.reshape(-1, l.shape[-1]), actions[..., i].reshape(-1).long(),
                             reduction="none").reshape(actions.shape[:-1])
        if sample_weight is not None:
            w = sample_weight.to(device=ce.device, dtype=ce.dtype)
            loss = loss + (ce * w).sum() / w.sum().clamp_min(1.0)
        else:
            loss = loss + ce.mean()
    return loss


if __name__ == "__main__":
    net = ViperNet()
    n = sum(p.numel() for p in net.parameters())
    actor_n = sum(p.numel() for p in ActorOnly(net).parameters() if True)
    print(f"parameters: {n:,}")
    o = torch.rand(8, OBS_DIM) * 2 - 1
    o[:, HEAD_DIM::SLOT_DIM] = 0.0                      # all slots invalid -> must stay finite
    lg, h = net.step(o, net.initial_state(8, "cpu"))
    print(lg.shape, h.shape, torch.isfinite(lg).all().item())

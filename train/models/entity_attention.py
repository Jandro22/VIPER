"""entity_attention.py - policy networks for the v2 interface.

ViperPolicy(arch="brain")   design-doc section 7: type-specific entity projections -> shared MLP + type embedding -> optional
                            self-attention -> ownship/hidden-state cross-attention (4 heads) -> GRU -> pointer target head and
                            autoregressive masked heads.  Mirrors core/src/viper_nn.c exactly (train/export_c99.py).
ViperPolicy(arch="legacy")  the previous token-MoE encoder + Soft-MoE trunk + GRU with factorised heads, re-sized for either the
                            legacy observation + mask bits (Ablation 1a) or the v2 observation (1b).  Masks stay conditional.
Critic                      asymmetric, never exported: ownship observation + privileged truth state, symlog value; optionally
                            one value head per mission (--value-heads) so missions with different reward scales do not share one.

Amendment 6 options of the brain (all default off, so every earlier checkpoint loads and exports unchanged):
  hidden_size   GRU width independent of `width` (C99 runtime up to 512)
  blocks        residual pre-norm MLP blocks between the GRU and the heads: z = h + W2 silu(W1 LayerNorm(h)), inner 2H; the
                recurrent state stays h, so the hand-written recurrence (brain_recur.py) is untouched
  film          mission conditioning (needs ext): z = h (1 + g(m)) + b(m), g and b linear in the mission one-hot, starting
                at zero (identity), applied to the GRU output before the blocks and the heads
  ln_gru        layer-normalised GRU: each of the six H-wide gate pre-activations (input and memory part of reset, update
                and candidate) is normalised with its own gain and bias
  sysid         training-only head predicting the hidden domain-randomisation values (wind, mass, air density, DR scale)
                from the GRU state - online system identification; never exported

Action sampling, log-probability and entropy always use the SAME masked distribution (masks live in the rollout buffer)."""
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from iface import (ACT_BINS, NB, N_LOGITS, N_TGT, N_WPN, N_REF, HEAD_BINS, N_PREFIX, MASK_DIM, VM_WPN, VM_REF, VM_SPEED, VM_CM,
                   N_SLOTS, OWN_DIM, ENT_DIM, OBS_DIM, BASE_OBS_DIM, EXT_DIM, E_VALID, E_TYPE, N_TYPES, LEGACY_BASE_DIM, LEGACY_OBS_DIM,
                   PRIV_DIM, AUX_DIM, A_TGT, A_WPN, A_REF, A_SPEED, A_CM, A_RADAR, A_COMMIT, N_MISSIONS)
from models.brain_recur import BrainUnroll, layer_norm_parts

# gru_sequence() hands cuDNN the GRUCell's separate weight tensors on purpose (checkpoints keep the cell's names); the
# per-call copy is small.  The warning also reaches stderr, which a redirecting PowerShell script treats as a failure.
warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk of memory")

NEG = -1.0e4
LEG_HEAD, LEG_SLOT = 65, 14
# privileged-vector entries the system-ID head predicts (core/src/viper_env.c viper_env_privileged): wind north and east,
# aircraft mass, air-density offset, effective DR scale - quantities the actor never observes directly
SYSID_IDX = (0, 1, 2, 4, 11)


class ResidualBlock(nn.Module):
    """pre-norm residual MLP, inner width 2H; the output layer starts at zero so a new block begins as the identity."""

    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, 2 * dim)
        self.w2 = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.w2.weight); nn.init.zeros_(self.w2.bias)

    def forward(self, x):
        return x + self.w2(silu(self.w1(self.ln(x))))


def silu(x):
    return F.silu(x)


# ------------------------------------------------------------------ masks
def head_mask(b, mask, tgt):
    """bool [..., bins] of the legal choices of head b given the chosen target (mask uint8/bool [..., MASK_DIM])."""
    if b == A_TGT:
        return mask[..., :N_TGT] > 0
    if b in (A_WPN, A_REF):
        base, n = (VM_WPN, N_WPN) if b == A_WPN else (VM_REF, N_REF)
        idx = base + tgt.unsqueeze(-1) * n + torch.arange(n, device=mask.device)
        return torch.gather(mask, -1, idx) > 0
    if b == A_SPEED:
        return mask[..., VM_SPEED:VM_SPEED + ACT_BINS[A_SPEED]] > 0
    if b == A_CM:
        return mask[..., VM_CM:VM_CM + ACT_BINS[A_CM]] > 0
    return torch.ones(*mask.shape[:-1], ACT_BINS[b], dtype=torch.bool, device=mask.device)


def masked_logp(logits, legal):
    return F.log_softmax(logits.float().masked_fill(~legal, NEG), dim=-1)


_WIDEST = max(ACT_BINS[1:])                                      # widest head after the target pointer


def head_layout():
    """heads 1..NB-1 as one padded table: pos [NB-1, widest] = position among the HEAD_BINS logits, real = not padding."""
    pos = torch.zeros(NB - 1, _WIDEST, dtype=torch.long); real = torch.zeros(NB - 1, _WIDEST, dtype=torch.bool)
    off = 0
    for b in range(1, NB):
        n = ACT_BINS[b]
        pos[b - 1, :n] = torch.arange(off, off + n); real[b - 1, :n] = True
        off += n
    return pos, real


def legal_table(mask, tgt, pos, real):
    """legality of every head after the target, [B, NB-1, widest] (False on padding); same rules as head_mask()."""
    B = mask.shape[0]
    legal = real.expand(B, NB - 1, _WIDEST).clone()
    for b in (A_WPN, A_REF, A_SPEED, A_CM):
        legal[:, b - 1, :ACT_BINS[b]] = head_mask(b, mask, tgt)
    return legal


def gumbel_pick(lp, deterministic):
    if not deterministic:
        lp = lp - torch.log(-torch.log(torch.rand_like(lp).clamp(1e-9, 1 - 1e-7)))
    return lp.argmax(-1)


def gru_sequence(cell, x, h0, done_prev):
    """`cell` applied over x [T,B,I], hidden state zeroed before step t where done_prev [T,B] is set, as ONE cuDNN call.
    Every env's sequence is cut at its resets and the pieces run side by side as a batch -> outputs [T,B,H]."""
    T, B, I = x.shape
    start = done_prev.t() > 0                                    # [B,T], env-major
    start[:, 0] = True
    start = start.reshape(-1)
    seg = start.cumsum(0) - 1                                    # which piece each (env, t) belongs to
    first = torch.nonzero(start).squeeze(1)                      # flat index at which each piece begins
    t_of = torch.arange(T, device=x.device).repeat(B)
    off = t_of - t_of[first][seg]                                # position inside the piece
    flat = x.transpose(0, 1).reshape(B * T, I)
    pieces = flat.new_zeros(T, first.numel(), I).index_put((off, seg), flat)
    env = first // T
    carry = (first % T == 0) & (done_prev[0, env] <= 0)          # only a sequence's opening piece may inherit h0
    h = h0[env] * carry.unsqueeze(-1).to(h0.dtype)
    with torch.autocast("cuda", enabled=False):
        out, _ = torch._VF.gru(pieces.float(), h.unsqueeze(0).float(), [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh],
                               True, 1, 0.0, cell.training, False, False)
    return out[off, seg].view(B, T, -1).transpose(0, 1)


# ------------------------------------------------------------------ legacy encoder (kept for the abstraction ablations)
class TokenMoEEntityEncoder(nn.Module):
    """Entity-token encoder with masked self-attention and ownship cross-attention; a soft token router blends small experts."""

    def __init__(self, head_dim, slot_dim, d=64, ctx=128, experts=4):
        super().__init__()
        self.d, self.n_experts = d, experts
        self.token_embed = nn.Linear(slot_dim, d)
        self.token_router = nn.Linear(d, experts)
        self.token_experts = nn.ModuleList(nn.Linear(d, d) for _ in range(experts))
        self.gate = nn.Linear(head_dim, d)
        self.self_q = nn.Linear(d, d, bias=False); self.self_k = nn.Linear(d, d, bias=False); self.self_v = nn.Linear(d, d, bias=False)
        self.self_out = nn.Linear(d, d)
        self.query = nn.Linear(head_dim, d)
        self.cross_key = nn.Linear(d, d, bias=False); self.cross_value = nn.Linear(d, d, bias=False)
        self.out = nn.Sequential(nn.Linear(d, ctx), nn.SiLU())

    def _experts(self, slots):
        """per-token embedding and expert mixture (before the ownship gate) -> (tokens [..., d], router weights [..., experts])."""
        tokens = silu(self.token_embed(slots))
        tw = torch.softmax(self.token_router(tokens).float(), dim=-1).to(tokens.dtype)
        Wx = torch.cat([ex.weight for ex in self.token_experts]).to(tokens.dtype)
        Bx = torch.cat([ex.bias for ex in self.token_experts]).to(tokens.dtype)
        te = silu(F.linear(tokens, Wx, Bx)).unflatten(-1, (self.n_experts, self.d))
        return (te * tw.unsqueeze(-1)).sum(-2), tw

    def _pool(self, head, tokens, valid):
        """masked self-attention over the entity tokens, then ownship cross-attention -> [B, d]."""
        q, k, v = self.self_q(tokens), self.self_k(tokens), self.self_v(tokens)
        scale = self.d ** -0.5
        score = torch.matmul(q, k.transpose(-1, -2)).float() * scale
        attn = torch.softmax(score.masked_fill(~valid.unsqueeze(1), NEG), dim=-1).to(tokens.dtype)
        tokens = (tokens + self.self_out(torch.matmul(attn, v))) * valid.unsqueeze(-1).to(tokens.dtype)
        cs = (self.query(head).unsqueeze(1) * self.cross_key(tokens)).sum(-1).float() * scale
        cw = torch.softmax(cs.masked_fill(~valid, NEG), dim=-1).to(tokens.dtype)
        return (cw.unsqueeze(-1) * self.cross_value(tokens)).sum(1) * valid.any(-1, keepdim=True).to(tokens.dtype)

    def forward(self, head, slots, compact=False):
        valid = slots[..., 0] > 0.5
        if compact:
            pooled, route, used = self._occupied(head, slots, valid)
        else:
            tokens, tw = self._experts(slots)
            tokens = tokens * torch.sigmoid(self.gate(head)).unsqueeze(1)
            pooled = self._pool(head, tokens, valid)
            route, used = (tw * valid.unsqueeze(-1).to(tw.dtype)).sum((0, 1)), valid.sum()
        mean_route = route / used.clamp_min(1).to(route.dtype)
        balance = self.n_experts * mean_route.square().sum() - 1.0
        return self.out(pooled), balance.clamp_min(0.0)

    def _occupied(self, head, slots, valid, small=4):
        """the same result computed on occupied slots only (most are empty).  Data-dependent shapes, so for training batches,
        not for recorded graphs.  Empty slots never reach any output, so dropping them changes nothing."""
        B, S, d = slots.shape[0], slots.shape[1], self.d
        row, col = torch.nonzero(valid, as_tuple=True)
        tokens, tw = self._experts(slots[row, col])
        tokens = tokens * torch.sigmoid(self.gate(head)).index_select(0, row)
        count = valid.sum(1)
        place = (valid.cumsum(1) - 1)[row, col]                          # position among its row's occupied slots
        widest = max(int(count.max().item()), 1)
        packed = tokens.new_zeros(B, widest, d).index_put((row, place), tokens)
        present = torch.arange(widest, device=count.device) < count.unsqueeze(1)
        if widest <= small:
            pooled = self._pool(head, packed, present)
        else:                                                            # most rows hold few entities: attend to those separately
            few = torch.nonzero(count <= small).squeeze(1); many = torch.nonzero(count > small).squeeze(1)
            a = self._pool(head.index_select(0, few), packed.index_select(0, few)[:, :small], present.index_select(0, few)[:, :small])
            b = self._pool(head.index_select(0, many), packed.index_select(0, many), present.index_select(0, many))
            pooled = a.new_zeros(B, d).index_copy(0, few, a).index_copy(0, many, b.to(a.dtype))
        return pooled, tw.float().sum(0), count.sum()


class SoftMoE(nn.Module):
    """Dense soft task router; all experts remain differentiable under PPO."""

    def __init__(self, dim, experts=4):
        super().__init__()
        self.dim, self.n_experts = dim, experts
        self.router = nn.Linear(dim, experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim)) for _ in range(experts))

    def forward(self, x):
        w = torch.softmax(self.router(x).float(), dim=-1).to(x.dtype)
        out = torch.stack([ex(x) for ex in self.experts], dim=-2)
        mean_w = w.float().mean(tuple(range(w.ndim - 1)))
        return x + (out * w.unsqueeze(-1)).sum(-2), (self.n_experts * mean_w.square().sum() - 1.0).clamp_min(0.0)


# ------------------------------------------------------------------ policy
class ViperPolicy(nn.Module):
    def __init__(self, arch="brain", obs_mode="v2", width=1.0, self_attn=False, hidden=128, d=64, ctx=128, trunk=256,
                 hidden_size=None, blocks=0, sysid=False, ext=False, film=False, ln_gru=False):
        super().__init__()
        assert arch in ("brain", "legacy") and obs_mode in ("v2", "legacy")
        assert not (ext and arch != "brain"), "only the typed-entity brain reads the observation extension"
        assert not ((film or ln_gru) and arch != "brain"), "mission conditioning and the normalised GRU are brain options"
        assert not (film and not ext), "mission conditioning reads the mission from the observation extension (ext)"
        self.ext = bool(ext)                                       # brain: also read the extension block with the ownship block
        assert not (arch == "brain" and obs_mode == "legacy"), "the typed-entity brain reads the v2 observation"
        self.arch, self.obs_mode, self.width, self.self_attn = arch, obs_mode, float(width), bool(self_attn)
        self.radar_head = self.commit_head = False
        self.fused_gru = True                                      # training sequences: cuDNN (legacy) or brain_recur (brain)
        self.compact_slots = True                                  # legacy arch, training batches: compute occupied slots only
        self.occupied = None                                       # brain: set by the trainer around a training batch (encode)
        if arch == "brain":
            self.d_in, self.d, self.o, self.hidden = int(24 * width), int(64 * width), int(128 * width), int(128 * width)
            if hidden_size:
                self.hidden = int(hidden_size)
            d_, o_, H = self.d, self.o, self.hidden
            self.type_w = nn.Parameter(torch.empty(N_TYPES, self.d_in, ENT_DIM)); self.type_b = nn.Parameter(torch.zeros(N_TYPES, self.d_in))
            for t in range(N_TYPES):
                nn.init.kaiming_uniform_(self.type_w[t], a=math.sqrt(5))
            self.l1 = nn.Linear(self.d_in, d_); self.l2 = nn.Linear(d_, d_)
            self.type_emb = nn.Parameter(torch.randn(N_TYPES, d_) * 0.1)
            if self_attn:
                self.sq = nn.Linear(d_, d_, bias=False); self.sk = nn.Linear(d_, d_, bias=False); self.sv = nn.Linear(d_, d_, bias=False)
                self.so = nn.Linear(d_, d_)
                nn.init.zeros_(self.so.weight); nn.init.zeros_(self.so.bias)
            self.o1 = nn.Linear(OWN_DIM + (EXT_DIM if self.ext else 0), o_); self.o2 = nn.Linear(o_, o_)
            self.wq = nn.Linear(o_ + H, d_); self.wk = nn.Linear(d_, d_, bias=False); self.wv = nn.Linear(d_, d_, bias=False); self.wo = nn.Linear(d_, d_)
            self.gru = nn.GRUCell(o_ + d_, H)
            self.wp = nn.Linear(H, d_, bias=False)
            self.null_w = nn.Parameter(torch.zeros(H)); self.null_e = nn.Parameter(torch.zeros(d_))
            self.head_w = nn.Parameter(torch.randn(HEAD_BINS, H + d_ + N_PREFIX) * 0.01); self.head_b = nn.Parameter(torch.zeros(HEAD_BINS))
            m = torch.zeros(HEAD_BINS, N_PREFIX)
            off = 0
            for b in range(1, NB):
                m[off:off + ACT_BINS[b], :min(off, N_PREFIX)] = 1.0
                off += ACT_BINS[b]
            self.register_buffer("prefix_mask", m, persistent=False)
            self.own_dim = OWN_DIM
        else:
            self.hidden = hidden
            head_dim, slot_dim = (OWN_DIM, ENT_DIM) if obs_mode == "v2" else (LEG_HEAD + N_TGT + 6 + 4 + N_WPN + N_REF, LEG_SLOT + N_WPN + N_REF)
            self.enc = TokenMoEEntityEncoder(head_dim, slot_dim, d=d, ctx=ctx)
            self.fuse = nn.Sequential(nn.Linear(head_dim + ctx, trunk), nn.LayerNorm(trunk), nn.SiLU(), nn.Linear(trunk, trunk), nn.LayerNorm(trunk), nn.SiLU())
            self.task_moe = SoftMoE(trunk, 4)
            self.gru = nn.GRUCell(trunk, hidden)
            self.actor = nn.Linear(hidden, N_LOGITS)
            nn.init.orthogonal_(self.actor.weight, gain=0.01); nn.init.zeros_(self.actor.bias)
            self.own_dim = OWN_DIM if obs_mode == "v2" else LEG_HEAD
        self.obs_dim = OBS_DIM if obs_mode == "v2" else LEGACY_OBS_DIM
        self.aux_head = nn.Linear(self.hidden, AUX_DIM)
        self.film = None
        if film:
            self.film = nn.Linear(N_MISSIONS, 2 * self.hidden)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.ln_gru = bool(ln_gru)
        if self.ln_gru:
            self.ln_gain = nn.Parameter(torch.ones(6 * self.hidden)); self.ln_bias = nn.Parameter(torch.zeros(6 * self.hidden))
        self.blocks = int(blocks) if arch == "brain" else 0
        self.trunk_blocks = nn.ModuleList(ResidualBlock(self.hidden) for _ in range(self.blocks))
        self.sysid = bool(sysid)
        if self.sysid:
            self.sysid_head = nn.Linear(self.hidden, len(SYSID_IDX))
        self.balance = None
        pos, real = head_layout()
        self.register_buffer("head_pos", pos, persistent=False); self.register_buffer("head_real", real, persistent=False)
        self.register_buffer("head_off", torch.tensor([0] + [sum(ACT_BINS[1:b]) for b in range(1, NB)]), persistent=False)

    def config(self):
        c = dict(arch=self.arch, obs_mode=self.obs_mode, width=self.width, self_attn=self.self_attn, hidden=self.hidden)
        if self.arch == "brain" and self.hidden != int(128 * self.width):
            c["hidden_size"] = self.hidden
        if self.blocks:
            c["blocks"] = self.blocks
        if self.sysid:
            c["sysid"] = True
        if self.ext:
            c["ext"] = True
        if self.film is not None:
            c["film"] = True
        if self.ln_gru:
            c["ln_gru"] = True
        return c

    def mission_of(self, obs):
        """the mission one-hot of an observation with the extension (None without mission conditioning)."""
        return None if self.film is None else obs[..., BASE_OBS_DIM:BASE_OBS_DIM + N_MISSIONS]

    def trunk(self, h, mission=None):
        """between the recurrent state and the heads: mission conditioning, then the residual blocks (identity without them)."""
        if self.film is not None:
            g, b = F.linear(mission.to(h.dtype), self.film.weight.to(h.dtype), self.film.bias.to(h.dtype)).chunk(2, dim=-1)
            h = h * (1.0 + g) + b
        for blk in self.trunk_blocks:
            h = blk(h)
        return h

    @classmethod
    def from_config(cls, c):
        c = dict(c)
        if c.get("arch") == "brain":
            c.pop("hidden", None)
        return cls(**c)

    def initial_state(self, batch, device):
        return torch.zeros(batch, self.hidden, device=device)

    # ---- encoders (everything that does not depend on the hidden state) ----
    def encode(self, obs, compact=False):
        """obs [B, obs_dim] -> dict of per-step features.  compact: legacy arch skips empty entity slots (dynamic shapes)."""
        if self.arch == "legacy":
            if self.obs_mode == "v2":
                head = obs[:, :OWN_DIM]
                slots = obs[:, OWN_DIM:BASE_OBS_DIM].reshape(-1, N_SLOTS, ENT_DIM)
            else:
                m = obs[:, LEGACY_BASE_DIM:LEGACY_OBS_DIM]
                wpn = m[:, VM_WPN:VM_REF].reshape(-1, N_TGT, N_WPN); ref = m[:, VM_REF:VM_SPEED].reshape(-1, N_TGT, N_REF)
                head = torch.cat([obs[:, :LEG_HEAD], m[:, :N_TGT], m[:, VM_SPEED:], wpn[:, N_SLOTS], ref[:, N_SLOTS]], dim=-1)
                slots = torch.cat([obs[:, LEG_HEAD:LEGACY_BASE_DIM].reshape(-1, N_SLOTS, LEG_SLOT), wpn[:, :N_SLOTS], ref[:, :N_SLOTS]], dim=-1)
            ctx, bal_t = self.enc(head, slots, compact=compact)
            z, bal_k = self.task_moe(self.fuse(torch.cat([head, ctx], dim=-1)))
            self.balance = bal_t + bal_k
            return {"z": z}
        own = obs[:, :OWN_DIM]
        if self.ext:
            own = torch.cat([own, obs[:, BASE_OBS_DIM:OBS_DIM]], dim=-1)
        x = obs[:, OWN_DIM:BASE_OBS_DIM].reshape(-1, N_SLOTS, ENT_DIM)
        valid = x[..., E_VALID] > 0.5
        if self.occupied is None:
            E = self._tokens(x)                                                                # [B,16,d]
        else:                       # training batches: only the occupied slots (their indices, padded with one past the end)
            flat = x.reshape(-1, ENT_DIM)
            rows = flat.shape[0]
            et = self._tokens(flat.index_select(0, self.occupied.clamp(max=rows - 1)))
            E = et.new_zeros(rows + 1, self.d).index_copy(0, self.occupied, et)[:rows].reshape(-1, N_SLOTS, self.d)
        E = E * valid.unsqueeze(-1).to(E.dtype)
        if self.self_attn:
            h2 = self.d // 2
            q = self.sq(E).unflatten(-1, (2, h2)).transpose(1, 2); k = self.sk(E).unflatten(-1, (2, h2)).transpose(1, 2); v = self.sv(E).unflatten(-1, (2, h2)).transpose(1, 2)
            s = torch.matmul(q, k.transpose(-1, -2)).float() / math.sqrt(h2)
            w = torch.softmax(s.masked_fill(~valid[:, None, None, :], NEG), dim=-1).to(E.dtype)
            att = torch.matmul(w, v).transpose(1, 2).flatten(-2)
            E = E + self.so(att) * valid.unsqueeze(-1).to(E.dtype)
        o = silu(self.o2(silu(self.o1(own))))
        hd = self.d // 4
        K = self.wk(E).unflatten(-1, (4, hd)).transpose(1, 2); V = self.wv(E).unflatten(-1, (4, hd)).transpose(1, 2)
        self.balance = None
        return {"o": o, "E": E, "K": K, "V": V, "valid": valid}

    def _tokens(self, x):
        """brain: typed projection, shared MLP and type embedding of entity tokens [..., ENT_DIM] -> [..., d]."""
        typ = x[..., E_TYPE:E_TYPE + N_TYPES].argmax(-1)
        allp = F.linear(x, self.type_w.flatten(0, 1).to(x.dtype), self.type_b.flatten().to(x.dtype)).unflatten(-1, (N_TYPES, self.d_in))
        p = torch.gather(allp, -2, typ[..., None, None].expand(*typ.shape, 1, self.d_in)).squeeze(-2)
        # one-hot product rather than type_emb[typ]: indexing's backward adds 250k rows into 8 with atomics (~100 ms per batch)
        return self.l2(silu(self.l1(silu(p)))) + (F.one_hot(typ, N_TYPES).to(self.type_emb.dtype) @ self.type_emb).to(x.dtype)

    def recur(self, f, h):
        """one recurrent step from encoded features -> new hidden state (and stores the attention weights for probes)."""
        if self.arch == "legacy":
            return self.gru(f["z"], h)
        o = f["o"]
        q = self.wq(torch.cat([o, h.to(o.dtype)], dim=-1)).unflatten(-1, (4, self.d // 4))
        s = (q.unsqueeze(2) * f["K"]).sum(-1).float() / math.sqrt(self.d // 4)                  # [B,4,16]
        valid = f["valid"]
        w = torch.softmax(s.masked_fill(~valid[:, None, :], NEG), dim=-1)
        self.last_attention = w.detach()
        c = (w.to(o.dtype).unsqueeze(-1) * f["V"]).sum(2)
        if getattr(self, "knockout_head", None) is not None:
            c = c.clone(); c[:, self.knockout_head] = 0
        c = self.wo(c.flatten(-2)) * valid.any(-1, keepdim=True).to(o.dtype)
        self.last_context = c.detach()                                                          # for the C99 layer comparison
        if not self.ln_gru:
            return self.gru(torch.cat([o, c], dim=-1), h)
        with torch.autocast(h.device.type, enabled=False):                                      # float32, like brain_recur
            H = self.hidden
            x, h = torch.cat([o, c], dim=-1).float(), h.float()
            gi = layer_norm_parts(F.linear(x, self.gru.weight_ih, self.gru.bias_ih), self.ln_gain[:3 * H], self.ln_bias[:3 * H])[0]
            gh = layer_norm_parts(F.linear(h, self.gru.weight_hh, self.gru.bias_hh), self.ln_gain[3 * H:], self.ln_bias[3 * H:])[0]
            (ir, iz, i_n), (hr, hz, hn) = gi.chunk(3, dim=-1), gh.chunk(3, dim=-1)
            r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            n = torch.tanh(i_n + r * hn)
            return torch.lerp(n, h, z)

    def step(self, obs, h):
        f = self.encode(obs)
        h2 = self.recur(f, h)
        return (self.trunk(h2, self.mission_of(obs)), f.get("E")), h2

    def unroll(self, obs, h0, done_prev):
        """obs [T,B,obs_dim], h0 [B,H], done_prev [T,B] (1 = hidden reset before step t) -> (H [T,B,H], E [T*B,16,d] or None)."""
        T, B = obs.shape[:2]
        f = self.encode(obs.reshape(T * B, -1), compact=self.compact_slots)
        if self.arch == "legacy" and obs.is_cuda and self.fused_gru:     # the legacy memory does not depend on h through f
            return gru_sequence(self.gru, f["z"].reshape(T, B, -1), h0, done_prev), None
        if self.arch == "brain" and self.fused_gru and getattr(self, "knockout_head", None) is None:
            seq = lambda v: v.reshape(T, B, *v.shape[1:])
            norm = (self.ln_gain, self.ln_bias) if self.ln_gru else ()
            H = BrainUnroll.apply(seq(f["o"]), seq(f["K"]), seq(f["V"]), seq(f["valid"]), h0, done_prev, self.wq.weight, self.wq.bias,
                                  self.wo.weight, self.wo.bias, self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih, self.gru.bias_hh,
                                  *norm)
            return self.trunk(H, self.mission_of(obs)), f["E"]
        per_t = {k: v.reshape(T, B, *v.shape[1:]) for k, v in f.items()}
        h = h0
        out = []
        for t in range(T):
            h = h * (1.0 - done_prev[t]).unsqueeze(-1).to(h.dtype)
            h = self.recur({k: v[t] for k, v in per_t.items()}, h)
            out.append(h)
        return self.trunk(torch.stack(out), self.mission_of(obs)), f.get("E")

    # ---- heads ----
    def _tgt_logits(self, h, E):
        if self.arch == "legacy":
            return self.actor(h)[:, :N_TGT]
        ptr = self.wp(h)
        s = (E * ptr.unsqueeze(1)).sum(-1) / math.sqrt(self.d)
        return torch.cat([s, (h * self.null_w.to(h.dtype)).sum(-1, keepdim=True)], dim=-1)

    def _head_logits(self, h, E, tgt, prefix):
        """all 66 AR logits for the given prefix one-hot (brain) or the factorised logits (legacy)."""
        if self.arch == "legacy":
            return self.actor(h)[:, N_TGT:]
        Ex = torch.cat([E, self.null_e.to(E.dtype).expand(E.shape[0], 1, -1)], dim=1)
        et = torch.gather(Ex, 1, tgt[:, None, None].expand(-1, 1, self.d)).squeeze(1)
        with torch.autocast(h.device.type, enabled=False):          # small layer, full precision: act() and evaluate() agree
            base = torch.cat([h.float(), et.float()], dim=-1)
            n = self.hidden + self.d
            return F.linear(base, self.head_w[:, :n]) + F.linear(prefix.float(), self.head_w[:, n:] * self.prefix_mask) + self.head_b

    def _on(self, b):
        return not ((b == A_RADAR and not self.radar_head) or (b == A_COMMIT and not self.commit_head))

    def _on_flags(self, device):
        """float [NB-1]: 1 for every head after the target that is switched on (cached: no host-to-GPU copy per call)."""
        key = (self.radar_head, self.commit_head, device)
        if getattr(self, "_flags_key", None) != key:
            self._flags = torch.tensor([float(self._on(b)) for b in range(1, NB)], device=device); self._flags_key = key
        return self._flags

    def act(self, core, mask, deterministic=False):
        """core = (h, E) from step(); mask uint8 [B, MASK_DIM] -> (actions [B,11] long, log-prob [B])."""
        h, E = core
        B = h.shape[0]
        lt = masked_logp(self._tgt_logits(h, E), head_mask(A_TGT, mask, None))
        tgt = gumbel_pick(lt, deterministic)
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        if self.arch == "legacy":                                   # factorised heads: choose all of them at once
            on = self._on_flags(h.device)
            lg = self.actor(h)[:, N_TGT:].float()[:, self.head_pos]
            lp = masked_logp(lg, legal_table(mask, tgt, self.head_pos, self.head_real))
            a = gumbel_pick(lp, deterministic) * on.long()
            logp = logp + (lp.gather(-1, a.unsqueeze(-1)).squeeze(-1) * on).sum(-1)
            return torch.cat([tgt[:, None], a], dim=-1), logp
        # autoregressive heads: the part that ignores earlier choices once, then add each choice's column as it is made
        ptr_zero = h.new_zeros(B, N_PREFIX)
        static = self._head_logits(h, E, tgt, ptr_zero)
        cols = (self.head_w[:, self.hidden + self.d:] * self.prefix_mask).t()                        # [N_PREFIX, HEAD_BINS]
        cols = F.pad(cols, (0, 0, 0, 8))                                                             # choices past the prefix add nothing
        acts = [tgt]
        off = 0
        for b in range(1, NB):
            n = ACT_BINS[b]
            if self._on(b):
                lp = masked_logp(static[:, off:off + n], head_mask(b, mask, tgt))
                a = gumbel_pick(lp, deterministic)
                logp = logp + lp.gather(-1, a[:, None]).squeeze(-1)
            else:
                a = torch.zeros(B, dtype=torch.long, device=h.device)
            if off < N_PREFIX:
                static = static + cols.index_select(0, off + a)
            acts.append(a)
            off += n
        return torch.stack(acts, dim=-1), logp

    def evaluate(self, core, mask, actions):
        """core (h [B,H], E [B,16,d]); actions long [B,11] -> (log-prob [B], entropy [B], per-head log-prob table)."""
        h, E = core
        B = h.shape[0]
        tgt = actions[:, A_TGT]
        lt = masked_logp(self._tgt_logits(h, E), head_mask(A_TGT, mask, None))
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        ent = -(lt.exp() * lt).sum(-1)
        if self.arch == "legacy":
            logits = self.actor(h)[:, N_TGT:]
        else:
            chosen = (self.head_off[1:] + actions[:, 1:]).clamp(max=HEAD_BINS - 1)       # one bin per head, never shared
            hot = torch.zeros(B, HEAD_BINS, device=h.device).scatter_(1, chosen, 1.0)
            logits = self._head_logits(h, E, tgt, hot[:, :N_PREFIX])
        on = self._on_flags(h.device)
        lp = masked_logp(logits.float()[:, self.head_pos], legal_table(mask, tgt, self.head_pos, self.head_real))      # [B,NB-1,widest]
        logp = logp + (lp.gather(-1, actions[:, 1:].clamp(max=_WIDEST - 1).unsqueeze(-1)).squeeze(-1) * on).sum(-1)
        ent = ent - ((lp.exp() * lp).sum(-1) * on).sum(-1)
        tables = [lt] + [lp[:, b - 1, :ACT_BINS[b]] if self._on(b) else None for b in range(1, NB)]
        return logp, ent, tables


def table_kl(ref, cur):
    """sum over heads of KL(ref || cur) from two evaluate() tables on the same actions / masks."""
    kl = 0.0
    for r, c in zip(ref, cur):
        if r is not None:
            kl = kl + (r.exp() * (r - c)).sum(-1)
    return kl


class Critic(nn.Module):
    """Asymmetric critic (training only): ownship observation + privileged truth state -> symlog(value).
    heads > 1: one value per mission; forward() then takes each row's mission index.
    bins > 0: HL-Gauss distributional value - each head is a categorical distribution over `bins` equal cells of symlog value
    in [-vmax, vmax], trained by cross-entropy against a Gaussian 0.75 cells wide around the target; forward() is its mean.
    priv_extra: that many more privileged inputs (the privileged extension, concatenated to `priv` by the caller)."""

    def __init__(self, own_dim, width=256, heads=1, bins=0, vmax=4.0, priv_extra=0):
        super().__init__()
        self.own_dim, self.heads, self.bins, self.vmax, self.priv_extra = own_dim, int(heads), int(bins), float(vmax), int(priv_extra)
        self.net = nn.Sequential(nn.Linear(own_dim + PRIV_DIM + self.priv_extra, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, self.heads * max(1, self.bins)))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        if self.bins:
            edges = torch.linspace(-self.vmax, self.vmax, self.bins + 1)
            self.register_buffer("edges", edges, persistent=False)
            self.register_buffer("centres", 0.5 * (edges[:-1] + edges[1:]), persistent=False)

    def _head(self, obs, priv, mission):
        """the chosen head's raw output: [...] (scalar critic) or [..., bins]."""
        v = self.net(torch.cat([obs[..., :self.own_dim], priv], dim=-1))
        if not self.bins:
            if self.heads == 1:
                return v.squeeze(-1)
            return torch.gather(v, -1, mission.unsqueeze(-1).long()).squeeze(-1)
        v = v.unflatten(-1, (self.heads, self.bins))
        if self.heads == 1:
            return v.squeeze(-2)
        return torch.gather(v, -2, mission[..., None, None].long().expand(*mission.shape, 1, self.bins)).squeeze(-2)

    def forward(self, obs, priv, mission=None):
        v = self._head(obs, priv, mission)
        return (torch.softmax(v.float(), dim=-1) * self.centres).sum(-1) if self.bins else v

    def hl_gauss(self, target):
        """the target distribution over the cells for symlog values `target` [...] -> [..., bins]."""
        sigma = 0.75 * 2.0 * self.vmax / self.bins
        t = target.float().clamp(-self.vmax, self.vmax).unsqueeze(-1)
        cdf = torch.erf((self.edges - t) / (math.sqrt(2.0) * sigma))
        return (cdf[..., 1:] - cdf[..., :-1]) / (cdf[..., -1:] - cdf[..., :1])

    def loss(self, obs, priv, mission, target):
        """per-element value loss against symlog targets: squared error, or cross-entropy with the HL-Gauss target."""
        v = self._head(obs, priv, mission)
        if not self.bins:
            return (v.float() - target).square()
        return -(self.hl_gauss(target) * F.log_softmax(v.float(), dim=-1)).sum(-1)

    def load_from(self, state):
        """a checkpoint's critic: extra privileged inputs start with zero weights; a different number of value heads copies
        head 0; a different kind of output (scalar against distribution, or another cell count) starts afresh."""
        state = dict(state)
        w0 = state["net.0.weight"]
        if w0.shape[1] < self.net[0].in_features:
            state["net.0.weight"] = torch.cat([w0, w0.new_zeros(w0.shape[0], self.net[0].in_features - w0.shape[1])], dim=1)
        w, b = state["net.4.weight"], state["net.4.bias"]
        if w.shape[0] != self.net[-1].out_features:
            if not self.bins and w.shape[0] < 32:                       # scalar heads: widen from head 0
                state["net.4.weight"] = w[:1].repeat(self.heads, 1); state["net.4.bias"] = b[:1].repeat(self.heads)
            else:
                state["net.4.weight"] = self.net[-1].weight.detach().clone(); state["net.4.bias"] = self.net[-1].bias.detach().clone()
        self.load_state_dict(state)


def widen_for_ext(net):
    """a copy of a brain that also reads the observation extension, its new input weights zero: it acts exactly as the
    original until it is trained"""
    assert net.arch == "brain" and not net.ext
    wide = ViperPolicy.from_config({**net.config(), "ext": True}).to(next(net.parameters()).device)
    state = dict(net.state_dict())
    w = torch.zeros_like(wide.o1.weight)
    w[:, :OWN_DIM] = state["o1.weight"]
    state["o1.weight"] = w
    wide.load_state_dict(state)
    wide.radar_head, wide.commit_head = net.radar_head, net.commit_head
    return wide


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def save_policy(path, net, critic=None, **extra):
    torch.save({"config": net.config(), "model": net.state_dict(), "critic": None if critic is None else critic.state_dict(),
                "radar_head": net.radar_head, "commit_head": net.commit_head, **extra}, path)


def load_policy(path, device="cuda"):
    from iface import SCHEMA_HASH
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("schema") not in (None, SCHEMA_HASH):
        raise RuntimeError(f"SCHEMA MISMATCH: checkpoint {ck['schema']:08x} vs interface {SCHEMA_HASH:08x}")
    net = ViperPolicy.from_config(ck["config"]).to(device)
    net.load_state_dict(ck["model"])
    net.radar_head, net.commit_head = ck.get("radar_head", False), ck.get("commit_head", False)
    return net, ck

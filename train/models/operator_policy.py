"""operator_policy.py - the network of the non-jet agents (ground-defence sites, the helicopter), the same shape of brain as
the pilot's: type-specific entity projections -> shared MLP + type embedding -> [self-attention] -> ownship cross-attention
(4 heads) -> GRU [layer-normalised] -> [residual blocks] -> pointer target head and autoregressive masked heads.  An
interface with an egocentric patch adds a two-layer strided convolution whose features join the ownship inputs.
core/src/viper_nn.c runs the exported file; train/export_c99.py writes it."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from iface import E_TYPE, N_TYPES
from models.brain_recur import BrainUnroll, layer_norm_parts
from models.entity_attention import ResidualBlock, masked_logp, gumbel_pick, NEG


@dataclass(frozen=True)
class Spec:
    """one interface (viper_iface.h): sizes, action heads, which part of the mask restricts each head (offset, stride per
    chosen target; offset None: every choice legal), and the patch encoder (channels, cells, conv1, conv2, features)"""
    name: str
    schema: int
    own: int
    ent: int
    slots: int
    bins: tuple
    mask_at: tuple
    mask_per_target: tuple
    mask_dim: int
    patch: tuple = None

    @property
    def obs_dim(self):
        return self.own + self.slots * self.ent + (self.patch[0] * self.patch[1] ** 2 if self.patch else 0)

    @property
    def n_logits(self):
        return sum(self.bins)

    @property
    def head_bins(self):
        return self.n_logits - self.bins[0]

    @property
    def n_prefix(self):
        return self.head_bins - self.bins[-1]


def head_mask(spec, b, mask, tgt):
    """bool [B, bins] of the legal choices of head b given the chosen target (mask uint8 [B, spec.mask_dim])."""
    n, at, per = spec.bins[b], spec.mask_at[b], spec.mask_per_target[b]
    if b == 0:
        return mask[:, at:at + n] > 0
    if at is None:
        return torch.ones(mask.shape[0], n, dtype=torch.bool, device=mask.device)
    if not per:
        return mask[:, at:at + n] > 0
    idx = at + tgt[:, None] * per + torch.arange(n, device=mask.device)
    return torch.gather(mask, 1, idx) > 0


class OperatorPolicy(nn.Module):
    ext = False
    film = None
    radar_head = commit_head = False

    def __init__(self, spec, hidden_size=192, blocks=0, self_attn=False, ln_gru=False, d_in=24, d=64, o=128):
        super().__init__()
        self.spec = spec
        self.d_in, self.d, self.o, self.hidden = int(d_in), int(d), int(o), int(hidden_size)
        self.self_attn, self.ln_gru, self.blocks = bool(self_attn), bool(ln_gru), int(blocks)
        self.width = self.d / 64.0
        H = self.hidden
        self.type_w = nn.Parameter(torch.empty(N_TYPES, self.d_in, spec.ent))
        self.type_b = nn.Parameter(torch.zeros(N_TYPES, self.d_in))
        for t in range(N_TYPES):
            nn.init.kaiming_uniform_(self.type_w[t], a=math.sqrt(5))
        self.l1 = nn.Linear(self.d_in, self.d); self.l2 = nn.Linear(self.d, self.d)
        self.type_emb = nn.Parameter(torch.randn(N_TYPES, self.d) * 0.1)
        if self.self_attn:
            self.sq = nn.Linear(self.d, self.d, bias=False); self.sk = nn.Linear(self.d, self.d, bias=False)
            self.sv = nn.Linear(self.d, self.d, bias=False); self.so = nn.Linear(self.d, self.d)
            nn.init.zeros_(self.so.weight); nn.init.zeros_(self.so.bias)
        extra = 0
        if spec.patch:
            channels, cells, c1, c2, feat = spec.patch
            side = cells
            for _ in range(2):
                side = (side - 1) // 2 + 1
            self.conv1 = nn.Conv2d(channels, c1, 3, stride=2, padding=1)
            self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
            self.pfc = nn.Linear(c2 * side * side, feat)
            extra = feat
        self.o1 = nn.Linear(spec.own + extra, self.o); self.o2 = nn.Linear(self.o, self.o)
        self.wq = nn.Linear(self.o + H, self.d); self.wk = nn.Linear(self.d, self.d, bias=False)
        self.wv = nn.Linear(self.d, self.d, bias=False); self.wo = nn.Linear(self.d, self.d)
        self.gru = nn.GRUCell(self.o + self.d, H)
        self.wp = nn.Linear(H, self.d, bias=False)
        self.null_w = nn.Parameter(torch.zeros(H)); self.null_e = nn.Parameter(torch.zeros(self.d))
        self.head_w = nn.Parameter(torch.randn(spec.head_bins, H + self.d + spec.n_prefix) * 0.01)
        self.head_b = nn.Parameter(torch.zeros(spec.head_bins))
        m = torch.zeros(spec.head_bins, spec.n_prefix)                # a head sees the one-hots of the heads before it only
        off = 0
        for b in range(1, len(spec.bins)):
            m[off:off + spec.bins[b], :min(off, spec.n_prefix)] = 1.0
            off += spec.bins[b]
        self.register_buffer("prefix_mask", m, persistent=False)
        if self.ln_gru:
            self.ln_gain = nn.Parameter(torch.ones(6 * H)); self.ln_bias = nn.Parameter(torch.zeros(6 * H))
        self.trunk_blocks = nn.ModuleList(ResidualBlock(H) for _ in range(self.blocks))

    def config(self):
        return dict(hidden_size=self.hidden, blocks=self.blocks, self_attn=self.self_attn, ln_gru=self.ln_gru,
                    d_in=self.d_in, d=self.d, o=self.o)

    def initial_state(self, batch, device):
        return torch.zeros(batch, self.hidden, device=device)

    # ---- everything that does not depend on the memory ----
    def encode(self, obs):
        S = self.spec
        own = obs[:, :S.own]
        x = obs[:, S.own:S.own + S.slots * S.ent].reshape(-1, S.slots, S.ent)
        valid = x[..., 0] > 0.5
        typ = x[..., E_TYPE:E_TYPE + N_TYPES].argmax(-1)
        allp = F.linear(x, self.type_w.flatten(0, 1).to(x.dtype), self.type_b.flatten().to(x.dtype)).unflatten(-1, (N_TYPES, self.d_in))
        p = torch.gather(allp, -2, typ[..., None, None].expand(*typ.shape, 1, self.d_in)).squeeze(-2)
        E = self.l2(F.silu(self.l1(F.silu(p)))) + (F.one_hot(typ, N_TYPES).to(self.type_emb.dtype) @ self.type_emb).to(x.dtype)
        E = E * valid.unsqueeze(-1).to(E.dtype)
        if self.self_attn:
            h2 = self.d // 2
            q, k, v = (w(E).unflatten(-1, (2, h2)).transpose(1, 2) for w in (self.sq, self.sk, self.sv))
            s = torch.matmul(q, k.transpose(-1, -2)).float() / math.sqrt(h2)
            w = torch.softmax(s.masked_fill(~valid[:, None, None, :], NEG), dim=-1).to(E.dtype)
            att = torch.matmul(w, v).transpose(1, 2).flatten(-2)
            E = E + self.so(att) * valid.unsqueeze(-1).to(E.dtype)
        if S.patch:
            channels, cells = S.patch[0], S.patch[1]
            g = obs[:, S.own + S.slots * S.ent:].reshape(-1, channels, cells, cells)
            g = F.silu(self.conv2(F.silu(self.conv1(g))))
            own = torch.cat([own, F.silu(self.pfc(g.flatten(1)))], dim=-1)
        o = F.silu(self.o2(F.silu(self.o1(own))))
        hd = self.d // 4
        K = self.wk(E).unflatten(-1, (4, hd)).transpose(1, 2); V = self.wv(E).unflatten(-1, (4, hd)).transpose(1, 2)
        return {"o": o, "E": E, "K": K, "V": V, "valid": valid}

    def recur(self, f, h):
        o = f["o"]
        q = self.wq(torch.cat([o, h.to(o.dtype)], dim=-1)).unflatten(-1, (4, self.d // 4))
        s = (q.unsqueeze(2) * f["K"]).sum(-1).float() / math.sqrt(self.d // 4)
        valid = f["valid"]
        w = torch.softmax(s.masked_fill(~valid[:, None, :], NEG), dim=-1)
        c = (w.to(o.dtype).unsqueeze(-1) * f["V"]).sum(2)
        c = self.wo(c.flatten(-2)) * valid.any(-1, keepdim=True).to(o.dtype)
        self.last_context = c.detach()                                       # for the C99 layer comparison
        if not self.ln_gru:
            return self.gru(torch.cat([o, c], dim=-1), h)
        with torch.autocast(h.device.type, enabled=False):
            H = self.hidden
            x, h = torch.cat([o, c], dim=-1).float(), h.float()
            gi = layer_norm_parts(F.linear(x, self.gru.weight_ih, self.gru.bias_ih), self.ln_gain[:3 * H], self.ln_bias[:3 * H])[0]
            gh = layer_norm_parts(F.linear(h, self.gru.weight_hh, self.gru.bias_hh), self.ln_gain[3 * H:], self.ln_bias[3 * H:])[0]
            (ir, iz, i_n), (hr, hz, hn) = gi.chunk(3, dim=-1), gh.chunk(3, dim=-1)
            r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            n = torch.tanh(i_n + r * hn)
            return torch.lerp(n, h, z)

    def trunk(self, h):
        for blk in self.trunk_blocks:
            h = blk(h)
        return h

    def step(self, obs, h):
        """obs [B, obs_dim] -> ((features for the heads, entity tokens), new memory)"""
        f = self.encode(obs)
        h2 = self.recur(f, h)
        return (self.trunk(h2), f["E"]), h2

    def unroll(self, obs, h0, done_prev):
        """obs [T,B,obs], h0 [B,H], done_prev [T,B] (1 = memory reset before step t) -> (H [T,B,H], E [T*B,16,d])"""
        T, B = obs.shape[:2]
        f = self.encode(obs.reshape(T * B, -1))
        seq = lambda v: v.reshape(T, B, *v.shape[1:])
        norm = (self.ln_gain, self.ln_bias) if self.ln_gru else ()
        H = BrainUnroll.apply(seq(f["o"]), seq(f["K"]), seq(f["V"]), seq(f["valid"]), h0, done_prev, self.wq.weight, self.wq.bias,
                              self.wo.weight, self.wo.bias, self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih,
                              self.gru.bias_hh, *norm)
        return self.trunk(H), f["E"]

    # ---- heads ----
    def _tgt_logits(self, h, E):
        s = (E * self.wp(h).unsqueeze(1)).sum(-1) / math.sqrt(self.d)
        return torch.cat([s, (h * self.null_w.to(h.dtype)).sum(-1, keepdim=True)], dim=-1)

    def _head_logits(self, h, E, tgt, prefix):
        Ex = torch.cat([E, self.null_e.to(E.dtype).expand(E.shape[0], 1, -1)], dim=1)
        et = torch.gather(Ex, 1, tgt[:, None, None].expand(-1, 1, self.d)).squeeze(1)
        with torch.autocast(h.device.type, enabled=False):
            base = torch.cat([h.float(), et.float()], dim=-1)
            n = self.hidden + self.d
            return F.linear(base, self.head_w[:, :n]) + F.linear(prefix.float(), self.head_w[:, n:] * self.prefix_mask) + self.head_b

    def _prefix(self, actions):
        S = self.spec
        hot = torch.zeros(actions.shape[0], S.head_bins, device=actions.device)
        off = 0
        for b in range(1, len(S.bins)):
            hot.scatter_(1, off + actions[:, b:b + 1], 1.0)
            off += S.bins[b]
        return hot[:, :S.n_prefix]

    def logits(self, core, actions):
        """all raw logits for the given actions (the C runtime's layout), for the parity tests"""
        h, E = core
        tgt = actions[:, 0]
        return torch.cat([self._tgt_logits(h, E).float(), self._head_logits(h, E, tgt, self._prefix(actions))], dim=-1)

    def act(self, core, mask, deterministic=False):
        """core = (h, E) from step(); mask uint8 [B, mask_dim] -> (actions [B, heads] long, log-prob [B])"""
        h, E = core
        bins = self.spec.bins
        lt = masked_logp(self._tgt_logits(h, E), head_mask(self.spec, 0, mask, None))
        tgt = gumbel_pick(lt, deterministic)
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        acts = torch.zeros(h.shape[0], len(bins), dtype=torch.long, device=h.device)
        acts[:, 0] = tgt
        off = 0
        for b in range(1, len(bins)):
            n = bins[b]
            lg = self._head_logits(h, E, tgt, self._prefix(acts))[:, off:off + n]      # sees the choices made so far
            lp = masked_logp(lg, head_mask(self.spec, b, mask, tgt))
            a = gumbel_pick(lp, deterministic)
            logp = logp + lp.gather(-1, a[:, None]).squeeze(-1)
            acts[:, b] = a
            off += n
        return acts, logp

    def evaluate(self, core, mask, actions):
        """-> (log-prob [B], entropy [B])"""
        h, E = core
        bins = self.spec.bins
        tgt = actions[:, 0]
        lt = masked_logp(self._tgt_logits(h, E), head_mask(self.spec, 0, mask, None))
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        ent = -(lt.exp() * lt).sum(-1)
        logits = self._head_logits(h, E, tgt, self._prefix(actions))
        off = 0
        for b in range(1, len(bins)):
            n = bins[b]
            lp = masked_logp(logits[:, off:off + n], head_mask(self.spec, b, mask, tgt))
            logp = logp + lp.gather(-1, actions[:, b:b + 1]).squeeze(-1)
            ent = ent - (lp.exp() * lp).sum(-1)
            off += n
        return logp, ent


def save_operator(path, kind, net, critic=None, **extra):
    torch.save({"kind": kind, "schema": net.spec.schema, "config": net.config(), "model": net.state_dict(),
                "critic": None if critic is None else critic.state_dict(), **extra}, path)


def load_operator(path, kind, cls, schema, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != kind or ck.get("schema") != schema:
        raise RuntimeError(f"{path}: not a {kind} checkpoint of this interface")
    net = cls(**ck["config"]).to(device)
    net.load_state_dict(ck["model"])
    return net, ck

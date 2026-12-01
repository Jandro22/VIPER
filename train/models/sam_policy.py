"""sam_policy.py - the ground-defence operator network (core/include/viper_sam.h), the same shape of brain as the pilot's:
type-specific entity projections -> shared MLP + type embedding -> [self-attention] -> own-site cross-attention (4 heads) ->
GRU [layer-normalised] -> [residual blocks] -> pointer target head and autoregressive masked heads (radar mode, launch,
shutdown).  core/src/viper_nn.c runs the exported file; train/export_c99.py writes it.  The default is about 300,000 weights.
The critic sees the simulator's truth and is never exported."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from iface import (SAM_ACT_BINS, SAM_N_LOGITS, SAM_HEAD_BINS, SAM_N_PREFIX, SAM_OWN_DIM, SAM_ENT_DIM, SAM_SLOTS, SAM_OBS_DIM,
                   SAM_VM_RADAR, SAM_VM_LAUNCH, SAM_VM_SHUT, SAM_AGENTS, SAM_SCHEMA_HASH, E_TYPE, N_TYPES, PRIV_DIM, PRIVX_DIM)
from models.brain_recur import BrainUnroll, layer_norm_parts
from models.entity_attention import ResidualBlock, masked_logp, gumbel_pick, NEG

NB = len(SAM_ACT_BINS)
N_TGT = SAM_ACT_BINS[0]
A_TGT, A_RADAR, A_LAUNCH, A_SHUT = range(NB)


def head_mask(b, mask, tgt):
    """bool [B, bins] of the legal choices of head b given the chosen target (mask uint8 [B, SAM_MASK_DIM])."""
    if b == A_TGT:
        return mask[:, :N_TGT] > 0
    if b == A_RADAR:
        return mask[:, SAM_VM_RADAR:SAM_VM_RADAR + SAM_ACT_BINS[b]] > 0
    if b == A_LAUNCH:
        idx = SAM_VM_LAUNCH + tgt[:, None] * SAM_ACT_BINS[b] + torch.arange(SAM_ACT_BINS[b], device=mask.device)
        return torch.gather(mask, 1, idx) > 0
    return mask[:, SAM_VM_SHUT:SAM_VM_SHUT + SAM_ACT_BINS[b]] > 0


class SamPolicy(nn.Module):
    sam = True                      # export_c99.py and the loaders tell the two interfaces apart by this
    ext = False
    film = None
    radar_head = commit_head = False

    def __init__(self, hidden_size=192, blocks=0, self_attn=False, ln_gru=False, d_in=24, d=64, o=128):
        super().__init__()
        self.d_in, self.d, self.o, self.hidden = int(d_in), int(d), int(o), int(hidden_size)
        self.self_attn, self.ln_gru, self.blocks = bool(self_attn), bool(ln_gru), int(blocks)
        self.width = self.d / 64.0
        H = self.hidden
        self.type_w = nn.Parameter(torch.empty(N_TYPES, self.d_in, SAM_ENT_DIM))
        self.type_b = nn.Parameter(torch.zeros(N_TYPES, self.d_in))
        for t in range(N_TYPES):
            nn.init.kaiming_uniform_(self.type_w[t], a=math.sqrt(5))
        self.l1 = nn.Linear(self.d_in, self.d); self.l2 = nn.Linear(self.d, self.d)
        self.type_emb = nn.Parameter(torch.randn(N_TYPES, self.d) * 0.1)
        if self.self_attn:
            self.sq = nn.Linear(self.d, self.d, bias=False); self.sk = nn.Linear(self.d, self.d, bias=False)
            self.sv = nn.Linear(self.d, self.d, bias=False); self.so = nn.Linear(self.d, self.d)
            nn.init.zeros_(self.so.weight); nn.init.zeros_(self.so.bias)
        self.o1 = nn.Linear(SAM_OWN_DIM, self.o); self.o2 = nn.Linear(self.o, self.o)
        self.wq = nn.Linear(self.o + H, self.d); self.wk = nn.Linear(self.d, self.d, bias=False)
        self.wv = nn.Linear(self.d, self.d, bias=False); self.wo = nn.Linear(self.d, self.d)
        self.gru = nn.GRUCell(self.o + self.d, H)
        self.wp = nn.Linear(H, self.d, bias=False)
        self.null_w = nn.Parameter(torch.zeros(H)); self.null_e = nn.Parameter(torch.zeros(self.d))
        self.head_w = nn.Parameter(torch.randn(SAM_HEAD_BINS, H + self.d + SAM_N_PREFIX) * 0.01)
        self.head_b = nn.Parameter(torch.zeros(SAM_HEAD_BINS))
        m = torch.zeros(SAM_HEAD_BINS, SAM_N_PREFIX)                  # a head sees the one-hots of the heads before it only
        off = 0
        for b in range(1, NB):
            m[off:off + SAM_ACT_BINS[b], :min(off, SAM_N_PREFIX)] = 1.0
            off += SAM_ACT_BINS[b]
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
        own = obs[:, :SAM_OWN_DIM]
        x = obs[:, SAM_OWN_DIM:SAM_OBS_DIM].reshape(-1, SAM_SLOTS, SAM_ENT_DIM)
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
        """obs [B, SAM_OBS_DIM] -> ((features for the heads, entity tokens), new memory)"""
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

    def logits(self, core, actions):
        """all SAM_N_LOGITS raw logits for the given actions (the C runtime's layout), for the parity test"""
        h, E = core
        tgt = actions[:, A_TGT]
        return torch.cat([self._tgt_logits(h, E).float(), self._head_logits(h, E, tgt, self._prefix(actions))], dim=-1)

    def _prefix(self, actions):
        hot = torch.zeros(actions.shape[0], SAM_HEAD_BINS, device=actions.device)
        off = 0
        for b in range(1, NB):
            hot.scatter_(1, off + actions[:, b:b + 1], 1.0)
            off += SAM_ACT_BINS[b]
        return hot[:, :SAM_N_PREFIX]

    def act(self, core, mask, deterministic=False):
        """core = (h, E) from step(); mask uint8 [B, SAM_MASK_DIM] -> (actions [B,4] long, log-prob [B])"""
        h, E = core
        lt = masked_logp(self._tgt_logits(h, E), head_mask(A_TGT, mask, None))
        tgt = gumbel_pick(lt, deterministic)
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        acts = torch.zeros(h.shape[0], NB, dtype=torch.long, device=h.device)
        acts[:, A_TGT] = tgt
        off = 0
        for b in range(1, NB):
            n = SAM_ACT_BINS[b]
            lg = self._head_logits(h, E, tgt, self._prefix(acts))[:, off:off + n]      # sees the choices made so far
            lp = masked_logp(lg, head_mask(b, mask, tgt))
            a = gumbel_pick(lp, deterministic)
            logp = logp + lp.gather(-1, a[:, None]).squeeze(-1)
            acts[:, b] = a
            off += n
        return acts, logp

    def evaluate(self, core, mask, actions):
        """-> (log-prob [B], entropy [B])"""
        h, E = core
        tgt = actions[:, A_TGT]
        lt = masked_logp(self._tgt_logits(h, E), head_mask(A_TGT, mask, None))
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        ent = -(lt.exp() * lt).sum(-1)
        logits = self._head_logits(h, E, tgt, self._prefix(actions))
        off = 0
        for b in range(1, NB):
            n = SAM_ACT_BINS[b]
            lp = masked_logp(logits[:, off:off + n], head_mask(b, mask, tgt))
            logp = logp + lp.gather(-1, actions[:, b:b + 1]).squeeze(-1)
            ent = ent - (lp.exp() * lp).sum(-1)
            off += n
        return logp, ent


class SamCritic(nn.Module):
    """training only: the site's observation, the privileged state of the flown aircraft and which site this is -> symlog value"""

    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(SAM_OBS_DIM + PRIV_DIM + PRIVX_DIM + SAM_AGENTS, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs, priv, site):
        """obs [..., SAM_OBS_DIM], priv [..., PRIV_DIM + PRIVX_DIM], site one-hot [..., SAM_AGENTS] -> [...]"""
        return self.net(torch.cat([obs, priv, site], dim=-1)).squeeze(-1)


def save_sam(path, net, critic=None, **extra):
    torch.save({"kind": "sam", "schema": SAM_SCHEMA_HASH, "config": net.config(), "model": net.state_dict(),
                "critic": None if critic is None else critic.state_dict(), **extra}, path)


def load_sam(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != "sam" or ck.get("schema") != SAM_SCHEMA_HASH:
        raise RuntimeError(f"{path}: not a ground-defence checkpoint of this interface")
    net = SamPolicy(**ck["config"]).to(device)
    net.load_state_dict(ck["model"])
    return net, ck

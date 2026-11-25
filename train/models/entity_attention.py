"""entity_attention.py - policy networks for the v2 interface.

ViperPolicy(arch="brain")   design-doc section 7: type-specific entity projections -> shared MLP + type embedding -> optional
                            self-attention -> ownship/hidden-state cross-attention (4 heads) -> GRU -> pointer target head and
                            autoregressive masked heads.  Mirrors core/src/viper_nn.c exactly (train/export_c99.py).
ViperPolicy(arch="legacy")  the previous token-MoE encoder + Soft-MoE trunk + GRU with factorised heads, re-sized for either the
                            legacy observation + mask bits (Ablation 1a) or the v2 observation (1b).  Masks stay conditional.
Critic                      asymmetric, never exported: ownship observation + privileged truth state, symlog value.

Action sampling, log-probability and entropy always use the SAME masked distribution (masks live in the rollout buffer)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from iface import (ACT_BINS, NB, N_LOGITS, N_TGT, N_WPN, N_REF, HEAD_BINS, N_PREFIX, MASK_DIM, VM_WPN, VM_REF, VM_SPEED, VM_CM,
                   N_SLOTS, OWN_DIM, ENT_DIM, OBS_DIM, E_VALID, E_TYPE, N_TYPES, LEGACY_BASE_DIM, LEGACY_OBS_DIM, PRIV_DIM, AUX_DIM,
                   A_TGT, A_WPN, A_REF, A_SPEED, A_CM, A_RADAR, A_COMMIT)

NEG = -1.0e4
LEG_HEAD, LEG_SLOT = 65, 14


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

    def forward(self, head, slots):
        valid = slots[..., 0] > 0.5
        mask = valid.unsqueeze(-1)
        tokens = silu(self.token_embed(slots))
        tw = torch.softmax(self.token_router(tokens).float(), dim=-1).to(tokens.dtype)
        E = self.n_experts
        Wx = torch.cat([ex.weight for ex in self.token_experts]).to(tokens.dtype)
        Bx = torch.cat([ex.bias for ex in self.token_experts]).to(tokens.dtype)
        te = silu(F.linear(tokens, Wx, Bx)).unflatten(-1, (E, self.d))
        tokens = (te * tw.unsqueeze(-1)).sum(-2) * torch.sigmoid(self.gate(head)).unsqueeze(1)
        q, k, v = self.self_q(tokens), self.self_k(tokens), self.self_v(tokens)
        scale = self.d ** -0.5
        score = torch.matmul(q, k.transpose(-1, -2)).float() * scale
        attn = torch.softmax(score.masked_fill(~valid.unsqueeze(1), NEG), dim=-1).to(tokens.dtype)
        tokens = (tokens + self.self_out(torch.matmul(attn, v))) * mask.to(tokens.dtype)
        cs = (self.query(head).unsqueeze(1) * self.cross_key(tokens)).sum(-1).float() * scale
        cw = torch.softmax(cs.masked_fill(~valid, NEG), dim=-1).to(tokens.dtype)
        pooled = (cw.unsqueeze(-1) * self.cross_value(tokens)).sum(1) * valid.any(-1, keepdim=True).to(tokens.dtype)
        mean_route = (tw * mask.to(tw.dtype)).sum((0, 1)) / valid.sum().clamp_min(1).to(tw.dtype)
        balance = self.n_experts * mean_route.square().sum() - 1.0
        return self.out(pooled), balance.clamp_min(0.0)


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
    def __init__(self, arch="brain", obs_mode="v2", width=1.0, self_attn=False, hidden=128, d=64, ctx=128, trunk=256):
        super().__init__()
        assert arch in ("brain", "legacy") and obs_mode in ("v2", "legacy")
        assert not (arch == "brain" and obs_mode == "legacy"), "the typed-entity brain reads the v2 observation"
        self.arch, self.obs_mode, self.width, self.self_attn = arch, obs_mode, float(width), bool(self_attn)
        self.radar_head = self.commit_head = False
        if arch == "brain":
            self.d_in, self.d, self.o, self.hidden = int(24 * width), int(64 * width), int(128 * width), int(128 * width)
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
            self.o1 = nn.Linear(OWN_DIM, o_); self.o2 = nn.Linear(o_, o_)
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
        self.balance = None

    def config(self):
        return dict(arch=self.arch, obs_mode=self.obs_mode, width=self.width, self_attn=self.self_attn, hidden=self.hidden)

    @classmethod
    def from_config(cls, c):
        c = dict(c)
        if c.get("arch") == "brain":
            c.pop("hidden", None)
        return cls(**c)

    def initial_state(self, batch, device):
        return torch.zeros(batch, self.hidden, device=device)

    # ---- encoders (everything that does not depend on the hidden state) ----
    def encode(self, obs):
        """obs [B, obs_dim] -> dict of per-step features."""
        if self.arch == "legacy":
            if self.obs_mode == "v2":
                head = obs[:, :OWN_DIM]
                slots = obs[:, OWN_DIM:OBS_DIM].reshape(-1, N_SLOTS, ENT_DIM)
            else:
                m = obs[:, LEGACY_BASE_DIM:LEGACY_OBS_DIM]
                wpn = m[:, VM_WPN:VM_REF].reshape(-1, N_TGT, N_WPN); ref = m[:, VM_REF:VM_SPEED].reshape(-1, N_TGT, N_REF)
                head = torch.cat([obs[:, :LEG_HEAD], m[:, :N_TGT], m[:, VM_SPEED:], wpn[:, N_SLOTS], ref[:, N_SLOTS]], dim=-1)
                slots = torch.cat([obs[:, LEG_HEAD:LEGACY_BASE_DIM].reshape(-1, N_SLOTS, LEG_SLOT), wpn[:, :N_SLOTS], ref[:, :N_SLOTS]], dim=-1)
            ctx, bal_t = self.enc(head, slots)
            z, bal_k = self.task_moe(self.fuse(torch.cat([head, ctx], dim=-1)))
            self.balance = bal_t + bal_k
            return {"z": z}
        own = obs[:, :OWN_DIM]
        x = obs[:, OWN_DIM:OBS_DIM].reshape(-1, N_SLOTS, ENT_DIM)
        valid = x[..., E_VALID] > 0.5
        typ = x[..., E_TYPE:E_TYPE + N_TYPES].argmax(-1)                                       # [B,16]
        allp = F.linear(x, self.type_w.flatten(0, 1).to(x.dtype), self.type_b.flatten().to(x.dtype)).unflatten(-1, (N_TYPES, self.d_in))
        p = torch.gather(allp, 2, typ[:, :, None, None].expand(-1, -1, 1, self.d_in)).squeeze(2)
        E = self.l2(silu(self.l1(silu(p)))) + self.type_emb[typ].to(x.dtype)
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
        return self.gru(torch.cat([o, c], dim=-1), h)

    def step(self, obs, h):
        f = self.encode(obs)
        h2 = self.recur(f, h)
        return (h2, f.get("E")), h2

    def unroll(self, obs, h0, done_prev):
        """obs [T,B,obs_dim], h0 [B,H], done_prev [T,B] (1 = hidden reset before step t) -> (H [T,B,H], E [T*B,16,d] or None)."""
        T, B = obs.shape[:2]
        f = self.encode(obs.reshape(T * B, -1))
        per_t = {k: v.reshape(T, B, *v.shape[1:]) for k, v in f.items()}
        h = h0
        out = []
        for t in range(T):
            h = h * (1.0 - done_prev[t]).unsqueeze(-1).to(h.dtype)
            h = self.recur({k: v[t] for k, v in per_t.items()}, h)
            out.append(h)
        return torch.stack(out), f.get("E")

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
        base = torch.cat([h, et], dim=-1)
        W = self.head_w.to(base.dtype)
        n = self.hidden + self.d
        return (F.linear(base, W[:, :n]) + F.linear(prefix.to(base.dtype), W[:, n:] * self.prefix_mask.to(base.dtype)) + self.head_b.to(base.dtype))

    def _on(self, b):
        return not ((b == A_RADAR and not self.radar_head) or (b == A_COMMIT and not self.commit_head))

    def act(self, core, mask, deterministic=False):
        """core = (h, E) from step(); mask uint8 [B, MASK_DIM] -> (actions [B,11] long, log-prob [B])."""
        h, E = core
        B = h.shape[0]
        lt = masked_logp(self._tgt_logits(h, E), head_mask(A_TGT, mask, None))
        g = 0.0 if deterministic else -torch.log(-torch.log(torch.rand_like(lt).clamp(1e-9, 1 - 1e-7)))
        tgt = (lt + g).argmax(-1)
        acts = [tgt]
        logp = lt.gather(-1, tgt[:, None]).squeeze(-1)
        prefix = h.new_zeros(B, N_PREFIX)
        static = self._head_logits(h, E, tgt, prefix) if self.arch == "legacy" else None
        off = 0
        for b in range(1, NB):
            n = ACT_BINS[b]
            if self._on(b):
                lg = (static if static is not None else self._head_logits(h, E, tgt, prefix))[:, off:off + n]
                lp = masked_logp(lg, head_mask(b, mask, tgt))
                g = 0.0 if deterministic else -torch.log(-torch.log(torch.rand_like(lp).clamp(1e-9, 1 - 1e-7)))
                a = (lp + g).argmax(-1)
                logp = logp + lp.gather(-1, a[:, None]).squeeze(-1)
            else:
                a = torch.zeros(B, dtype=torch.long, device=h.device)
            if off < N_PREFIX:
                prefix = prefix + F.one_hot(off + a, N_PREFIX + 8)[:, :N_PREFIX].to(prefix.dtype)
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
        off = torch.tensor([0] + [sum(ACT_BINS[1:b]) for b in range(1, NB)], device=h.device)
        hot = F.one_hot((off[1:] + actions[:, 1:]).clamp(max=HEAD_BINS - 1), HEAD_BINS).sum(1)
        logits = self._head_logits(h, E, tgt, hot[:, :N_PREFIX].to(h.dtype))
        tables = [lt]
        o = 0
        for b in range(1, NB):
            n = ACT_BINS[b]
            if self._on(b):
                lp = masked_logp(logits[:, o:o + n], head_mask(b, mask, tgt))
                logp = logp + lp.gather(-1, actions[:, b:b + 1]).squeeze(-1)
                ent = ent - (lp.exp() * lp).sum(-1)
                tables.append(lp)
            else:
                tables.append(None)
            o += n
        return logp, ent, tables


def table_kl(ref, cur):
    """sum over heads of KL(ref || cur) from two evaluate() tables on the same actions / masks."""
    kl = 0.0
    for r, c in zip(ref, cur):
        if r is not None:
            kl = kl + (r.exp() * (r - c)).sum(-1)
    return kl


class Critic(nn.Module):
    """Asymmetric critic (training only): ownship observation + privileged truth state -> symlog(value)."""

    def __init__(self, own_dim, width=256):
        super().__init__()
        self.own_dim = own_dim
        self.net = nn.Sequential(nn.Linear(own_dim + PRIV_DIM, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs, priv):
        return self.net(torch.cat([obs[..., :self.own_dim], priv], dim=-1)).squeeze(-1)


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

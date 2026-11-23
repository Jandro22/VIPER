"""entity_attention.py - Set-attention entity encoder + GRU actor with an asymmetric (CTDE) critic.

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
OWN_DIM = 49
INTENT_DIM = 16
HEAD_DIM = OWN_DIM + INTENT_DIM          # 65
SLOTS = 16
SLOT_DIM = 14
PRIV_DIM = 16
ACT_BINS = (11, 11, 7, 5, 2, 5, 4)
N_LOGITS = sum(ACT_BINS)                 # 45


class EntityEncoder(nn.Module):
    """Shared per-entity MLP (14->64) + 2-head self-attention + ownship-queried 2-head pooling -> 128-d context.
    A learned null token is always attendable so a fully-masked battlefield never produces NaNs."""

    def __init__(self, d=64, heads=2, ctx=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(SLOT_DIM, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.query = nn.Linear(HEAD_DIM, d)
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear(d, ctx), nn.SiLU())

    def forward(self, head, slots):
        # head [B,60]  slots [B,16,14]
        valid = slots[..., 0] > 0.5                                   # [B,16]
        e = self.mlp(slots) * valid.unsqueeze(-1)                     # padded slots -> 0
        B = e.shape[0]
        tok = torch.cat([self.null.expand(B, -1, -1), e], dim=1)      # [B,17,d]
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=e.device), ~valid], dim=1)   # True = ignore
        a, _ = self.self_attn(tok, tok, tok, key_padding_mask=pad, need_weights=False)
        tok = self.ln1(tok + a)
        q = self.query(head).unsqueeze(1)
        p, _ = self.pool(q, tok, tok, key_padding_mask=pad, need_weights=False)
        return self.out(p.squeeze(1))


class ViperNet(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.enc = EntityEncoder()
        self.fuse = nn.Sequential(nn.Linear(HEAD_DIM + 128, 256), nn.LayerNorm(256), nn.SiLU(),
                                  nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU())
        self.gru = nn.GRUCell(256, hidden)
        # PPO/BC updates use cuDNN's fused sequence kernel. Share the exact
        # GRUCell parameters so one-step inference/export remains unchanged.
        self.gru_seq = nn.GRU(256, hidden)
        self.gru_seq.weight_ih_l0 = self.gru.weight_ih
        self.gru_seq.weight_hh_l0 = self.gru.weight_hh
        self.gru_seq.bias_ih_l0 = self.gru.bias_ih
        self.gru_seq.bias_hh_l0 = self.gru.bias_hh
        self.gru_seq._init_flat_weights()
        self.actor = nn.Linear(hidden, N_LOGITS)
        self.priv = nn.Sequential(nn.Linear(PRIV_DIM, 128), nn.SiLU())
        self.critic = nn.Sequential(nn.Linear(hidden + 128, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    # ---- pieces ----
    def features(self, obs):
        head = obs[..., :HEAD_DIM]
        slots = obs[..., HEAD_DIM:].reshape(*obs.shape[:-1], SLOTS, SLOT_DIM)
        lead = obs.shape[:-1]
        flat_h = head.reshape(-1, HEAD_DIM)
        flat_s = slots.reshape(-1, SLOTS, SLOT_DIM)
        ctx = self.enc(flat_h, flat_s)
        z = self.fuse(torch.cat([flat_h, ctx], dim=-1))
        return z.reshape(*lead, -1)

    def step(self, obs, h):
        """One decision step. obs [B,289], h [B,128] -> logits [B,45], h'."""
        z = self.features(obs)
        h2 = self.gru(z, h)
        return self.actor(h2), h2

    def value(self, h, priv=None):
        if priv is None:
            priv = h.new_zeros(h.shape[0], PRIV_DIM)
        return self.critic(torch.cat([h, self.priv(priv)], dim=-1)).squeeze(-1)

    def unroll(self, obs, h0, done_prev, priv=None):
        """obs [T,B,289]; h0 [B,128]; done_prev [T,B] = 1 if the episode ended at t-1 (reset h before step t).
        Returns logits [T,B,45], values [T,B], h_T."""
        T, B = obs.shape[:2]
        z = self.features(obs)                                   # batched encoder over T*B
        # Split each environment at episode resets, then pack the variable
        # contiguous runs into one fused cuDNN GRU call. This preserves exact
        # reset semantics without a Python GRUCell call at every time step.
        reset_np = done_prev.detach().to("cpu").bool().numpy()
        segments = []
        for b in range(B):
            start = 0
            for t in np.flatnonzero(reset_np[:, b]):
                t = int(t)
                if t > start:
                    segments.append((b, start, t))
                start = t
            if start < T:
                segments.append((b, start, T))
        seqs = [z[s:e, b] for b, s, e in segments]
        h_init = torch.stack([
            h0[b] * (0.0 if (s > 0 or reset_np[0, b]) else 1.0)
            for b, s, _ in segments
        ], dim=0).to(z.dtype).unsqueeze(0)
        packed = pack_sequence(seqs, enforce_sorted=False)
        packed_out, h_last = self.gru_seq(packed, h_init)
        packed_H, _ = pad_packed_sequence(packed_out)
        H = z.new_zeros(T, B, self.hidden)
        h_T = z.new_zeros(B, self.hidden)
        for i, (b, s, e) in enumerate(segments):
            H[s:e, b] = packed_H[:e - s, i]
            if e == T:
                h_T[b] = h_last[0, i]
        logits = self.actor(H)
        v = self.critic(torch.cat([H, self.priv(priv if priv is not None else H.new_zeros(T, B, PRIV_DIM))], dim=-1)).squeeze(-1)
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


def sample_actions(logits, deterministic=False):
    acts, logp, ent = [], 0.0, 0.0
    for l in split_logits(logits):
        lp = F.log_softmax(l.float(), dim=-1)
        a = lp.argmax(-1) if deterministic else torch.multinomial(lp.exp().reshape(-1, l.shape[-1]), 1).reshape(lp.shape[:-1])
        acts.append(a)
        logp = logp + lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        ent = ent - (lp.exp() * lp).sum(-1)
    return torch.stack(acts, dim=-1), logp, ent


def evaluate_actions(logits, actions):
    logp, ent = 0.0, 0.0
    for i, l in enumerate(split_logits(logits)):
        lp = F.log_softmax(l.float(), dim=-1)
        logp = logp + lp.gather(-1, actions[..., i].long().unsqueeze(-1)).squeeze(-1)
        ent = ent - (lp.exp() * lp).sum(-1)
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

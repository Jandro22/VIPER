"""league.py - Prioritized Fictitious Self-Play league held in system RAM (max 64 checkpoints).

Red forces in combat episodes are chosen per env as:
   50%  the current policy (self-play, pushes the frontier)
   30%  a historical checkpoint, sampled with weight ~ how often the current policy LOSES to it (anti-forgetting)
   20%  a frozen scripted exploiter profile (1 = BVR sniper, 2 = defensive evader, 3 = aggressive WVR)
Weights live on CPU (about 1.4 MB per checkpoint); at most a handful of opponent nets are resident on the GPU.
"""
import copy
from collections import OrderedDict

import numpy as np
import torch

from models.entity_attention import ViperNet, sample_actions, OBS_DIM


class League:
    def __init__(self, max_size=64):
        self.max_size = max_size
        self.states = []          # CPU state_dicts
        self.tags = []
        self.wins = []            # EMA of the learner's win rate against each entry
        self.games = []

    def add(self, net, tag):
        sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if len(self.states) >= self.max_size:        # evict the entry the learner beats most reliably
            i = int(np.argmax([w if g > 5 else -1 for w, g in zip(self.wins, self.games)]))
            for lst in (self.states, self.tags, self.wins, self.games):
                lst.pop(i)
        self.states.append(sd); self.tags.append(tag); self.wins.append(0.5); self.games.append(0)

    def record(self, idx, learner_won):
        if idx >= len(self.states):
            return
        self.wins[idx] += 0.05 * (float(learner_won) - self.wins[idx])
        self.games[idx] += 1

    def weights(self):
        w = np.array([(1.0 - x) + 0.1 for x in self.wins], dtype=np.float64)   # prioritise opponents we lose to
        return w / w.sum()

    def __len__(self):
        return len(self.states)

    def ram_mb(self):
        return sum(v.numel() * v.element_size() for sd in self.states for v in sd.values()) / 1e6


class LeagueDriver:
    """Drives externally-controlled red jets for a ViperVecEnv from the current net / league / scripted profiles."""

    def __init__(self, env, net, league, dev, rng, p_current=0.5, p_hist=0.3, max_resident=6):
        self.env, self.net, self.league, self.dev, self.rng = env, net, league, dev, rng
        self.p_current, self.p_hist = p_current, p_hist
        E = env.num_envs
        self.kind = np.zeros(E, np.int64)       # 0 current, 1 historical, 2 exploiter
        self.ref = np.zeros(E, np.int64)        # league index or exploiter profile (1..3)
        self.h = torch.zeros(E, 4, net.hidden, device=dev)
        self.resident = OrderedDict()
        self.max_resident = max_resident
        self.counts = np.zeros(3, np.int64)

    def rotate(self):
        """Contiguous env slices: p_current -> current policy, p_hist -> ONE sampled historical checkpoint,
        rest -> scripted exploiter profiles (1 sniper, 2 evader, 3 aggressive; one sub-slice each).
        Called every few iterations, so each step needs at most 2 batched GPU forwards."""
        E = self.env.num_envs
        n_cur = int(self.p_current * E)
        n_hist = int(self.p_hist * E) if len(self.league) else 0
        self.kind[:] = 2
        self.kind[:n_cur] = 0
        self.kind[n_cur:n_cur + n_hist] = 1
        if n_hist:
            self.ref[n_cur:n_cur + n_hist] = self.rng.choice(len(self.league), p=self.league.weights())
        rest = np.arange(n_cur + n_hist, E)
        self.ref[rest] = 1 + (np.arange(len(rest)) * 3) // max(1, len(rest))
        self.counts = np.bincount(self.kind, minlength=3)
        mask = (self.kind < 2).astype(np.uint8)
        prof = np.where(self.kind == 2, self.ref, 0).astype(np.uint8)
        self.env.set_red_envs(mask, prof)

    assign = rotate

    def _opp_net(self, idx):
        if idx in self.resident:
            self.resident.move_to_end(idx)
            return self.resident[idx]
        n = ViperNet().to(self.dev)
        n.load_state_dict(self.league.states[idx])
        n.eval()
        self.resident[idx] = n
        while len(self.resident) > self.max_resident:
            self.resident.popitem(last=False)
        return n

    @torch.no_grad()
    def act(self):
        obs, valid = self.env.red_obs()
        E = self.env.num_envs
        acts = np.zeros((E, 4, 7), np.int32)
        for kind, ref in [(0, None)] + [(1, int(r)) for r in np.unique(self.ref[self.kind == 1])]:
            sel = np.nonzero((self.kind == kind) & ((self.ref == ref) if kind == 1 else True))[0]
            sel = sel[valid[sel].any(1)] if len(sel) else sel
            if len(sel) == 0:
                continue
            net = self.net if kind == 0 else self._opp_net(ref)
            o = torch.from_numpy(obs[sel].reshape(-1, OBS_DIM)).to(self.dev)
            hs = self.h[torch.from_numpy(sel).to(self.dev)].reshape(-1, net.hidden)
            with torch.autocast(device_type=self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                logits, hn = net.step(o, hs)
                a, _, _ = sample_actions(logits)
            self.h[torch.from_numpy(sel).to(self.dev)] = hn.float().reshape(len(sel), 4, -1)
            acts[sel] = a.reshape(len(sel), 4, 7).cpu().numpy()
        self.env.set_red_actions(acts)

    def on_done(self, done_mask, learner_won):
        idx = np.nonzero(done_mask)[0]
        if len(idx) == 0:
            return
        self.h[torch.from_numpy(idx).to(self.dev)] = 0.0
        for i in idx:
            if self.kind[i] == 1:
                self.league.record(int(self.ref[i]), learner_won[i])

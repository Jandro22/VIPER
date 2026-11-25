"""Prioritized Level Replay over deterministic simulator episode seeds."""
import numpy as np


class PrioritizedLevelReplay:
    def __init__(self, capacity=8192, fresh_fraction=0.4, seed=0, solved_retest_fraction=0.1):
        self.capacity = max(128, int(capacity))
        self.fresh_fraction = float(np.clip(fresh_fraction, 0.05, 0.95))
        self.solved_retest_fraction = float(np.clip(solved_retest_fraction, 0.0, 0.5))
        self.rng = np.random.default_rng(seed)
        self.seeds = np.zeros(self.capacity, dtype=np.uint32)
        self.levels = np.zeros(self.capacity, dtype=np.uint8)
        self.success = np.zeros(self.capacity, dtype=np.float32)
        self.visits = np.zeros(self.capacity, dtype=np.uint32)
        self.regret = np.zeros(self.capacity, dtype=np.float32)   # EMA of the regret proxy (value loss + positive return gap)
        self.epoch = np.zeros(self.capacity, dtype=np.uint16)     # dr epoch in which a slot was last (re)scored
        self.dr_epoch = 0
        self.stale_weight = 0.15
        self.size = 0
        self.cursor = 0
        self.lookup = {}

    def observe(self, seed, level, succeeded, regret=None):
        seed = int(seed) & 0x00FFFFFF
        level = int(np.clip(level, 0, 10))
        if seed == 0:
            return
        key = (seed, level)
        slot = self.lookup.get(key)
        if slot is None:
            slot = self.cursor
            old = (int(self.seeds[slot]), int(self.levels[slot]))
            if self.size == self.capacity:
                self.lookup.pop(old, None)
            else:
                self.size += 1
            self.seeds[slot] = seed
            self.levels[slot] = level
            self.success[slot] = 0.0
            self.visits[slot] = 0
            self.epoch[slot] = self.dr_epoch
            self.lookup[key] = slot
            self.cursor = (self.cursor + 1) % self.capacity
        if self.epoch[slot] != self.dr_epoch:          # scored under an older dr_scale: restart its statistics at the new frontier
            self.success[slot] = 0.0; self.visits[slot] = 0; self.epoch[slot] = self.dr_epoch
        n = int(self.visits[slot])
        self.success[slot] = (self.success[slot] * n + float(bool(succeeded))) / (n + 1)
        self.visits[slot] = n + 1
        if regret is not None and np.isfinite(regret):
            self.regret[slot] = float(regret) if n == 0 else 0.7 * self.regret[slot] + 0.3 * float(regret)

    def sample(self, n, active_level, max_level=10):
        n = int(n)
        levels = np.full(n, int(np.clip(active_level, 0, max_level)), dtype=np.int32)
        seeds = self.rng.integers(1, 0x01000000, size=n, dtype=np.uint32)
        if self.size < 32:
            return seeds, levels

        replay_n = int(round(n * (1.0 - self.fresh_fraction)))
        slots = np.arange(self.size)
        visits = self.visits[slots].astype(np.float64)
        rate = self.success[slots].astype(np.float64)
        frontier = np.exp(-0.5 * ((rate - 0.5) / 0.22) ** 2)
        novelty = 1.0 / np.sqrt(visits + 1.0)
        rg = self.regret[slots].astype(np.float64)
        if rg.max() > 0:                                           # regret proxy available: rank-prioritised, success frontier as a tie-break
            rank = np.empty(len(rg)); rank[np.argsort(-rg)] = np.arange(1, len(rg) + 1)
            weights = 0.05 + (1.0 / rank) ** 0.5 + 0.25 * frontier + 0.25 * novelty
        else:
            weights = 0.1 + frontier + 0.25 * novelty
        age = (self.dr_epoch - self.epoch[slots].astype(np.int64)).clip(0, 20)
        weights = weights * np.power(self.stale_weight, age)                  # seeds scored at an older (easier) dr_scale fade out
        solved = (rate > 0.85) & (age == 0)
        pick_n = int(round(replay_n * (1.0 - self.solved_retest_fraction)))
        if pick_n:
            chosen = self.rng.choice(slots, size=pick_n, replace=True, p=weights / weights.sum())
            self._write(seeds, levels, chosen, 0)
        solved_n = replay_n - pick_n
        if solved_n and solved.any():
            solved_slots = slots[solved]
            chosen = self.rng.choice(solved_slots, size=solved_n, replace=True)
            self._write(seeds, levels, chosen, pick_n)
        elif solved_n:
            chosen = self.rng.choice(slots, size=solved_n, replace=True, p=weights / weights.sum())
            self._write(seeds, levels, chosen, pick_n)
        return seeds, levels

    def decay_for_new_dr(self, stale_weight=None):
        """call when dr_scale advances: everything recorded so far becomes 'stale' (weight x stale_weight per dr epoch, never retested as solved)
        so replay concentrates on the new frontier instead of re-serving easy flat seeds forever"""
        if stale_weight is not None: self.stale_weight = float(stale_weight)
        self.dr_epoch += 1

    def _write(self, seeds, levels, chosen, start):
        end = start + len(chosen)
        seeds[start:end] = self.seeds[chosen]
        levels[start:end] = self.levels[chosen]

    def state_dict(self):
        return {"capacity": self.capacity, "fresh_fraction": self.fresh_fraction,
                "solved_retest_fraction": self.solved_retest_fraction, "seeds": self.seeds.copy(),
                "levels": self.levels.copy(), "success": self.success.copy(), "visits": self.visits.copy(), "regret": self.regret.copy(),
                "size": self.size, "cursor": self.cursor, "epoch": self.epoch.copy(), "dr_epoch": self.dr_epoch, "stale_weight": self.stale_weight}

    def load_state_dict(self, state):
        if int(state.get("capacity", self.capacity)) != self.capacity:
            raise ValueError("PLR checkpoint capacity does not match the configured capacity")
        for name, dtype in (("seeds", np.uint32), ("levels", np.uint8),
                            ("success", np.float32), ("visits", np.uint32)):
            value = np.asarray(state[name], dtype=dtype)
            if value.shape != (self.capacity,):
                raise ValueError(f"invalid PLR {name} shape")
            getattr(self, name)[:] = value
        if "regret" in state:
            self.regret[:] = np.asarray(state["regret"], dtype=np.float32)
        if "epoch" in state:
            self.epoch[:] = np.asarray(state["epoch"], dtype=np.uint16); self.dr_epoch = int(state.get("dr_epoch", 0)); self.stale_weight = float(state.get("stale_weight", 0.15))
        self.size = int(np.clip(state["size"], 0, self.capacity))
        self.cursor = int(state["cursor"]) % self.capacity
        self.lookup.clear()
        for i in range(self.size):
            if self.seeds[i]: self.lookup[(int(self.seeds[i]), int(self.levels[i]))] = i
        return self

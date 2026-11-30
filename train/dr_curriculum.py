"""dr_curriculum.py - smooth progressive domain-randomisation (dr_scale) auto-curriculum shared by train_gpu_ppo.py and train_gate.py.

dr_scale ramps from --dr-start to --dr-end in --dr-step increments. A step happens when the rolling success rate over the last
--dr-window finished episodes exceeds --dr-thresh and at least --dr-cooldown iterations passed since the previous step. After a step
the window restarts (it only measures the NEW frontier) and PLR is told to deprioritise seeds recorded at the old dr_scale.
Pure python / numpy: importable without the simulator DLLs."""
from collections import deque


def add_args(ap):
    g = ap.add_argument_group("dr_scale auto-curriculum (disabled unless --dr-start is given)")
    g.add_argument("--dr-start", type=float, default=None, help="initial dr_scale; giving it enables the curriculum")
    g.add_argument("--dr-end", type=float, default=1.0)
    g.add_argument("--dr-step", type=float, default=0.1)
    g.add_argument("--dr-thresh", type=float, default=0.70, help="rolling success rate required to advance")
    g.add_argument("--dr-window", type=int, default=2000, help="episodes in the rolling success window")
    g.add_argument("--dr-cooldown", type=int, default=20, help="minimum iterations between two steps")
    return g


class DrCurriculum:
    def __init__(self, start=0.0, end=1.0, step=0.1, thresh=0.70, window=2000, cooldown=20):
        if step <= 0: raise ValueError("dr step must be positive")
        if not (0.0 <= start <= end <= 1.0): raise ValueError("need 0 <= dr_start <= dr_end <= 1")
        self.scale, self.end, self.step = float(start), float(end), float(step)
        self.thresh, self.window, self.cooldown = float(thresh), int(window), int(cooldown)
        self._buf = deque()          # (episodes, successes) increments inside the rolling window
        self._eps = self._succ = 0
        self._last_adv_it = 0
        self._prev_cum = None
        self.history = [(0, self.scale)]

    @classmethod
    def from_args(cls, a):
        if a.dr_start is None: return None
        return cls(a.dr_start, a.dr_end, a.dr_step, a.dr_thresh, a.dr_window, a.dr_cooldown)

    # ---- bookkeeping ----
    def observe(self, d_episodes, d_successes):
        """add the episodes / successes that finished since the last call"""
        d_episodes, d_successes = int(d_episodes), int(d_successes)
        if d_episodes <= 0: return
        self._buf.append((d_episodes, d_successes)); self._eps += d_episodes; self._succ += d_successes
        while self._buf and self._eps - self._buf[0][0] >= self.window:       # keep >= window episodes, drop the oldest increments
            e, s = self._buf.popleft(); self._eps -= e; self._succ -= s

    def observe_cumulative(self, episodes, successes):
        """same, from the simulator's cumulative (episodes, successes) counters"""
        if self._prev_cum is None: self._prev_cum = (episodes, successes); return
        self.observe(episodes - self._prev_cum[0], successes - self._prev_cum[1]); self._prev_cum = (episodes, successes)

    @property
    def rate(self):
        return self._succ / max(1, self._eps)

    @property
    def episodes(self):
        return self._eps

    def maybe_advance(self, it):
        """returns the new dr_scale when a step was taken, else None"""
        if self.scale >= self.end - 1e-9 or self._eps < self.window or it - self._last_adv_it < self.cooldown: return None
        if self.rate <= self.thresh: return None
        self.scale = min(self.end, round(self.scale + self.step, 6))
        self._last_adv_it = it; self._buf.clear(); self._eps = self._succ = 0
        self.history.append((it, self.scale))
        return self.scale

    def state_dict(self):
        return {"scale": self.scale, "last_adv_it": self._last_adv_it, "history": list(self.history),
                "window": [tuple(x) for x in self._buf]}

    def load_state_dict(self, st):
        self.scale = float(st["scale"]); self._last_adv_it = int(st["last_adv_it"]); self.history = [tuple(h) for h in st["history"]]
        self._buf = deque((int(e), int(s)) for e, s in st.get("window", ()))
        self._eps = sum(e for e, _ in self._buf); self._succ = sum(s for _, s in self._buf)
        self._prev_cum = None                                       # a new simulator counts from zero again


class MissionDrCurriculum:
    """Amendment 6: one DrCurriculum per --mix block, so each mission's dr_scale rises only once THAT mission is doing well
    (a hard mission no longer holds the others back, and an easy one no longer drags a hard one into full randomisation).
    Results come from the env's per-env episode info (count, ..., won), so it needs no extra simulator counters."""

    def __init__(self, blocks, start=0.0, end=1.0, step=0.1, thresh=0.85, window=400, cooldown=20):
        """blocks: [(name, level, first env, one past the last), ...] as GpuVecEnv.blocks"""
        self.blocks = list(blocks)
        self.cur = [DrCurriculum(start, end, step, thresh, window, cooldown) for _ in self.blocks]
        self._seen = None

    @classmethod
    def from_args(cls, a, blocks):
        if not getattr(a, "dr_per_mission", 0):
            return None
        return cls(blocks, a.dr_start if a.dr_start is not None else 0.0, a.dr_end, a.dr_step, a.dr_thresh, a.dr_window, a.dr_cooldown)

    def scales(self):
        return {b[0]: c.scale for b, c in zip(self.blocks, self.cur)}

    def state_dict(self):
        return {b[0]: c.state_dict() for b, c in zip(self.blocks, self.cur)}

    def load_state_dict(self, st):
        names = [b[0] for b in self.blocks]
        if sorted(st) != sorted(names):
            raise ValueError(f"curriculum state is for the blocks {sorted(st)}, this run has {sorted(names)}")
        for name, c in zip(names, self.cur):
            c.load_state_dict(st[name])
        self._seen = None                                           # episode counts start again in a new simulator

    def observe(self, episode_info):
        """episode_info: [N, >=4] array, column 0 = finished episodes, column 3 = whether the latest one was won"""
        counts = episode_info[:, 0]
        if self._seen is None:
            self._seen = counts.copy()
            return
        for (name, _, lo, hi), c in zip(self.blocks, self.cur):
            done = counts[lo:hi] != self._seen[lo:hi]
            if done.any():
                c.observe(int(done.sum()), int((episode_info[lo:hi, 3][done] > 0).sum()))
        self._seen = counts.copy()

    def maybe_advance(self, it):
        """[(name, first env, count, new scale), ...] for the missions that stepped up"""
        out = []
        for (name, _, lo, hi), c in zip(self.blocks, self.cur):
            nd = c.maybe_advance(it)
            if nd is not None:
                out.append((name, lo, hi - lo, nd))
        return out

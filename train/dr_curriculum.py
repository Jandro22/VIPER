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
        return {"scale": self.scale, "last_adv_it": self._last_adv_it, "history": list(self.history)}

    def load_state_dict(self, st):
        self.scale = float(st["scale"]); self._last_adv_it = int(st["last_adv_it"]); self.history = [tuple(h) for h in st["history"]]

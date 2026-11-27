"""fresh_eval.py - first-episode evaluation on a dedicated GPU env with a fixed seed set (common random numbers).

Each of the n envs contributes exactly its FIRST finished episode after being restarted on its own fixed seed, so short
episodes are not over-represented and every arm sees the same worlds.  Metrics are read from the simulator at the moment an
env's first episode ends.  Used to gate the curriculum during training and by the evaluation harness (eval_matrix.py)."""
import numpy as np
import torch

from iface import LEVELS, N_METRICS, METRIC_NAMES, A_DAZ
from fast import Recorded, no_cache_autocast


class FreshEval:
    def __init__(self, scenario, n=512, seed=424242, obs_mode="v2", hz=5, frame=1, level=None, crank=False, copies=1, mix=None):
        """copies > 1: the same n seeds side by side `copies` times in one simulator, one block per policy (policy_actor).
        mix: a list of scenarios flown together, n // len(mix) envs each at its protocol level (rates per block: run_blocks)."""
        from gpu_env import GpuVecEnv
        self.level = LEVELS[scenario] if level is None else int(level)
        if mix:
            n = (n // len(mix)) * len(mix)
        self.env = GpuVecEnv(n * copies, scenario, self.level, seed=seed, obs_mode=obs_mode, hz=hz, frame=frame,
                             mix=[(s, 1.0, LEVELS[s]) for s in mix] if mix else None)
        self.n, self.hz, self.scenario, self.mix = n * copies, hz, scenario, mix
        self.seeds = np.tile(((np.arange(n, dtype=np.uint64) * 7919 + seed) % 0x00FFFFFF + 1).astype(np.uint32), copies)
        self.levels = np.full(self.n, self.level, np.int32)
        if mix:
            for _, level, lo, hi in self.env.blocks:
                self.levels[lo:hi] = level
        self._actor = None                                       # recorded policy step of the last network evaluated

    def restart(self, dr):
        env = self.env
        if not self.mix:
            env.set_curriculum(self.level)
        env.set_episode_samples(self.seeds, self.levels)
        env.set_dr_scale(float(dr), reset=True)

    @torch.no_grad()
    def run(self, act_fn, dr, max_seconds=620.0, check_every=25, collect=True):
        """act_fn(env, done_prev) fills env.act.  Returns a dict: win (bool [n]), done, metrics [n, N_METRICS], dither [n]
        (d_az sign flips per second) and the pass-through scenario name."""
        env = self.env
        dev = env.obs.device
        self.restart(dr)
        base = env.log_tensor().clone()
        done = torch.zeros(self.n, dtype=torch.bool, device=dev)
        win = torch.zeros_like(done)
        metrics = torch.zeros(self.n, N_METRICS, device=dev)
        prev_sign = torch.zeros(self.n, device=dev)
        flips = torch.zeros(self.n, device=dev)
        alive_steps = torch.zeros(self.n, device=dev)
        done_prev = torch.ones(self.n, device=dev)
        max_steps = int(max_seconds * self.hz)
        for step in range(max_steps):
            act_fn(env, done_prev)
            sign = torch.sign((env.act[:, A_DAZ] - 6).float())
            flips += ((sign * prev_sign) < 0).float() * (~done)
            prev_sign = torch.where(sign != 0, sign, prev_sign)
            alive_steps += (~done).float()
            env.step()
            cur = env.log_tensor()
            fin = (cur[:, 0] > base[:, 0]) & ~done
            win |= fin & (cur[:, 1] > base[:, 1])
            if collect:
                metrics = torch.where(fin.unsqueeze(-1), env.metrics(), metrics)
            done |= fin
            done_prev = ((env.term | env.trunc) > 0).float()
            if step % check_every == check_every - 1 and bool(done.all()):
                break
        dither = flips / (alive_steps / self.hz).clamp_min(1.0)
        return {"win": win.cpu().numpy(), "done": done.cpu().numpy(), "metrics": metrics.cpu().numpy(), "dither": dither.cpu().numpy(),
                "scenario": self.scenario, "metric_names": METRIC_NAMES}

    def policy_actor(self, net, deterministic=True, record=True):
        """act_fn for a ViperPolicy, or for a list of them flying one equal block of the envs each (greedy by default); the
        network steps are recorded once and replayed.  record=False when the caller reads a network's internals after each
        step (the attention probe)."""
        nets = list(net) if isinstance(net, (list, tuple)) else [net]
        key = tuple((id(x), x.radar_head, x.commit_head, getattr(x, "knockout_head", None)) for x in nets) + (deterministic, record)
        if self._actor is None or self._actor[0] != key:
            env, dev = self.env, self.env.obs.device
            block = self.n // len(nets)
            assert block * len(nets) == self.n, "the envs must split evenly over the policies"
            prev = torch.zeros(self.n, device=dev)
            states, steps = [], []
            for i, one in enumerate(nets):
                lo, hi = i * block, (i + 1) * block
                h = one.initial_state(block, dev)

                def work(one=one, lo=lo, hi=hi, h=h):
                    with torch.no_grad(), no_cache_autocast():
                        core, hn = one.step(env.obs[lo:hi], h * (1.0 - prev[lo:hi]).unsqueeze(-1))
                        a, _ = one.act(core, env.mask[lo:hi], deterministic=deterministic)
                        h.copy_(hn.float()); env.act[lo:hi].copy_(a.int())
                    one.balance = None
                states.append(h)
                steps.append(Recorded(work, state=[h], enabled=record and getattr(one, "knockout_head", None) is None))
            self._actor = (key, nets, steps, states, prev)
        _, _, steps, states, prev = self._actor
        for h in states:
            h.zero_()

        def act(env, done_prev):
            prev.copy_(done_prev)
            for step in steps:
                step()
        return act

    def run_blocks(self, net, dr, max_seconds=620.0):
        """success rate of each scenario of a mix, all flown in one pass."""
        r = self.run(self.policy_actor(net), dr, max_seconds=max_seconds, collect=False)
        return {name: float(r["win"][lo:hi].mean()) for name, _, lo, hi in self.env.blocks}

    def run_net(self, net, dr, max_seconds=620.0):
        r = self.run(self.policy_actor(net), dr, max_seconds=max_seconds, collect=False)
        return int(r["win"].sum()), int(r["done"].sum()), self.n


def scripted_actor(env, done_prev):
    env.act.copy_(env.teacher_actions())


def random_actor_factory(seed=0):
    """uniform over the LEGAL actions, autoregressive order (the random-masked floor)."""
    from models.entity_attention import head_mask
    from iface import ACT_BINS, NB
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def act(env, done_prev):
        mask = env.mask
        tgt = None
        for b in range(NB):
            legal = head_mask(b, mask, tgt).float() if b < NB - 2 else None
            if legal is None:
                env.act[:, b] = 0
                continue
            a = torch.multinomial(legal.clamp_min(0) + 1e-9, 1, generator=gen).squeeze(-1)
            if b == 0:
                tgt = a
            env.act[:, b] = a.int()
    return act

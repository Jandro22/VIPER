"""fresh_eval.py - first-episode evaluation on a dedicated GPU env with a fixed seed set (common random numbers).

Each of the n envs contributes exactly its FIRST finished episode after being restarted on its own fixed seed, so short
episodes are not over-represented and every arm sees the same worlds.  Metrics are read from the simulator at the moment an
env's first episode ends.  Used to gate the curriculum during training and by the evaluation harness (eval_matrix.py)."""
import numpy as np
import torch

from iface import LEVELS, N_METRICS, METRIC_NAMES, A_DAZ


class FreshEval:
    def __init__(self, scenario, n=512, seed=424242, obs_mode="v2", hz=5, frame=1, level=None, crank=False):
        from gpu_env import GpuVecEnv
        self.level = LEVELS[scenario] if level is None else int(level)
        self.env = GpuVecEnv(n, scenario, self.level, seed=seed, obs_mode=obs_mode, hz=hz, frame=frame)
        self.n, self.hz, self.scenario = n, hz, scenario
        self.seeds = ((np.arange(n, dtype=np.uint64) * 7919 + seed) % 0x00FFFFFF + 1).astype(np.uint32)

    def restart(self, dr):
        env = self.env
        env.set_curriculum(self.level)
        env.set_episode_samples(self.seeds, np.full(self.n, self.level, np.int32))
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

    def policy_actor(self, net, deterministic=True):
        """act_fn for a ViperPolicy (greedy by default)."""
        state = {"h": net.initial_state(self.n, self.env.obs.device)}

        def act(env, done_prev):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = state["h"] * (1.0 - done_prev).unsqueeze(-1)
                core, hn = net.step(env.obs, h)
                a, _ = net.act(core, env.mask, deterministic=deterministic)
            state["h"] = hn.float()
            env.act.copy_(a.int())
        return act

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

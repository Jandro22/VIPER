"""fresh_eval.py - fast fresh-seed greedy evaluation on a small dedicated GPU env, used to GATE curriculum decisions.

Training rollouts are a biased success estimate: PLR replays a pool of seeds the policy has seen many times, actions are sampled, and the
rolling window mixes dr_scales. The dr_scale auto-curriculum and the best-checkpoint saver therefore read this evaluation instead:
`n` envs run in parallel on their own RNG stream (never touched by PLR), each contributes exactly its FIRST finished episode (no bias towards
short episodes), actions are greedy, the world is the current (level, dr_scale). Episodes still running at `max_steps` count as failures.
Cost: ~max_steps env+policy steps at batch n (a few seconds for n = 256)."""
import ctypes

import torch


class FreshEval:
    def __init__(self, scenario, n=256, seed=424242):
        from gpu_env import GpuVecEnv
        self.env = GpuVecEnv(n, scenario, 0, seed=seed)
        self.n = n

    @torch.no_grad()
    def run(self, init_state, act_fn, reset_fn, level, dr, max_steps=1800, min_done=0.9):
        """act_fn(obs, state) -> (int32 actions [n,7], state); reset_fn(state, done_float[n,1]) -> state. Returns (wins, finished, n)."""
        from gpu_env import _lib
        env = self.env
        env.set_curriculum(int(level)); env.set_dr_scale(float(dr), reset=True)
        state = init_state(self.n)
        lg = lambda: (_lib().viper_cuda_env_log(env.envs.data_ptr(), env.n, env._log.data_ptr(), ctypes.c_void_p(env.stream)), env._log)[1]
        base = lg().clone()                                        # cumulative per-env counters: score only episodes finished after this reset
        done = torch.zeros(self.n, dtype=torch.bool, device=env.obs.device); win = torch.zeros_like(done)
        for step in range(max_steps):
            act, state = act_fn(env.obs, state)
            env.act.copy_(act); env.step()
            cur = lg()
            fin = (cur[:, 0] - base[:, 0] >= 1) & ~done
            win |= fin & (cur[:, 1] - base[:, 1] >= 1); done |= fin
            state = reset_fn(state, ((env.term | env.trunc) > 0).float().unsqueeze(-1))
            if step % 50 == 49 and float(done.float().mean()) >= min_done: break
        # leave the env at a clean state for the next evaluation (episodes counters keep growing; first-episode protocol re-arms on reset)
        return int(win.sum()), int(done.sum()), self.n

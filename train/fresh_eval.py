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


    # ---- fast path: the whole evaluation step (policy + env step + first-episode bookkeeping) in ONE CUDA graph -------------------
    def run_net(self, net, level, dr, max_steps=3100, min_done=0.97, check_every=100):
        """Greedy first-episode evaluation of a ViperNet. Same semantics as run(), but each decision step is a single CUDA-graph replay
        (no Python/launch overhead per step): ~1800 steps take about 1-2 s instead of 10-13 s. Weights are read in place, so the graph keeps
        seeing the latest policy; level/dr_scale are device-side env fields set before the replay loop."""
        from gpu_env import _lib
        from models.entity_attention import sample_actions
        env = self.env; dev = env.obs.device
        if getattr(self, "_g", None) is None or self._g_net is not net:
            n = self.n
            self._h = net.initial_state(n, dev); self._done = torch.zeros(n, dtype=torch.bool, device=dev); self._win = torch.zeros_like(self._done)
            self._base = torch.zeros(n, 4, dtype=torch.int32, device=dev)

            def log_kernel():
                _lib().viper_cuda_env_log(env.envs.data_ptr(), env.n, env._log.data_ptr(), ctypes.c_void_p(env.stream))

            def step():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, h2 = net.step(env.obs, self._h)
                env.act.copy_(sample_actions(lg, True)[0].int()); env.step(); log_kernel()
                cur = env._log
                fin = (cur[:, 0] - self._base[:, 0] >= 1) & ~self._done
                self._win |= fin & (cur[:, 1] - self._base[:, 1] >= 1); self._done |= fin
                self._h.copy_(h2 * (1.0 - ((env.term | env.trunc) > 0).float().unsqueeze(-1)))
            self._log_kernel = log_kernel
            side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3): step()
            torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): step()
            self._g, self._g_net = g, net
        env.set_curriculum(int(level)); env.set_dr_scale(float(dr), reset=True)
        self._h.zero_(); self._done.zero_(); self._win.zero_()
        self._log_kernel(); self._base.copy_(env._log)
        for step_i in range(max_steps):
            self._g.replay()
            if step_i % check_every == check_every - 1 and float(self._done.float().mean()) >= min_done: break
        return int(self._win.sum()), int(self._done.sum()), self.n

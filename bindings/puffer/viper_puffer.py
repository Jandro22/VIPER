"""viper_puffer.py - Python side of the zero-copy libviper binding.

ViperVecEnv  : self-contained vectorised env over the C extension (numpy only). One call steps all envs
               on a persistent C thread pool with the GIL released. Supports split batches for async
               double-buffering (step_range / recv-send style).
ViperPufferEnv: thin pufferlib.PufferEnv-style adapter (defined only if pufferlib is importable).
               NOT verified against a real PufferLib install - pufferlib could not be built in the dev
               environment (Windows, Python 3.14) - treat as a starting point.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viper_binding as vb  # noqa: E402

BUILD_ID = vb.build_id()
OBS_DIM = vb.OBS_DIM
ACT_BINS = list(vb.ACT_BINS)           # [11, 11, 7, 5, 2, 5, 4]
N_BRANCH = vb.ACT_BRANCHES
PRIV_DIM = vb.PRIV_DIM

SCENARIOS = {"traffic": 0, "bvr": 1, "wvr": 2, "sead": 3, "cas": 4, "mixed": 5, "a2a": 6, "sead_cas": 7}

# commander-intent mission modes (mirror MODE_* in viper_types.h)
MODES = ["TAKEOFF_TRANSIT", "LAND", "ESCORT", "ENGAGE_AIR", "SEAD", "CAS", "RTB"]


class ViperVecEnv:
    """num_envs independent ViperEnv instances, each with `num_agents` RL-controlled jets."""

    def __init__(self, num_envs=64, num_agents=1, scenario="mixed", curriculum=0, seed=0, num_threads=None):
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.total_agents = self.num_envs * self.num_agents
        if isinstance(scenario, str):
            scenario = SCENARIOS[scenario]
        if num_threads is None:
            num_threads = min(os.cpu_count() or 1, max(1, self.num_envs // 4))
        n = self.total_agents
        # contiguous buffers allocated ONCE; C writes into them in place
        self.observations = np.zeros((n, OBS_DIM), dtype=np.float32)
        self.final_observations = np.zeros((n, OBS_DIM), dtype=np.float32)
        self.final_privileged = np.zeros((n, PRIV_DIM), dtype=np.float32)
        self.actions = np.zeros((n, N_BRANCH), dtype=np.int32)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.terminals = np.zeros(n, dtype=np.uint8)
        self.truncations = np.zeros(n, dtype=np.uint8)
        self._h = vb.create(self.num_envs, self.num_agents, int(scenario), int(curriculum), int(seed) & 0xFFFFFFFF,
                            self.observations, self.actions, self.rewards, self.terminals, self.truncations,
                            self.final_observations, self.final_privileged,
                            int(num_threads))
        self.single_observation_shape = (OBS_DIM,)
        self.single_action_nvec = np.array(ACT_BINS, dtype=np.int64)

    def reset(self):
        vb.reset(self._h)
        return self.observations

    def step(self, actions=None):
        """Synchronous step of every env. `actions` int array [total_agents, 7] (copied into the shared buffer)."""
        if actions is not None:
            np.copyto(self.actions, actions, casting="unsafe")
        vb.step(self._h)
        return self.observations, self.rewards, self.terminals, self.truncations

    def step_range(self, env_start, env_count):
        """Step a contiguous slice of envs (use two halves from two threads for CPU/GPU double-buffering)."""
        vb.step(self._h, int(env_start), int(env_count))

    def agent_slice(self, env_start, env_count):
        a, b = env_start * self.num_agents, (env_start + env_count) * self.num_agents
        return slice(a, b)

    def teacher_actions(self):
        """Scripted-autopilot actions for every agent (behavioural cloning data)."""
        out = np.empty_like(self.actions)
        vb.autopilot_actions(self._h, out)
        return out

    def privileged(self):
        out = np.zeros((self.total_agents, PRIV_DIM), dtype=np.float32)
        vb.privileged(self._h, out)
        return out

    def log(self):
        return vb.log(self._h)

    def ticks(self):
        return vb.ticks(self._h)

    # ---- league / external red control ----
    def set_red_envs(self, mask, profiles):
        vb.set_red_envs(self._h, np.ascontiguousarray(mask, dtype=np.uint8), np.ascontiguousarray(profiles, dtype=np.uint8))

    def red_obs(self):
        out = np.zeros((self.num_envs, 4, OBS_DIM), dtype=np.float32)
        valid = np.zeros((self.num_envs, 4), dtype=np.uint8)
        vb.red_obs(self._h, out, valid)
        return out, valid

    def set_red_actions(self, act):
        vb.set_red_actions(self._h, np.ascontiguousarray(act, dtype=np.int32))

    def scenario_of(self):
        return np.array(vb.scenario_of(self._h))

    def set_curriculum(self, level):
        vb.set_curriculum(self._h, int(level))

    def acmi_start(self, env_idx, path, title="VIPER"):
        vb.acmi_start(self._h, int(env_idx), str(path), title)

    def acmi_record(self):
        return vb.acmi_record(self._h)

    def acmi_stop(self):
        vb.acmi_stop(self._h)

    def close(self):
        if self._h is not None:
            vb.close(self._h)
            self._h = None


try:  # pragma: no cover - optional dependency
    import gymnasium
    import pufferlib

    class ViperPufferEnv(pufferlib.PufferEnv):
        """Single-env PufferEnv (multi-agent). Vectorise with pufferlib.vector for CPU parallelism, or use
        ViperVecEnv directly for the fully-C-threaded path."""

        def __init__(self, num_agents=1, scenario="mixed", curriculum=0, seed=0, buf=None):
            self.single_observation_space = gymnasium.spaces.Box(-1.0, 1.0, (OBS_DIM,), dtype=np.float32)
            self.single_action_space = gymnasium.spaces.MultiDiscrete(ACT_BINS)
            self.num_agents = num_agents
            super().__init__(buf)
            self._core = ViperVecEnv(1, num_agents, scenario, curriculum, seed, num_threads=1)
            # alias PufferLib's buffers over ours is not possible after allocation; copy per step (small)

        def reset(self, seed=None):
            self.observations[:] = self._core.reset()
            return self.observations, []

        def step(self, actions):
            o, r, t, tr = self._core.step(actions)
            self.observations[:] = o
            self.rewards[:] = r
            self.terminals[:] = t.astype(bool)
            self.truncations[:] = tr.astype(bool)
            return self.observations, self.rewards, self.terminals, self.truncations, []

        def close(self):
            self._core.close()
except Exception:  # pufferlib/gymnasium not installed
    ViperPufferEnv = None

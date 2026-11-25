"""gpu_env.py - GpuVecEnv: N full ViperEnv instances living in VRAM (bindings/cuda/viper_cuda_env.dll).
All buffers (obs, actions, rewards, terminals, truncations, final obs/priv, privileged, teacher actions) are torch CUDA
tensors; nothing crosses PCIe inside a training step."""
import ctypes
import os

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OBS_DIM, PRIV_DIM, AUX_DIM, NB = 289, 16, 6, 7
SCENARIOS = {"traffic": 0, "bvr": 1, "wvr": 2, "sead": 3, "cas": 4, "mixed": 5, "a2a": 6, "sead_cas": 7}
_dll = None


def _lib():
    global _dll
    if _dll is None:
        d = ctypes.CDLL(os.path.join(ROOT, "bindings", "cuda", "viper_cuda_env.dll"))
        d.viper_cuda_env_init_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        d.viper_cuda_env_bind.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
        d.viper_cuda_env_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        d.viper_cuda_env_privileged.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_auxiliary.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_episode_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_set_episode_samples.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_teacher.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_set_curriculum.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        d.viper_cuda_terrain_query.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_set_dr_scale.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        d.viper_cuda_env_set_substeps.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        d.viper_cuda_env_log.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_red_obs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_red_act.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        d.viper_cuda_env_red_cfg.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        assert d.viper_cuda_env_setup() == 0
        _dll = d
    return _dll


class GpuVecEnv:
    def __init__(self, num_envs=4096, scenario="traffic", curriculum=0, seed=1):
        d = _lib()
        self.n, self.num_agents = num_envs, 1
        self.scenario_name = scenario
        sz = d.viper_cuda_env_sizeof()
        host = np.zeros((num_envs, sz), dtype=np.uint8)
        d.viper_cuda_env_init_host(host.ctypes.data, num_envs, seed, 1, SCENARIOS[scenario], curriculum)
        dev = "cuda"
        self.envs = torch.from_numpy(host).to(dev)
        self.obs = torch.zeros(num_envs, OBS_DIM, device=dev)
        self.act = torch.zeros(num_envs, NB, dtype=torch.int32, device=dev)
        self.rew = torch.zeros(num_envs, device=dev)
        self.term = torch.zeros(num_envs, dtype=torch.uint8, device=dev)
        self.trunc = torch.zeros(num_envs, dtype=torch.uint8, device=dev)
        self.fobs = torch.zeros(num_envs, OBS_DIM, device=dev)
        self.fpriv = torch.zeros(num_envs, PRIV_DIM, device=dev)
        self.priv = torch.zeros(num_envs, PRIV_DIM, device=dev)
        self.aux = torch.zeros(num_envs, AUX_DIM, device=dev)
        self.teach = torch.zeros(num_envs, NB, dtype=torch.int32, device=dev)
        self._log = torch.zeros(num_envs, 4, dtype=torch.int32, device=dev)
        self._episode_info = torch.zeros(num_envs, 4, dtype=torch.int32, device=dev)
        self._episode_return = torch.zeros(num_envs, dtype=torch.float32, device=dev)
        self._sample_seed = torch.zeros(num_envs, dtype=torch.int32, device=dev)
        self._sample_level = torch.zeros(num_envs, dtype=torch.int32, device=dev)
        self._chk(d.viper_cuda_env_bind(self.envs.data_ptr(), num_envs, 1, self.obs.data_ptr(), self.act.data_ptr(),
                                        self.rew.data_ptr(), self.term.data_ptr(), self.trunc.data_ptr(),
                                        self.fobs.data_ptr(), self.fpriv.data_ptr(), None))

    @property
    def stream(self):
        # resolved at call time so CUDA-graph capture streams are honoured
        return torch.cuda.current_stream().cuda_stream

    @staticmethod
    def _chk(e):
        if e != 0:
            raise RuntimeError(f"CUDA error {e}")

    def step(self):
        """actions must already be in self.act (int32 [N,7])."""
        self._chk(_lib().viper_cuda_env_step(self.envs.data_ptr(), self.n, ctypes.c_void_p(self.stream)))

    def privileged(self):
        self._chk(_lib().viper_cuda_env_privileged(self.envs.data_ptr(), self.n, 1, self.priv.data_ptr(), ctypes.c_void_p(self.stream)))
        return self.priv

    def auxiliary(self):
        self._chk(_lib().viper_cuda_env_auxiliary(self.envs.data_ptr(), self.n, 1, self.aux.data_ptr(), ctypes.c_void_p(self.stream)))
        return self.aux

    def episode_info(self):
        """Per-env completed episode count and latest deterministic replay seed/result."""
        self._chk(_lib().viper_cuda_env_episode_info(self.envs.data_ptr(), self.n, self._episode_info.data_ptr(),
                                                       self._episode_return.data_ptr(), ctypes.c_void_p(self.stream)))
        return self._episode_info.cpu().numpy(), self._episode_return.cpu().numpy()

    def set_episode_samples(self, seeds, levels):
        """Queue a seed/level pair for each env's next automatic reset."""
        seed_np = np.asarray(seeds, dtype=np.uint32).view(np.int32)
        level_np = np.asarray(levels, dtype=np.int32)
        if seed_np.shape != (self.n,) or level_np.shape != (self.n,):
            raise ValueError("episode sample arrays must have shape [num_envs]")
        self._sample_seed.copy_(torch.from_numpy(seed_np), non_blocking=True)
        self._sample_level.copy_(torch.from_numpy(level_np), non_blocking=True)
        self._chk(_lib().viper_cuda_env_set_episode_samples(self.envs.data_ptr(), self.n, self._sample_seed.data_ptr(),
                                                             self._sample_level.data_ptr(), ctypes.c_void_p(self.stream)))

    def teacher_actions(self):
        self._chk(_lib().viper_cuda_env_teacher(self.envs.data_ptr(), self.n, 1, self.teach.data_ptr(), ctypes.c_void_p(self.stream)))
        return self.teach

    def red_obs(self):
        if not hasattr(self, "_red_obs"):
            self._red_obs = torch.zeros(self.n, 4, OBS_DIM, device="cuda")
            self._red_act = torch.zeros(self.n, 4, NB, dtype=torch.int32, device="cuda")
        self._chk(_lib().viper_cuda_env_red_obs(self.envs.data_ptr(), self.n, self._red_obs.data_ptr(), ctypes.c_void_p(self.stream)))
        return self._red_obs

    def set_red_actions(self, act):
        self._red_act.copy_(act)
        self._chk(_lib().viper_cuda_env_red_act(self.envs.data_ptr(), self.n, self._red_act.data_ptr(), ctypes.c_void_p(self.stream)))

    def configure_red(self, external, profile):
        ext = external.to(torch.uint8).contiguous(); prof = profile.to(torch.uint8).contiguous()
        self._chk(_lib().viper_cuda_env_red_cfg(self.envs.data_ptr(), self.n, ext.data_ptr(), prof.data_ptr(), ctypes.c_void_p(self.stream)))

    def set_curriculum(self, level):
        self._chk(_lib().viper_cuda_env_set_curriculum(self.envs.data_ptr(), self.n, int(level), ctypes.c_void_p(self.stream)))

    def set_dr_scale(self, x, reset=False):
        """continuous domain-randomisation scale (0 = exact flat legacy world, 1 = full DR). By default it takes effect from each env's NEXT episode;
        reset=True restarts every env now (as the CPU binding's set_dr_scale(reset=1) does). Envs are constructed at dr_scale 1, so a fresh env's FIRST
        episode is a full-DR episode unless it is reset - evaluations and training starts must pass reset=True."""
        self._chk(_lib().viper_cuda_env_set_dr_scale(self.envs.data_ptr(), self.n, float(x), 1 if reset else 0, ctypes.c_void_p(self.stream)))

    def set_dr_scale_slice(self, start, count, x, reset=False):
        """dr_scale for envs [start, start + count) only: lets one batch mix e.g. 80 % full-DR and 20 % flat worlds."""
        if count <= 0: return
        assert 0 <= start and start + count <= self.n
        ptr = self.envs.data_ptr() + int(start) * self.envs.shape[1]
        obs_ok = _lib().viper_cuda_env_set_dr_scale(ptr, int(count), float(x), 1 if reset else 0, ctypes.c_void_p(self.stream))
        self._chk(obs_ok)

    def set_substeps(self, sub):
        """physics ticks per decision: 10 = 10 Hz AI (default), 20 = 5 Hz AI."""
        self._chk(_lib().viper_cuda_env_set_substeps(self.envs.data_ptr(), self.n, int(sub), ctypes.c_void_p(self.stream)))

    def log(self):
        """(episodes, successes, crashes) summed over envs."""
        self._chk(_lib().viper_cuda_env_log(self.envs.data_ptr(), self.n, self._log.data_ptr(), ctypes.c_void_p(self.stream)))
        s = self._log.sum(0).cpu().numpy()
        return int(s[0]), int(s[1]), int(s[2])


def terrain_query(slot, x0, y0, scale, q):
    """GPU terrain height + terrain-masked LOS for q [n,8] float32 rows (ax,ay,az,bx,by,bz,hx,hy) -> out [n,2] (height, clear)."""
    q = q.contiguous().cuda(); out = torch.zeros(q.shape[0], 2, device="cuda")
    _lib()
    e = _dll.viper_cuda_terrain_query(int(slot), float(x0), float(y0), float(scale), q.shape[0], q.data_ptr(), out.data_ptr(), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if e != 0: raise RuntimeError(f"CUDA error {e}")
    torch.cuda.synchronize()
    return out.cpu().numpy()

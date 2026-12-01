"""gpu_env.py - GpuVecEnv: N full ViperEnv instances living in VRAM (bindings/cuda/viper_cuda_env.dll), v2 interface.

All buffers (obs, masks, actions, rewards, terminals, truncations, final obs/mask/priv, privileged, aux, teacher actions) are
torch CUDA tensors; nothing crosses PCIe inside a training step.  obs_mode "v2" gives the entity observation; "legacy" gives the
289 v1 floats followed by the mask bits (Ablation 1a)."""
import ctypes
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "train"))
from iface import (OBS_DIM, LEGACY_OBS_DIM, MASK_DIM, NB, PRIV_DIM, PRIVX_DIM, AUX_DIM, N_METRICS, SCENARIOS, SCHEMA_HASH,  # noqa: E402
                   SAM_AGENTS, SAM_OBS_DIM, SAM_MASK_DIM, SAM_ACT_BINS, SAM_SCHEMA_HASH)

DBG_DIM = 40
_dll = None


def _lib():
    global _dll
    if _dll is None:
        d = ctypes.CDLL(os.path.join(ROOT, "bindings", "cuda", "viper_cuda_env.dll" if os.name == "nt" else "viper_cuda_env.so"))
        P, I, U, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_float
        sig = {
            "viper_cuda_env_setup": [ctypes.c_char_p], "viper_cuda_env_init_host": [P, I, U, I, I],
            "viper_cuda_env_bind": [P, I] + [P] * 10, "viper_cuda_env_bind_host": [P, I] + [P] * 9,
            "viper_cuda_env_step": [P, I, P], "viper_cuda_env_step_host": [P, I], "viper_cuda_env_write_obs": [P, I, P],
            "viper_cuda_env_privileged": [P, I, P, P], "viper_cuda_env_auxiliary": [P, I, P, P], "viper_cuda_env_metrics": [P, I, P, P],
            "viper_cuda_env_episode_info": [P, I, P, P, P], "viper_cuda_env_set_episode_samples": [P, I, P, P, P],
            "viper_cuda_env_teacher": [P, I, P, P], "viper_cuda_env_set_curriculum": [P, I, I, P],
            "viper_cuda_env_set_dr_scale": [P, I, F, I, P], "viper_cuda_env_set_substeps": [P, I, I, P], "viper_cuda_env_log": [P, I, P, P],
            "viper_cuda_env_config": [P, I, I, I, I, I, I, F, F, P], "viper_cuda_env_noise": [P, I, F, F, F, F, F, I, P],
            "viper_cuda_env_red_obs": [P, I, P, P, P], "viper_cuda_env_red_act": [P, I, P, P], "viper_cuda_env_red_cfg": [P, I, P, P, P],
            "viper_cuda_env_debug": [P, I, P, P], "viper_cuda_env_debug_host": [P, I, P],
            "viper_cuda_terrain_query": [I, F, F, F, I, P, P, P],
            "viper_cuda_env_load_vmap": [ctypes.c_char_p], "viper_cuda_env_set_vmap": [P, I, I, I, I, P],
            "viper_cuda_env_set_separation": [P, I, F, F, P], "viper_cuda_env_set_sam_doctrine": [P, I, I, F, P],
            "viper_cuda_env_set_rf": [P, I, U, ctypes.POINTER(F), P], "viper_cuda_env_set_cas_start": [P, I, F, F, F, P],
            "viper_cuda_env_bind_privx": [P, I, P, P], "viper_cuda_env_privx": [P, I, P, P],
            "viper_cuda_env_sam_external": [P, I, I, P], "viper_cuda_env_sam_obs": [P, I, P, P, P],
            "viper_cuda_env_sam_teacher": [P, I, P, P], "viper_cuda_env_sam_act": [P, I, P, P],
            "viper_cuda_env_sam_rewards": [P, I, P, P], "viper_cuda_env_sam_obs_host": [P, I, P, P],
            "viper_cuda_env_sam_teacher_host": [P, I, P], "viper_cuda_env_sam_act_host": [P, I, P],
            "viper_cuda_env_sam_rewards_host": [P, I, P], "viper_cuda_env_sam_setup": [P, I, I, I, F, P],
        }
        for name, args in sig.items():
            getattr(d, name).argtypes = args
        d.viper_cuda_env_schema.restype = ctypes.c_uint
        rc = d.viper_cuda_env_setup(os.path.join(ROOT, "core", "data", "dlz_lut.bin").encode())
        if rc != 0:
            raise RuntimeError(f"viper_cuda_env_setup failed ({rc}): -2 = DLZ table missing (tools/build_dlz.ps1)")
        if d.viper_cuda_env_schema() != SCHEMA_HASH:
            raise RuntimeError(f"SCHEMA MISMATCH: library {d.viper_cuda_env_schema():08x} python {SCHEMA_HASH:08x} - rebuild bindings/cuda/build_env.ps1 (Linux: build_env.sh)")
        d.viper_cuda_env_sam_schema.restype = ctypes.c_uint
        if d.viper_cuda_env_sam_schema() != SAM_SCHEMA_HASH:
            raise RuntimeError(f"SAM SCHEMA MISMATCH: library {d.viper_cuda_env_sam_schema():08x} python {SAM_SCHEMA_HASH:08x} - rebuild the CUDA env")
        _dll = d
    return _dll


def aligned_envs(n, size):
    """a zeroed [n, size] byte array starting on a 64-byte boundary, for host-side ViperEnv structs (see viper_alloc.h)"""
    raw = np.zeros(n * size + 64, dtype=np.uint8)
    at = -raw.ctypes.data % 64
    return raw[at:at + n * size].reshape(n, size)


class GpuVecEnv:
    def __init__(self, num_envs=4096, scenario="traffic", curriculum=0, seed=1, obs_mode="v2", hz=5, frame=1, mixed_frac=0.0, mix=None):
        """mixed_frac > 0: that share of the envs runs the mixed-threat arena instead of `scenario`.
        mix: [(scenario, share, level), ...] -> consecutive blocks of envs in that order (replaces scenario and mixed_frac);
        self.blocks holds each block's (scenario, level, first env, one past the last)."""
        d = _lib()
        self.n, self.num_agents = num_envs, 1
        self.scenario_name = scenario
        self.obs_mode = obs_mode
        self.obs_dim = LEGACY_OBS_DIM if obs_mode == "legacy" else OBS_DIM
        sz = d.viper_cuda_env_sizeof()
        host = aligned_envs(num_envs, sz)
        n_mix = int(round(mixed_frac * num_envs))
        if mix is None:
            parts = [(scenario, curriculum, num_envs - n_mix)] + ([("mixed", curriculum, n_mix)] if n_mix else [])
        else:
            total = sum(share for _, share, _ in mix)
            parts = [(s, level, int(round(num_envs * share / total))) for s, share, level in mix]
            parts[-1] = (parts[-1][0], parts[-1][1], num_envs - sum(c for _, _, c in parts[:-1]))
        self.blocks, lo = [], 0
        for i, (name, level, count) in enumerate(parts):
            if count <= 0:
                raise ValueError(f"no envs left for {name}")
            d.viper_cuda_env_init_host(host.ctypes.data + lo * sz, count, seed + i * 1000003, SCENARIOS[name], level)
            self.blocks.append((name, level, lo, lo + count)); lo += count
        self.n_mixed = n_mix
        dev = "cuda"
        self.envs = torch.from_numpy(host).to(dev)
        del host
        n = num_envs
        self.obs_full = torch.zeros(n, OBS_DIM, device=dev)
        self.mask = torch.zeros(n, MASK_DIM, dtype=torch.uint8, device=dev)
        self.act = torch.zeros(n, NB, dtype=torch.int32, device=dev)
        self.rew = torch.zeros(n, device=dev)
        self.term = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.trunc = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.fobs_full = torch.zeros(n, OBS_DIM, device=dev)
        self.fmask = torch.zeros(n, MASK_DIM, dtype=torch.uint8, device=dev)
        self.fpriv = torch.zeros(n, PRIV_DIM, device=dev)
        self.priv = torch.zeros(n, PRIV_DIM, device=dev)
        self.aux = torch.zeros(n, AUX_DIM, device=dev)
        self.teach = torch.zeros(n, NB, dtype=torch.int32, device=dev)
        self._metrics = torch.zeros(n, N_METRICS, device=dev)
        self._log = torch.zeros(n, 4, dtype=torch.int32, device=dev)
        self._episode_info = torch.zeros(n, 4, dtype=torch.int32, device=dev)
        self._episode_return = torch.zeros(n, dtype=torch.float32, device=dev)
        self._sample_seed = torch.zeros(n, dtype=torch.int32, device=dev)
        self._sample_level = torch.zeros(n, dtype=torch.int32, device=dev)
        self._dbg = torch.zeros(n, DBG_DIM, device=dev)
        self.obs = self.obs_full[:, :self.obs_dim]
        self.fobs = self.fobs_full[:, :self.obs_dim]
        self._chk(d.viper_cuda_env_bind(self.envs.data_ptr(), n, self.obs_full.data_ptr(), self.mask.data_ptr(), self.act.data_ptr(),
                                        self.rew.data_ptr(), self.term.data_ptr(), self.trunc.data_ptr(), self.fobs_full.data_ptr(),
                                        self.fmask.data_ptr(), self.fpriv.data_ptr(), None))
        self.hz = hz
        self.set_substeps(10 if hz == 10 else 20)
        self.configure(frame=frame, obs_mode=obs_mode)

    @property
    def stream(self):
        # resolved at call time so CUDA-graph capture streams are honoured
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    @staticmethod
    def _chk(e):
        if e != 0:
            raise RuntimeError(f"CUDA error {e}")

    def _ptr(self):
        return self.envs.data_ptr()

    def configure(self, frame=1, obs_mode=None, commit=False, radar=False, crank=False, smooth_tau=0.0, reward_tau=40.0):
        mode = self.obs_mode if obs_mode is None else obs_mode
        self._chk(_lib().viper_cuda_env_config(self._ptr(), self.n, int(frame), 1 if mode == "legacy" else 0, int(commit), int(radar),
                                               int(crank), float(smooth_tau), float(reward_tau), self.stream))
        self.write_obs()

    def set_noise(self, wind=0.0, mass=0.0, pos_per_km=0.0, vel=0.0, gimbal_drop=0.0, latency=0):
        self._chk(_lib().viper_cuda_env_noise(self._ptr(), self.n, wind, mass, pos_per_km, vel, gimbal_drop, int(latency), self.stream))

    def write_obs(self):
        self._chk(_lib().viper_cuda_env_write_obs(self._ptr(), self.n, self.stream))

    def step(self):
        """actions must already be in self.act (int32 [N, 11])."""
        self._chk(_lib().viper_cuda_env_step(self._ptr(), self.n, self.stream))

    def privileged(self):
        self._chk(_lib().viper_cuda_env_privileged(self._ptr(), self.n, self.priv.data_ptr(), self.stream))
        return self.priv

    def auxiliary(self):
        self._chk(_lib().viper_cuda_env_auxiliary(self._ptr(), self.n, self.aux.data_ptr(), self.stream))
        return self.aux

    def metrics(self):
        """[N, N_METRICS] metrics of each env's last finished episode (iface.METRIC_NAMES)."""
        self._chk(_lib().viper_cuda_env_metrics(self._ptr(), self.n, self._metrics.data_ptr(), self.stream))
        return self._metrics

    def debug(self):
        self._chk(_lib().viper_cuda_env_debug(self._ptr(), self.n, self._dbg.data_ptr(), self.stream))
        return self._dbg

    def episode_info(self):
        """Per-env completed episode count and latest deterministic replay seed/result."""
        self._chk(_lib().viper_cuda_env_episode_info(self._ptr(), self.n, self._episode_info.data_ptr(), self._episode_return.data_ptr(), self.stream))
        return self._episode_info.cpu().numpy(), self._episode_return.cpu().numpy()

    def set_episode_samples(self, seeds, levels):
        """Queue a seed/level pair for each env's next automatic reset."""
        seed_np = np.asarray(seeds, dtype=np.uint32).view(np.int32)
        level_np = np.asarray(levels, dtype=np.int32)
        if seed_np.shape != (self.n,) or level_np.shape != (self.n,):
            raise ValueError("episode sample arrays must have shape [num_envs]")
        self._sample_seed.copy_(torch.from_numpy(seed_np.copy()), non_blocking=True)
        self._sample_level.copy_(torch.from_numpy(level_np.copy()), non_blocking=True)
        self._chk(_lib().viper_cuda_env_set_episode_samples(self._ptr(), self.n, self._sample_seed.data_ptr(), self._sample_level.data_ptr(), self.stream))

    def teacher_actions(self):
        """Scripted tactician on the current observation + mask (obs_mode v2: script-from-obs)."""
        self._chk(_lib().viper_cuda_env_teacher(self._ptr(), self.n, self.teach.data_ptr(), self.stream))
        return self.teach

    def red_obs(self):
        if not hasattr(self, "_red_obs"):
            self._red_obs = torch.zeros(self.n, 4, OBS_DIM, device="cuda")
            self._red_mask = torch.zeros(self.n, 4, MASK_DIM, dtype=torch.uint8, device="cuda")
            self._red_act = torch.zeros(self.n, 4, NB, dtype=torch.int32, device="cuda")
        self._chk(_lib().viper_cuda_env_red_obs(self._ptr(), self.n, self._red_obs.data_ptr(), self._red_mask.data_ptr(), self.stream))
        return self._red_obs, self._red_mask

    def set_red_actions(self, act):
        self._red_act.copy_(act)
        self._chk(_lib().viper_cuda_env_red_act(self._ptr(), self.n, self._red_act.data_ptr(), self.stream))

    def configure_red(self, external, profile):
        ext = external.to(torch.uint8).contiguous(); prof = profile.to(torch.uint8).contiguous()
        self._chk(_lib().viper_cuda_env_red_cfg(self._ptr(), self.n, ext.data_ptr(), prof.data_ptr(), self.stream))

    def set_curriculum(self, level):
        self._chk(_lib().viper_cuda_env_set_curriculum(self._ptr(), self.n, int(level), self.stream))

    def set_dr_scale(self, x, reset=False):
        """continuous domain-randomisation scale (0 = flat world, 1 = full DR); takes effect from each env's next episode,
        or immediately with reset=True (evaluations and training starts must pass reset=True)."""
        self._chk(_lib().viper_cuda_env_set_dr_scale(self._ptr(), self.n, float(x), 1 if reset else 0, self.stream))

    def set_dr_scale_slice(self, start, count, x, reset=False):
        if count <= 0:
            return
        assert 0 <= start and start + count <= self.n
        ptr = self._ptr() + int(start) * self.envs.shape[1]
        self._chk(_lib().viper_cuda_env_set_dr_scale(ptr, int(count), float(x), 1 if reset else 0, self.stream))

    _vmap_loaded = None

    def use_island(self, on=True, terrain_los=False, path=None):
        """fly combat episodes over the Isle of Man (core/data/isle_of_man.vmap, or another .vmap; traffic ops excepted) and
        restart every env.  The island always has exact, curved-Earth line of sight; terrain_los=True also gives it to
        the other terrain."""
        d = _lib()
        p = path or os.path.join(ROOT, "core", "data", "isle_of_man.vmap")
        if on and GpuVecEnv._vmap_loaded != p:
            rc = d.viper_cuda_env_load_vmap(p.encode())
            if rc != 0:
                raise RuntimeError(f"viper_cuda_env_load_vmap failed ({rc}) for {p}")
            GpuVecEnv._vmap_loaded = p
        self._chk(d.viper_cuda_env_set_vmap(self._ptr(), self.n, 1 if on else 0, 1 if terrain_los else 0, 1, self.stream))

    def set_sam_doctrine(self, d=1, coast_s=0.0):
        """ground-defence bits, as in ViperVecEnv.set_sam_doctrine"""
        self._chk(_lib().viper_cuda_env_set_sam_doctrine(self._ptr(), self.n, int(d), float(coast_s), self.stream))

    def set_rf(self, flags=15, notch_ms=0.0, clutter_db=0.0, jam_blue_w=0.0, jam_red_w=0.0, sidelobe_db=0.0,
               cloud_base_m=0.0, cloud_top_m=0.0, cloud_beta=0.0, eccm_db=0.0, start=0, count=None):
        """optional sensor physics, as in ViperVecEnv.set_rf; start / count: for that block of envs only"""
        count = self.n - start if count is None else count
        assert 0 <= start and 0 <= count and start + count <= self.n
        if not count:
            return
        p = (ctypes.c_float * 9)(notch_ms, clutter_db, jam_blue_w, jam_red_w, sidelobe_db, cloud_base_m, cloud_top_m, cloud_beta,
                                 eccm_db)
        ptr = self._ptr() + int(start) * self.envs.shape[1]
        self._chk(_lib().viper_cuda_env_set_rf(ptr, int(count), int(flags), p, self.stream))

    # ---- ground-defence operators (core/include/viper_sam.h): every tensor is [n, SAM_AGENTS, ...] ----
    def set_sam_external(self, on=True):
        """the sites act on set_sam_actions() instead of their built-in logic; allocates the operator tensors"""
        if not hasattr(self, "sam_obs_buf"):
            rows = (self.n, SAM_AGENTS)
            self.sam_obs_buf = torch.zeros(*rows, SAM_OBS_DIM, device="cuda")
            self.sam_mask = torch.zeros(*rows, SAM_MASK_DIM, dtype=torch.uint8, device="cuda")
            self.sam_act = torch.zeros(*rows, len(SAM_ACT_BINS), dtype=torch.int32, device="cuda")
            self.sam_teach = torch.zeros_like(self.sam_act)
            self.sam_rew = torch.zeros(*rows, device="cuda")
        self._chk(_lib().viper_cuda_env_sam_external(self._ptr(), self.n, 1 if on else 0, self.stream))

    def set_sam_setup(self, sites=0, harms=0, optics_m=0.0):
        """as ViperVecEnv.set_defended_strike and set_sam_optics, set together; from each env's next episode"""
        self._chk(_lib().viper_cuda_env_sam_setup(self._ptr(), self.n, int(sites), int(harms), float(optics_m), self.stream))

    def sam_obs(self):
        """(observations, masks) of every site slot; observation value SAM_O_ALIVE is 1 for a living site"""
        self._chk(_lib().viper_cuda_env_sam_obs(self._ptr(), self.n, self.sam_obs_buf.data_ptr(), self.sam_mask.data_ptr(), self.stream))
        return self.sam_obs_buf, self.sam_mask

    def sam_teacher(self):
        """the scripted doctrine's actions on the current state"""
        self._chk(_lib().viper_cuda_env_sam_teacher(self._ptr(), self.n, self.sam_teach.data_ptr(), self.stream))
        return self.sam_teach

    def set_sam_actions(self, act):
        self.sam_act.copy_(act)
        self._chk(_lib().viper_cuda_env_sam_act(self._ptr(), self.n, self.sam_act.data_ptr(), self.stream))

    def sam_rewards(self):
        """each site's reward since the last call"""
        self._chk(_lib().viper_cuda_env_sam_rewards(self._ptr(), self.n, self.sam_rew.data_ptr(), self.stream))
        return self.sam_rew

    def set_cas_start(self, offaxis_deg=0.0, inside_frac=0.0, eye_lo=0.0):
        """ground-attack training starts, as in ViperVecEnv.set_cas_start; from each env's next episode"""
        self._chk(_lib().viper_cuda_env_set_cas_start(self._ptr(), self.n, float(offaxis_deg), float(inside_frac), float(eye_lo),
                                                      self.stream))

    def enable_privx(self):
        """allocate the privileged extension and have every env write it for its terminal states (truncation bootstrap)"""
        self.privx = torch.zeros(self.n, PRIVX_DIM, device="cuda")
        self.fprivx = torch.zeros(self.n, PRIVX_DIM, device="cuda")
        self._chk(_lib().viper_cuda_env_bind_privx(self._ptr(), self.n, self.fprivx.data_ptr(), self.stream))

    def privileged_ext(self):
        self._chk(_lib().viper_cuda_env_privx(self._ptr(), self.n, self.privx.data_ptr(), self.stream))
        return self.privx

    def set_separation(self, min_m=0.0, max_m=0.0):
        """BVR / WVR start separation, m, from the next episode of each env (max 0 = the scenario's own range)"""
        self._chk(_lib().viper_cuda_env_set_separation(self._ptr(), self.n, float(min_m), float(max_m), self.stream))

    def set_substeps(self, sub):
        """physics ticks per brain decision: 20 = 5 Hz (default), 10 = 10 Hz."""
        self._chk(_lib().viper_cuda_env_set_substeps(self._ptr(), self.n, int(sub), self.stream))

    def log_tensor(self):
        self._chk(_lib().viper_cuda_env_log(self._ptr(), self.n, self._log.data_ptr(), self.stream))
        return self._log

    def log(self):
        """(episodes, successes, crashes) summed over envs."""
        s = self.log_tensor().sum(0).cpu().numpy()
        return int(s[0]), int(s[1]), int(s[2])


def terrain_query(slot, x0, y0, scale, q):
    """GPU terrain height + terrain-masked LOS for q [n,8] float32 rows (ax,ay,az,bx,by,bz,hx,hy) -> out [n,2] (height, clear)."""
    q = q.contiguous().cuda(); out = torch.zeros(q.shape[0], 2, device="cuda")
    e = _lib().viper_cuda_terrain_query(int(slot), float(x0), float(y0), float(scale), q.shape[0], q.data_ptr(), out.data_ptr(),
                                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if e != 0:
        raise RuntimeError(f"CUDA error {e}")
    torch.cuda.synchronize()
    return out.cpu().numpy()

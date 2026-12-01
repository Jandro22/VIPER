"""viper_puffer.py - Python side of the zero-copy libviper binding (v2 interface).

ViperVecEnv : vectorised env over the C extension (numpy only).  One call steps all envs on a persistent C thread pool with
              the GIL released.  Observations are VIPER_OBS_DIM floats (legacy mode uses the first LEGACY_OBS_DIM), masks are
              uint8 [MASK_DIM], actions int32 [11].
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import viper_binding as vb  # noqa: E402

if not vb.load_dlz(os.path.join(ROOT, "core", "data", "dlz_lut.bin")):
    raise RuntimeError("core/data/dlz_lut.bin missing or stale: run tools/build_dlz.ps1")

BUILD_ID = vb.build_id()
OBS_DIM, OWN_DIM, ENT_DIM = vb.OBS_DIM, vb.OWN_DIM, vb.ENT_DIM
BASE_OBS_DIM, EXT_DIM, EXT_VERSION = vb.BASE_OBS_DIM, vb.EXT_DIM, vb.EXT_VERSION     # the extension follows the entity slots
LEGACY_BASE_DIM, LEGACY_OBS_DIM = vb.LEGACY_BASE_DIM, vb.LEGACY_OBS_DIM
MASK_DIM, PRIV_DIM, AUX_DIM, N_METRICS = vb.MASK_DIM, vb.PRIV_DIM, vb.AUX_DIM, vb.METRICS
PRIVX_DIM = vb.PRIVX_DIM                                          # optional privileged extension (critic only)
ACT_BINS = list(vb.ACT_BINS)
N_BRANCH = vb.ACT_BRANCHES
SCHEMA_HASH = vb.SCHEMA_HASH
SCENARIOS = {"traffic": 0, "bvr": 1, "wvr": 2, "sead": 3, "cas": 4, "mixed": 5, "a2a": 6, "sead_cas": 7}
# ground-defence operators (core/include/viper_sam.h): every array is [num_envs, SAM_AGENTS, ...]
SAM_AGENTS, SAM_OBS_DIM, SAM_MASK_DIM = vb.SAM_AGENTS, vb.SAM_OBS_DIM, vb.SAM_MASK_DIM
SAM_OWN_DIM, SAM_ENT_DIM, SAM_SLOTS = vb.SAM_OWN_DIM, vb.SAM_ENT_DIM, vb.SAM_SLOTS
SAM_ACT_BINS = list(vb.SAM_ACT_BINS)
SAM_SCHEMA_HASH = vb.SAM_SCHEMA_HASH
METRIC_NAMES = ("success", "survived", "crash_reason", "gcas", "shots", "waste", "dup_harm", "fallback", "aam_kills", "msl_in",
                "msl_defeated", "sam_time", "ccip_err", "min_agl", "first_shot", "fuel_end", "scen", "sam_kills", "sam_total",
                "armor_kills", "armor_total", "red_shot", "blue_lost", "harm_shots", "depart", "nz_hold", "nz_peak")


HELO_OBS_DIM, HELO_MASK_DIM, HELO_BRANCHES = vb.HELO_OBS_DIM, vb.HELO_MASK_DIM, vb.HELO_BRANCHES
HELO_SCHEMA_HASH = vb.HELO_SCHEMA_HASH
HELO_RESULTS = ("time_s", "ret", "min_range", "exposed_s", "end", "armour", "teams", "fired", "hits", "seekers", "success")
HELO_ENDS = ("running", "shot down", "crashed", "success", "out of missiles", "time")


class HeloVecEnv:
    """the anti-armour helicopter mission (core/include/viper_helo_env.h) on the CPU; island=True flies over the Isle of Man"""

    def __init__(self, num_envs=64, level=2, island=True, seed=0):
        if island and vb.load_vmap(os.path.join(ROOT, "core", "data", "isle_of_man.vmap")) is None:
            raise FileNotFoundError("core/data/isle_of_man.vmap")
        n = self.num_envs = int(num_envs)
        self.observations = np.zeros((n, HELO_OBS_DIM), dtype=np.float32)
        self.masks = np.zeros((n, HELO_MASK_DIM), dtype=np.uint8)
        self.actions = np.zeros((n, HELO_BRANCHES), dtype=np.int32)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.terminals = np.zeros(n, dtype=np.uint8)
        self.truncations = np.zeros(n, dtype=np.uint8)
        self._h = vb.helo_create(n, int(level), bool(island), int(seed) & 0xFFFFFFFF, self.observations, self.masks, self.actions,
                                 self.rewards, self.terminals, self.truncations)

    def set_episodes(self, seeds):
        vb.helo_set_episodes(self._h, np.ascontiguousarray(seeds, dtype=np.uint32))

    def step(self, actions=None):
        if actions is not None:
            np.copyto(self.actions, actions, casting="unsafe")
        vb.helo_step(self._h)
        return self.observations, self.rewards, self.terminals, self.truncations

    def script(self, kind):
        """a scripted baseline's actions (0 idle, 1 fly in high, 2 pop-up), also left in self.actions"""
        vb.helo_script(self._h, int(kind))
        return self.actions

    def load_brain(self, path):
        if not vb.load_helo_brain(str(path)):
            raise ValueError(f"not a helicopter brain: {path}")

    def brain_actions(self):
        vb.helo_brain_actions(self._h)
        return self.actions

    def results(self):
        """(last finished episode per env [num_envs, 11] in HELO_RESULTS order, episodes finished [num_envs])"""
        out = np.zeros((self.num_envs, vb.HELO_RESULT_N), np.float32); n = np.zeros(self.num_envs, np.int32)
        vb.helo_results(self._h, out, n)
        return out, n


class ViperVecEnv:
    def __init__(self, num_envs=64, num_agents=1, scenario="mixed", curriculum=0, seed=0, num_threads=None):
        self.num_envs, self.num_agents = int(num_envs), int(num_agents)
        self.total_agents = self.num_envs * self.num_agents
        if isinstance(scenario, str):
            scenario = SCENARIOS[scenario]
        if num_threads is None:
            # two logical processors stay free for the caller's process: filling every one halves throughput on Windows
            num_threads = min(max(1, (os.cpu_count() or 1) - 2), max(1, self.num_envs // 4))
        n = self.total_agents
        self.observations = np.zeros((n, OBS_DIM), dtype=np.float32)
        self.masks = np.zeros((n, MASK_DIM), dtype=np.uint8)
        self.final_observations = np.zeros((n, OBS_DIM), dtype=np.float32)
        self.final_masks = np.zeros((n, MASK_DIM), dtype=np.uint8)
        self.final_privileged = np.zeros((n, PRIV_DIM), dtype=np.float32)
        self.actions = np.zeros((n, N_BRANCH), dtype=np.int32)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.terminals = np.zeros(n, dtype=np.uint8)
        self.truncations = np.zeros(n, dtype=np.uint8)
        self._h = vb.create(self.num_envs, self.num_agents, int(scenario), int(curriculum), int(seed) & 0xFFFFFFFF,
                            self.observations, self.masks, self.actions, self.rewards, self.terminals, self.truncations,
                            self.final_observations, self.final_masks, self.final_privileged, int(num_threads))

    def reset(self):
        vb.reset(self._h)
        return self.observations

    def step(self, actions=None):
        if actions is not None:
            np.copyto(self.actions, actions, casting="unsafe")
        vb.step(self._h)
        return self.observations, self.rewards, self.terminals, self.truncations

    def teacher_actions(self):
        """Scripted-tactician actions for every agent (observation + masks only)."""
        out = np.empty_like(self.actions)
        vb.autopilot_actions(self._h, out)
        return out

    def privileged(self):
        out = np.zeros((self.total_agents, PRIV_DIM), dtype=np.float32)
        vb.privileged(self._h, out)
        return out

    def metrics(self):
        out = np.zeros((self.num_envs, N_METRICS), dtype=np.float32)
        vb.metrics(self._h, out)
        return out

    def set_dr_scale(self, x, reset=False):
        vb.set_dr_scale(self._h, float(x), 1 if reset else 0)

    def set_episodes(self, seeds, level):
        vb.set_episodes(self._h, np.ascontiguousarray(seeds, dtype=np.uint32), int(level))

    def set_config(self, frame=1, obs_mode=0, commit=False, radar=False, crank=False, smooth_tau=0.0, reward_tau=40.0):
        vb.set_config(self._h, int(frame), int(obs_mode), int(commit), int(radar), int(crank), float(smooth_tau), float(reward_tau))

    def set_noise(self, wind=0.0, mass=0.0, pos_per_km=0.0, vel=0.0, gimbal_drop=0.0, latency=0):
        vb.set_noise(self._h, float(wind), float(mass), float(pos_per_km), float(vel), float(gimbal_drop), int(latency))

    def set_substeps(self, sub):
        vb.set_substeps(self._h, int(sub))

    def set_curriculum(self, level):
        vb.set_curriculum(self._h, int(level))

    def log(self):
        return vb.log(self._h)

    def ticks(self):
        return vb.ticks(self._h)

    # ---- league / external red control ----
    def set_red_envs(self, mask, profiles):
        vb.set_red_envs(self._h, np.ascontiguousarray(mask, dtype=np.uint8), np.ascontiguousarray(profiles, dtype=np.uint8))

    def red_obs(self):
        obs = np.zeros((self.num_envs, 4, OBS_DIM), dtype=np.float32)
        mask = np.zeros((self.num_envs, 4, MASK_DIM), dtype=np.uint8)
        valid = np.zeros((self.num_envs, 4), dtype=np.uint8)
        vb.red_obs(self._h, obs, mask, valid)
        return obs, mask, valid

    def set_red_actions(self, act):
        vb.set_red_actions(self._h, np.ascontiguousarray(act, dtype=np.int32))

    def scenario_of(self):
        return np.array(vb.scenario_of(self._h))

    # ---- the C99 neural pilot (the shipped weights, parity-tested against PyTorch) ----
    MODE_CAS = 5                     # viper_types.h: TAKEOFF_TRANSIT, LAND, ESCORT, ENGAGE_AIR, SEAD, CAS, RTB

    def use_brain(self, blue=True, red=False, script_cas=False, path=None):
        """fly the agents (blue: then step with brain_actions()) and/or the red jets with the C99 brain.  script_cas=True hands
        CAS runs to the scripted tactician, as the game does; False makes the brain fly every mission."""
        if blue or red:
            p = path or os.path.join(ROOT, "train", "checkpoints", "final", "viper_pilot.bin")
            if not vb.load_brain(p):
                raise FileNotFoundError(p)
        vb.set_pilots(self._h, bool(blue), bool(red), (1 << self.MODE_CAS) if script_cas else 0)

    def brain_actions(self):
        """the brain's actions for every agent (also left in self.actions, so step() with no argument flies them)"""
        vb.brain_actions(self._h)
        return self.actions

    # ---- real-world terrain ----
    def use_island(self, on=True, path=None):
        """fly combat episodes over the Isle of Man (core/data/isle_of_man.vmap, or another .vmap) from the next reset."""
        if on:
            p = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core", "data", "isle_of_man.vmap")
            if vb.load_vmap(os.path.normpath(p)) is None:
                raise FileNotFoundError(p)
        vb.set_vmap(self._h, bool(on))

    def set_separation(self, min_m=0.0, max_m=0.0):
        """BVR / WVR start separation, m, from the next reset (max 0 = the scenario's own range)"""
        vb.set_separation(self._h, float(min_m), float(max_m))

    def set_sam_doctrine(self, d=1, coast_s=0.0):
        """ground-defence bits (0 the original batteries): 1 no emission blink while guiding a missile and launches only
        inside the kinematic envelope, 2 missiles coast and reacquire for up to coast_s (0 = 8) s, 4 another battery
        tracking the same jet can take over guidance, 8 a longer-reach interceptor (about 70 s of flight, launches to
        40 km; the pilots' site-range cues follow it)"""
        vb.set_sam_doctrine(self._h, int(d), float(coast_s))

    def set_cas_start(self, offaxis_deg=0.0, inside_frac=0.0, eye_lo=0.0):
        """ground-attack training starts, from the next reset (all zero: the original episodes): a start heading up to
        offaxis_deg off the run-in, this share of jets starting inside the release distance, and each episode's visual
        range for ground units drawn from eye_lo..1 times normal"""
        vb.set_cas_start(self._h, float(offaxis_deg), float(inside_frac), float(eye_lo))

    def privileged_ext(self):
        """the privileged extension [total_agents, PRIVX_DIM] (critic only)"""
        out = np.zeros((self.total_agents, PRIVX_DIM), dtype=np.float32)
        vb.privileged_ext(self._h, out)
        return out

    # ---- ground-defence operators ----
    def set_sam_external(self, on=True):
        """the sites act on set_sam_actions / sam_brain_actions instead of their built-in logic"""
        vb.set_sam_external(self._h, bool(on))

    def set_defended_strike(self, sites=3, harms=2):
        """from the next reset: 1 to `sites` ground-defence sites around the convoy of each ground-attack episode, the
        attacking aircraft carrying `harms` anti-radiation missiles as well as bombs (0, 0 = off)"""
        vb.set_defended_strike(self._h, int(sites), int(harms))

    def set_sam_optics(self, range_m=20000.0):
        """each site's passive electro-optical tracker, range in metres (0 = none)"""
        vb.set_sam_optics(self._h, float(range_m))

    def sam_obs(self):
        """(observations [num_envs, SAM_AGENTS, SAM_OBS_DIM], masks [.., SAM_MASK_DIM]); observation value 30 = alive"""
        obs = np.zeros((self.num_envs, SAM_AGENTS, SAM_OBS_DIM), dtype=np.float32)
        mask = np.zeros((self.num_envs, SAM_AGENTS, SAM_MASK_DIM), dtype=np.uint8)
        vb.sam_obs(self._h, obs, mask)
        return obs, mask

    def sam_teacher(self):
        """the scripted doctrine's actions [num_envs, SAM_AGENTS, 4]: target slot, radar, launch, shutdown length"""
        out = np.zeros((self.num_envs, SAM_AGENTS, len(SAM_ACT_BINS)), dtype=np.int32)
        vb.sam_teacher(self._h, out)
        return out

    def set_sam_actions(self, act):
        vb.set_sam_actions(self._h, np.ascontiguousarray(act, dtype=np.int32))

    def sam_rewards(self):
        """each site's reward since the last call [num_envs, SAM_AGENTS]"""
        out = np.zeros((self.num_envs, SAM_AGENTS), dtype=np.float32)
        vb.sam_rewards(self._h, out)
        return out

    def load_sam_brain(self, path):
        if not vb.load_sam_brain(str(path)):
            raise ValueError(f"not a ground-defence brain: {path}")

    def sam_brain_actions(self):
        """every living site decides with the loaded C99 operator (call once per simulated second); returns the actions"""
        out = np.zeros((self.num_envs, SAM_AGENTS, len(SAM_ACT_BINS)), dtype=np.int32)
        vb.sam_brain_actions(self._h, out)
        return out

    # optional sensor physics (core/include/viper_rf.h, docs/PHYSICS_SOURCES.md)
    RF_DIFFRACTION, RF_RADAR, RF_JAMMING, RF_CLOUD, RF_ALL = 1, 2, 4, 8, 15

    def set_rf(self, flags=15, notch_ms=0.0, clutter_db=0.0, jam_blue_w=0.0, jam_red_w=0.0, sidelobe_db=0.0,
               cloud_base_m=0.0, cloud_top_m=0.0, cloud_beta=0.0, eccm_db=0.0):
        """flags: RF_* bits (0 the original sensors); jam_*_w: each side's noise-jammer power, W (0 silent); eccm_db: the
        radars' anti-jamming margin; every other zero means the default"""
        vb.set_rf(self._h, int(flags), float(notch_ms), float(clutter_db), float(jam_blue_w), float(jam_red_w),
                  float(sidelobe_db), float(cloud_base_m), float(cloud_top_m), float(cloud_beta), float(eccm_db))

    def set_terrain_los(self, on=True):
        """exact, curved-Earth terrain line of sight on every terrain from the next reset (the island always has it)"""
        vb.set_terrain_los(self._h, bool(on))

    # ---- uncertainty sweeps (train/uq_sweep.py) ----
    UQ_PARAMS = ("blue_jet_pk_mult", "red_jet_pk_mult", "sam_pk_mult", "blue_radar_range_mult", "red_radar_range_mult",
                 "sam_radar_range_mult", "blue_ir_range_mult", "red_ir_range_mult", "datalink_drop",
                 "wind_err", "mass_err", "pos_per_km", "vel_noise", "gimbal_drop", "latency")

    def set_uq(self, params):
        """params float32 [num_envs, 15] in UQ_PARAMS order (multipliers of 0 = 1); used from the next reset."""
        vb.set_uq(self._h, np.ascontiguousarray(params, dtype=np.float32))

    def kill_chain(self):
        """the last finished episode's kill-chain events per env: (events [num_envs, KC_MAX, 7] as t, kind, actor, subject,
        weapon, side, range m; counts [num_envs]).  kind: 1 detect, 2 launch, 3 hit, 4 miss, 5 kill.  side: 0 blue jet,
        1 red jet, 2 SAM, 255 unknown.  range -1 = unknown.  A count of KC_MAX means the log filled up."""
        out = np.zeros((self.num_envs, vb.KC_MAX, 7), dtype=np.float32)
        n = np.zeros(self.num_envs, dtype=np.int32)
        vb.kill_chain(self._h, out, n)
        return out, n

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

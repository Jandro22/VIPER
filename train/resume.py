"""resume.py - continuing a train_gpu_ppo.py run in a later session (for example across Slurm time limits).

A resume file holds the learner and its bookkeeping: policy, critic, optimiser, iteration and decision counters, training
time, curricula, prioritised level replay, the league and the random generators.  It does not hold the simulator: a resumed
run starts new episodes with new seeds and a cleared network memory, so it continues the run but does not reproduce an
uninterrupted one bit for bit.  There are no observation-normalisation statistics to store: the networks normalise inside
their layers, and those weights are part of the policy."""
import os
import signal

import numpy as np
import torch

KIND, VERSION = "viper-resume", 1
# options that fix the shape or meaning of the saved state: a resumed run must repeat them
FIXED = ("arch", "obs_mode", "width", "self_attn", "hidden_size", "blocks", "ext", "film", "ln_gru", "value_bins", "value_vmax",
         "priv_ext", "mission_values", "commit_head", "envs",
         "scenario", "level", "mix", "mixed_frac", "hz", "frame", "seed", "league", "opponent", "plr", "dr_per_mission", "imitate")
# options that may differ between sessions without a note
SESSION = ("resume", "config", "out", "log_jsonl", "session_iters", "save_every_minutes", "init")


def check_args(saved, now):
    """stop on a change to a FIXED option (or switching system identification or the randomisation curriculum on or off);
    return a line for every other changed option"""
    differ = [k for k in FIXED if k in saved and saved[k] != now.get(k)]
    if (saved.get("sysid_coef", 0) > 0) != (now.get("sysid_coef", 0) > 0):
        differ.append("sysid_coef")
    if (saved.get("dr_start") is None) != (now.get("dr_start") is None):
        differ.append("dr_start")
    if differ:
        raise SystemExit("--resume: these options differ from the saved run and cannot change: "
                         + ", ".join(f"{k} {saved.get(k)!r} -> {now.get(k)!r}" for k in differ))
    return [f"{k} {saved[k]!r} -> {now[k]!r}" for k in sorted(saved) if k in now and k not in SESSION and saved[k] != now[k]]


def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state()}


def set_rng_state(st):
    torch.set_rng_state(st["torch"])
    if st["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"][:torch.cuda.device_count()])
    np.random.set_state(st["numpy"])


def save(path, state):
    """written beside the target and renamed over it, so a job killed while saving leaves the previous file intact"""
    tmp = path + ".tmp"
    torch.save({"kind": KIND, "version": VERSION, **state}, tmp)
    os.replace(tmp, path)


def load(path, schema):
    ck = torch.load(path, map_location="cpu", weights_only=False)          # our own file: it holds numpy generator states
    if not isinstance(ck, dict) or ck.get("kind") != KIND:
        raise SystemExit(f"--resume: {path} is not a resume file (the trainer writes <out>_resume.pt; --init warm-starts from a policy)")
    if ck.get("version") != VERSION:
        raise SystemExit(f"--resume: {path} has version {ck.get('version')}, this trainer reads {VERSION}")
    if ck.get("schema") != schema:
        raise SystemExit(f"--resume: schema mismatch, file {ck.get('schema'):08x} vs interface {schema:08x}")
    return ck


class StopRequest:
    """SIGTERM, or SIGUSR1 where it exists (Slurm: --signal=B:USR1@<seconds>), asks the trainer to save and stop after the
    iteration it is on"""

    def __init__(self):
        self.reason = None
        self._old = {}
        for name in ("SIGTERM", "SIGUSR1"):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                self._old[sig] = signal.signal(sig, self._handle)
            except ValueError:                      # not on the main thread: signals cannot be caught here
                pass

    def _handle(self, signum, frame):
        self.reason = signal.Signals(signum).name
        # os.write, not print: the signal may arrive while a print is writing, and a buffered stream cannot be re-entered
        os.write(1, f"  >>> {self.reason}: saving and stopping after this iteration\n".encode())

    def restore(self):
        for sig, old in self._old.items():
            signal.signal(sig, old)
        self._old = {}

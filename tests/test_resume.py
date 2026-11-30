"""test_resume.py - train_gpu_ppo.py --resume (needs a CUDA GPU and viper_cuda_env; a few minutes).

A tiny version of the v3 recipe (every mission, league, imitation, per-mission curricula, learning-rate drops) is run and
  1. stopped with --session-iters: it must write a resume file and no _final.pt;
  2. resumed with nothing left to do: the file written back must hold the same learner, optimiser, curricula, league and
     random generators as the one read;
  3. resumed to the end: counters, optimiser steps and the league must carry on from where they stopped;
  4. stopped by a signal (SIGUSR1; on Windows SIGTERM raised inside the process);
  5. given changed options, a policy checkpoint, or --init with --resume: it must refuse.
usage: python tests/test_resume.py"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAINER = os.path.join(ROOT, "train", "train_gpu_ppo.py")
ENVS, T, ITERS, FIRST = 256, 32, 12, 6
PER_IT = ENVS * T
BASE = ["--config", "train/configs/v3_final.yaml", "--seed", "0", "--envs", str(ENVS), "--horizon", str(T), "--minutes", "60",
        "--total-steps", str(ITERS * PER_IT), "--eval-every", "3", "--eval-envs", "96", "--snapshot-every", "2", "--bc-iters", "2",
        "--critic-pretrain-iters", "1", "--dr-window", "8", "--dr-cooldown", "1", "--dr-thresh", "0.0", "--save-every-minutes", "0"]
fails = 0


def check(what, ok):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def train(extra, expect=0, base=BASE):
    r = subprocess.run([sys.executable, "-u", TRAINER] + base + extra, cwd=ROOT, capture_output=True, text=True)
    if (r.returncode == 0) != (expect == 0):
        print(r.stdout[-3000:], r.stderr[-4000:])
    return r


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def same(a, b, where="", out=None):
    """paths at which two saved states differ"""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            out.append(f"{where}: keys")
        for k in a.keys() & b.keys():
            same(a[k], b[k], f"{where}.{k}", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{where}: length")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]", out)
    elif torch.is_tensor(a):
        if not (torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)):
            out.append(where)
    elif isinstance(a, np.ndarray):
        if not np.array_equal(a, b):
            out.append(where)
    elif a != b:
        out.append(f"{where}: {a!r} != {b!r}")
    return out


def adam_steps(st):
    return sorted({int(s["step"]) for s in st["optimiser"]["state"].values()})


with tempfile.TemporaryDirectory(prefix="viper_resume_") as tmp:
    p = lambda name: os.path.join(tmp, name)

    # 1. stop part way
    r = train(["--out", p("a.pt"), "--session-iters", str(FIRST), "--log-jsonl", p("a.jsonl")])
    check("a session stopped with --session-iters exits cleanly", r.returncode == 0 and "stopped (--session-iters" in r.stdout)
    check("it writes a resume file and no _final.pt", os.path.exists(p("a_resume.pt")) and not os.path.exists(p("a_final.pt")))
    first = load(p("a_resume.pt"))
    check(f"the counters stop at iteration {FIRST}", first["it"] == FIRST and first["steps"] == FIRST * PER_IT)
    check("the run it saves has a league, per-mission curricula that have moved or collected results, and an optimiser state",
          len(first["league"]["archive"]) > 0 and len(first["optimiser"]["state"]) > 0 and
          any(len(c["history"]) > 1 or c["window"] for c in first["mission_curricula"].values()))

    # 2. round trip: resumed with its step budget already spent, nothing trains and the state is written back
    r = train(["--out", p("b.pt"), "--resume", p("a_resume.pt"), "--total-steps", str(FIRST * PER_IT)])
    check("a resume with nothing left to do finishes", r.returncode == 0 and os.path.exists(p("b_final.pt")))
    back = load(p("b_resume.pt"))
    keys = ("config", "model", "critic", "optimiser", "it", "steps", "best", "succ_hist", "plateau", "flat", "lr_mult", "rl_on",
            "curriculum", "mission_curricula", "replay", "replay_rng", "league", "rng", "radar_head")
    differ = same({k: first[k] for k in keys}, {k: back[k] for k in keys})
    check("the state read is the state written back" + (f": {differ[:6]}" if differ else ""), not differ)
    check("training time carries over", first["elapsed_s"] <= back["elapsed_s"] < first["elapsed_s"] + 120)

    # 3. carry on to the end
    r = train(["--out", p("a.pt"), "--resume", p("a_resume.pt"), "--log-jsonl", p("a.jsonl")])
    check("the resumed run finishes and writes _final.pt", r.returncode == 0 and os.path.exists(p("a_final.pt")))
    last = load(p("a_resume.pt"))
    check(f"it ends at iteration {ITERS} with {ITERS * PER_IT:,} decisions", last["it"] == ITERS and last["steps"] == ITERS * PER_IT)
    check(f"the optimiser's step count continues ({adam_steps(first)} -> {adam_steps(last)})",
          max(adam_steps(last)) > max(adam_steps(first)))
    check("the league archive keeps the earlier snapshots", len(last["league"]["archive"]) >= len(first["league"]["archive"]) and
          not same(first["league"]["archive"][0], last["league"]["archive"][0]))
    check("curricula only move forwards", all(last["mission_curricula"][k]["scale"] >= v["scale"] and
                                              last["mission_curricula"][k]["history"][:len(v["history"])] == v["history"]
                                              for k, v in first["mission_curricula"].items()))
    check("the learning-rate drop is applied after the resume", last["lr_mult"] < 1.0 and
          last["optimiser"]["param_groups"][0]["lr"] < first["optimiser"]["param_groups"][0]["lr"])
    with open(p("a.jsonl")) as f:
        its = [json.loads(line)["it"] for line in f if '"it"' in line and '"meta"' not in line]
    check(f"the log appends in order ({its})", its == sorted(its) and len(its) >= 2)

    # one mission with level replay and the single curriculum, which the recipe above does not use
    one = ["--scenario", "sead", "--envs", str(ENVS), "--horizon", str(T), "--minutes", "60", "--total-steps", str(40 * PER_IT),
           "--plr", "1", "--eval-every", "0", "--dr-start", "0.2", "--dr-window", "8", "--dr-cooldown", "1", "--dr-thresh", "0.0",
           "--teacher-coef", "0.5", "--save-every-minutes", "0.01"]
    r1 = train(["--out", p("c.pt"), "--session-iters", "5"], base=one)
    r2 = train(["--out", p("d.pt"), "--resume", p("c_resume.pt"), "--total-steps", str(5 * PER_IT)], base=one) if r1.returncode == 0 else r1
    ok = r2.returncode == 0 and os.path.exists(p("d_resume.pt"))
    if ok:
        c, d = load(p("c_resume.pt")), load(p("d_resume.pt"))
        differ = same({k: c[k] for k in keys}, {k: d[k] for k in keys})
        ok = not differ and c["replay"]["size"] > 0 and c["curriculum"] is not None and c["league"] is None
    check("level replay and the single curriculum survive the round trip" + ("" if ok or r2.returncode else f": {differ[:6]}"), ok)
    r3 = train(["--out", p("c.pt"), "--resume", p("c_resume.pt"), "--session-iters", "3"], base=one)
    check("and that run carries on", r3.returncode == 0 and load(p("c_resume.pt"))["it"] == 8)

    # 4. a signal
    args = ["--out", p("s.pt"), "--log-jsonl", p("s.jsonl"), "--total-steps", str(400 * PER_IT), "--eval-every", "0"]
    if os.name == "nt":                     # no signal can be sent to a Windows process: raise it from inside
        code = ("import os, signal, sys, threading, time; sys.path.insert(0, 'train')\n"
                "def watch():\n"
                f"    while not (os.path.exists({p('s.jsonl')!r}) and '\"it\":1,' in open({p('s.jsonl')!r}).read()): time.sleep(0.5)\n"
                "    signal.raise_signal(signal.SIGTERM)\n"
                "threading.Thread(target=watch, daemon=True).start()\n"
                "import train_gpu_ppo; train_gpu_ppo.main(sys.argv[1:])\n")
        r = subprocess.run([sys.executable, "-u", "-c", code] + BASE + args, cwd=ROOT, capture_output=True, text=True, timeout=900)
        out, rc, name = r.stdout + r.stderr, r.returncode, "SIGTERM"
    else:
        proc = subprocess.Popen([sys.executable, "-u", TRAINER] + BASE + args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        for line in proc.stdout:
            lines.append(line)
            if line.startswith("it    1 "):
                proc.send_signal(signal.SIGUSR1)
                break
        rest, _ = proc.communicate(timeout=900)
        out, rc, name = "".join(lines) + rest, proc.returncode, "SIGUSR1"
    ok = rc == 0 and f"stopped ({name})" in out and os.path.exists(p("s_resume.pt")) and not os.path.exists(p("s_final.pt"))
    if not ok:
        print(out[-4000:])
    check(f"{name} saves and stops the run", ok and 1 <= load(p("s_resume.pt"))["it"] < 400)

    # 5. refusals
    r = train(["--out", p("r.pt"), "--resume", p("a_resume.pt"), "--envs", str(2 * ENVS)], expect=1)
    check("a changed environment count is refused", r.returncode != 0 and "cannot change" in r.stderr)
    r = train(["--out", p("r.pt"), "--resume", p("a_final.pt")], expect=1)
    check("a policy checkpoint is not a resume file", r.returncode != 0 and "not a resume file" in r.stderr)
    r = train(["--out", p("r.pt"), "--resume", p("a_resume.pt"), "--init", p("a_final.pt")], expect=1)
    check("--resume with --init is refused", r.returncode != 0 and "give one of them" in r.stderr)

print("TRAINING RESUME:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

"""test_sam_train.py - the ground-defence operator's whole path at a tiny budget (needs the Python binding and the CUDA env):
imitation and PPO iterations on the defended ground attack, --resume (and its refusal of changed options), the
exported .bin in the C99 runtime against PyTorch, and an evaluation through the CPU simulator.  It checks that the path
works, not that anything is learned.
usage: python tests/test_sam_train.py"""
import json
import os
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
tmp = tempfile.mkdtemp(prefix="vsamt_")
out, log = os.path.join(tmp, "sam_ew.pt"), os.path.join(tmp, "sam.jsonl")
resume_file, brain = os.path.join(tmp, "sam_ew_resume.pt"), os.path.join(tmp, "sam_ew.bin")
fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)


def run(args, limit=75):
    return subprocess.run([sys.executable, "-u"] + args, cwd=ROOT, capture_output=True, text=True, timeout=limit)


train = [os.path.join("train", "train_sam.py"), "--config", os.path.join("train", "configs", "sam_ew.yaml"), "--blue", "mix", "--envs", "128",
         "--horizon", "24", "--bc-iters", "2", "--minibatches", "4", "--out", out, "--log-jsonl", log, "--total-decisions", "0",
         "--minutes", "0"]
r = run(train + ["--iters", "100", "--session-iters", "3"])
print("\n".join(r.stdout.splitlines()[-6:]))
check(r.returncode == 0 and all(os.path.isfile(p) for p in (out, resume_file, brain)),
      f"two imitation and one PPO iteration, files written (exit {r.returncode})")
if r.returncode != 0:
    print(r.stderr[-3000:]); sys.exit(1)
rows = [json.loads(x) for x in open(log)]
check([x["phase"] for x in rows] == ["bc", "bc", "ppo"] and rows[-1]["decisions"] > 1000,
      f"{rows[-1]['decisions']:.0f} living-site decisions, phases {[x['phase'] for x in rows]}")
check(rows[0]["pg"] < 5.0 and rows[1]["pg"] < rows[0]["pg"] and rows[0]["agree_teacher"] > 0.9,
      f"the doctrine's actions are legal and imitated (loss {rows[0]['pg']:.3f} -> {rows[1]['pg']:.3f}, executed agreement "
      f"{rows[0]['agree_teacher']:.3f})")
first = torch.load(out, map_location="cpu", weights_only=False)

r = run(train + ["--iters", "4", "--resume", resume_file])
second = torch.load(out, map_location="cpu", weights_only=False) if r.returncode == 0 else first
check(r.returncode == 0 and "resumed at iteration 3" in r.stdout and second["it"] == 4 and second["decisions"] > first["decisions"],
      f"--resume continues at iteration 3 and stops at 4 (exit {r.returncode})")
if r.returncode != 0:
    print(r.stderr[-3000:])
r = run(train + ["--iters", "5", "--resume", resume_file, "--hidden", "128"])
check(r.returncode != 0 and "cannot change" in r.stderr + r.stdout, "--resume refuses a different network")

r = run([os.path.join("tests", "test_sam_nn.py"), out])
print("\n".join(x for x in r.stdout.splitlines() if x.startswith("[") and "rejected" not in x))
check(r.returncode == 0 and "SAM C99 PARITY: PASS" in r.stdout, "the trained checkpoint, exported, is the same operator in C99")
if r.returncode != 0:
    print(r.stdout[-2000:], r.stderr[-2000:])
r = run([os.path.join("train", "eval_sam.py"), "--brain", brain, "--episodes", "32", "--operators", "ambush,neural"])
print(r.stdout.strip())
check(r.returncode == 0 and r.stdout.count("neural   vs") == 2 and r.stdout.count("ambush   vs") == 2,
      "evaluation of the ambush rule and the operator against the scripted and the shipped neural pilot")
if r.returncode != 0:
    print(r.stderr[-3000:])
print("SAM TRAINING PATH:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

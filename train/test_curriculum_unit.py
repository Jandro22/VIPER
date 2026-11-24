"""Pure-python unit test (no simulator DLLs): dr_scale ramp logic, PLR staleness decay, and `--help` of both trainers.
usage: python train/test_curriculum_unit.py"""
import contextlib, io, os, runpy, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dr_curriculum import DrCurriculum
from plr import PrioritizedLevelReplay

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


# ---- 1. ramp logic ----
c = DrCurriculum(start=0.0, end=1.0, step=0.25, thresh=0.7, window=1000, cooldown=5)
for it in range(1, 30):
    c.observe(200, 100)                                  # 50% success: never advances
    assert c.maybe_advance(it) is None
check("no advance while success <= threshold", c.scale == 0.0 and c.rate < 0.7)
c.observe(1000, 900)
first = c.maybe_advance(40)
check("advances by one step once the full window exceeds the threshold", first == 0.25, f"(got {first})")
check("window restarts after a step", c.episodes == 0)
c.observe(1000, 950)
check("cooldown blocks an immediate second step", c.maybe_advance(41) is None)
check("... then it steps after the cooldown", c.maybe_advance(46) == 0.5)
seen = [0.0, 0.25, 0.5]
for it in range(60, 400, 10):
    c.observe(1000, 950)
    v = c.maybe_advance(it)
    if v is not None: seen.append(v)
check("ramp is monotone, saturates at dr_end and never exceeds it", seen == [0.0, 0.25, 0.5, 0.75, 1.0] and c.scale == 1.0, f"(steps {seen})")
check("no step beyond dr_end", (c.observe(5000, 5000), c.maybe_advance(1000))[1] is None)
d = DrCurriculum(0.0, 0.3, 0.1, 0.7, 500, 0)
d.observe_cumulative(100, 90); d.observe_cumulative(700, 600)                # cumulative counters: 600 episodes, 510 wins after the first call
check("cumulative-counter bookkeeping", d.episodes == 600 and abs(d.rate - 0.85) < 1e-9, f"(eps {d.episodes}, rate {d.rate:.3f})")
try:
    DrCurriculum(0.5, 0.2, 0.1); bad = False
except ValueError:
    bad = True
check("rejects start > end", bad)

# ---- 2. PLR priority decay ----
plr = PrioritizedLevelReplay(capacity=512, fresh_fraction=0.1, seed=1)
rng = np.random.default_rng(0)
old_seeds = set(int(x) for x in rng.integers(1, 1 << 24, 200))
for sd in old_seeds:
    for _ in range(3): plr.observe(sd, 2, rng.random() < 0.5)                # frontier-ish (weight ~ max)
seeds, _ = plr.sample(4000, 2)
share_before = np.mean([int(s) in old_seeds for s in seeds])
plr.decay_for_new_dr()
new_seeds = set(int(x) for x in rng.integers(1 << 24 - 1, (1 << 24) - 1, 40)) - old_seeds
for sd in new_seeds:
    for _ in range(3): plr.observe(sd, 2, rng.random() < 0.5)
seeds, _ = plr.sample(4000, 2)
share_after = np.mean([int(s) in old_seeds for s in seeds]); share_new = np.mean([int(s) in new_seeds for s in seeds])
check("PLR replays far fewer stale (old-dr) seeds after decay", share_after < 0.6 * share_before and share_new > 0.3,
      f"(old-seed share {share_before:.2f} -> {share_after:.2f}, new-seed share {share_new:.2f})")
sd0 = next(iter(old_seeds)); slot = plr.lookup[(sd0 & 0xFFFFFF, 2)]
plr.observe(sd0, 2, True)
check("re-observing a stale seed restarts its statistics at the new frontier", plr.visits[slot] == 1 and plr.success[slot] == 1.0 and plr.epoch[slot] == plr.dr_epoch)
plr2 = PrioritizedLevelReplay(capacity=512, seed=2).load_state_dict(plr.state_dict())
check("state_dict round-trip keeps dr epochs", plr2.dr_epoch == plr.dr_epoch and (plr2.epoch == plr.epoch).all())
old_style = plr.state_dict(); [old_style.pop(k) for k in ("epoch", "dr_epoch", "stale_weight")]
plr3 = PrioritizedLevelReplay(capacity=512, seed=3).load_state_dict(old_style)
check("loads checkpoints saved before the epoch field existed", plr3.dr_epoch == 0)

# ---- 3. --help of both trainers (stub the C extension so no DLL is needed) ----
try:
    import viper_binding  # noqa: F401
except Exception:
    stub = types.ModuleType("viper_binding"); stub.build_id = lambda: "stub"; stub.OBS_DIM = 289; stub.ACT_BINS = [11, 11, 7, 5, 2, 5, 4]
    stub.ACT_BRANCHES = 7; stub.PRIV_DIM = 16
    sys.modules["viper_binding"] = stub
for script in ("train_gpu_ppo.py", "train_gate.py"):
    buf = io.StringIO(); code = None
    old_argv = sys.argv; sys.argv = [script, "--help"]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(os.path.join(HERE, script), run_name="__main__")
    except SystemExit as e:
        code = e.code
    finally:
        sys.argv = old_argv
    out = buf.getvalue()
    check(f"{script} --help exits 0 and lists the dr_scale flags", code == 0 and all(f in out for f in ("--dr-start", "--dr-end", "--dr-step", "--dr-thresh", "--dr-window")))
print("CURRICULUM UNIT TESTS:", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

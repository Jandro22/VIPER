"""test_war_equivalence.py - the war environment on the GPU against the CPU, and its determinism (needs the CUDA war
library).

  1. Same state (the gate): every tick the whole device state is copied to the host, both sides take that one tick, and every
     array is compared.  The host runs the same generated source compiled by the host compiler with its own libm.
  2. Determinism: two device runs from the same state are identical byte for byte.
  3. Free running: from the same start, host and device positions stay close.
usage: python tests/test_war_equivalence.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from gpu_war import War  # noqa: E402

fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)


for profile, envs, units, ticks in (("train", 32, 150, 600), ("theater", 2, 1200, 200)):
    war = War(profile, envs, units, seed=7)
    start, used = war.positions(0)
    values, floats, ints, worst = war.compare(ticks, 1e-2)
    allow = max(4, int(2e-6 * values))
    check(floats <= allow and ints <= allow,
          f"{profile}: {ticks} same-state ticks of {envs} environments, {war.entities} places each: {values:,} values compared, "
          f"{floats} floats apart by more than 0.01, {ints} integers differ (allowed {allow} each), largest difference {worst:.2e}")
    now, _ = war.positions(0)
    moved = int((np.hypot(*(now - start)[used, :2].T) > 5.0).sum())
    check(used.sum() >= 0.9 * units and moved > used.sum() // 4, f"{profile}: {int(used.sum())} units, {moved} have moved")
    differ = war.determinism(300)
    check(differ == 0, f"{profile}: two device runs of 300 ticks from the same state differ in {differ} bytes of {war.state_bytes:,}")
    war.close()

# free running from one start: the device and the host copy each fly a minute on their own
war = War("train", 4, 150, seed=11)
war.run(600)
war.run(600, on_host=True)
apart = []
postures = 0
for env in range(4):
    dev, used = war.positions(env)
    host, _ = war.positions(env, on_host=True)
    apart.append(np.hypot(*(dev - host)[used, :2].T))
    postures += int((dev[used, 3] != host[used, 3]).sum())
apart = np.concatenate(apart)
check(float(np.quantile(apart, 0.99)) < 1.0 and postures <= max(2, len(apart) // 100),
      f"free running for a minute: 99 % of {len(apart)} units within {np.quantile(apart, 0.99):.2e} m of the host's, "
      f"largest {apart.max():.2e} m, {postures} postures differ")
war.close()
print("WAR CPU/GPU EQUIVALENCE:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)

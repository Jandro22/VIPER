"""bench_war.py - ticks per second of the war environment (sprint B1: movement, signatures, cover, world state, grid; no
sensors, weapons, flight models or policies yet) on the GPU, and on one CPU thread for comparison.
usage: python tests/bench_war.py [seconds_per_case=3]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from gpu_war import War  # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0


def case(profile, envs, units, on_host=False):
    war = War(profile, envs, units, seed=3)
    war.run(10, on_host)
    ticks, taken, chunk = 0, 0.0, 5 if on_host else 50
    while taken < SECONDS:
        taken += war.run(chunk, on_host)
        ticks += chunk
    placed = int(war.positions(0, on_host=True)[1].sum())
    stages = "" if on_host else "; ms per tick: " + ", ".join(
        f"{name} {ms:.2f}" for name, ms in zip(("world", "units", "munitions", "grid"), war.profile(50)))
    env_ticks = envs * ticks / taken
    print(f"{'CPU, 1 thread' if on_host else 'GPU':13s} {profile:7s} {envs:5d} environments x {placed:5d} units: "
          f"{ticks / taken:8.1f} ticks/s ({ticks / taken / 10:6.1f} x real time), {env_ticks:11,.0f} environment ticks/s, "
          f"{env_ticks * placed / 1e6:8.1f} M unit ticks/s; state {war.state_bytes / 1e6:.0f} MB + map {war.map_bytes / 1e6:.0f} MB"
          f"{stages}",
          flush=True)
    war.close()


case("train", 4096, 150)
case("train", 1024, 150)
case("theater", 64, 1200)
case("theater", 1, 1200)
case("train", 16, 150, on_host=True)
case("theater", 1, 1200, on_host=True)

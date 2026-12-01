# Agent rules for this repository

## Velocity

### Proceed on a green light

- When the bar set for a feature is met (for example, the new behaviour beats the do-nothing baseline), queue the Falcon
  run in the same turn and keep working. Do not stop to ask for further confirmation sweeps.
- Never leave local work idle while Falcon trains: submit the jobs, then start the next local milestone.
- Still ask when the bar is not met, when a registered gate or its threshold would change, or when an action deletes,
  publishes or overwrites something.

### Two testing tiers

- Dev loop, under 15 s: while building a feature, compile the CPU core and run only the targeted test (`test_sam`,
  `test_rf`, `test_helo`, ...): `tools/dev_test.ps1 <test>`. Do not touch CUDA, the viewer or the release build until the
  logic and numbers are settled.
- Milestone gate, once, before the push: the C tests, the CUDA build and CPU/GPU match, C99 parity, the bit-identical
  default trace if the core changed, and the viewer and release builds with their self-test.

### Pre-registration

- `train/prereg.yaml` changes only when a formal multi-seed benchmark recipe is locked, or when an interface value it pins
  changes (`tests/test_iface_pin.py`). Record exploratory tuning and bug fixes in commit messages, including the measure of
  an exploratory cluster run before it starts.
- A registered gate is still never loosened without an amendment and fresh evaluation seeds.

## Execution and compute discipline

These rules apply to every coding agent working here. They exist so that wall-clock time is not spent waiting.

### Remote CI

- Never wait on GitHub Actions. Do not poll, sleep, or hold a commit, a push or a final report for a remote job.
- Run the fast local checks, push, and move on or report. Look at CI status only on a later turn, and only if asked.
- Make local commits as needed, then push once at the end of a milestone. Back-to-back pushes cancel each other's CI runs.

### ARC (Slurm) jobs

- Submit and move on: never block on a Slurm job, whether it is training, a sweep or `build_test`. Report the job IDs and
  run folders, and read their results only on a later turn.
- A quick one-off look (queued, running or failed at start) is fine; polling or sleeping until a job ends is not.

### Local compute on the laptop

- No single test, sweep, diagnostic or training smoke run may exceed 90 seconds of wall-clock time without the user's
  explicit approval.
- Use small local budgets (64 to 128 episodes or seeds) to verify code paths and directional signals.
- Runs of 512 to 2048 seeds or more, long parameter-recovery runs and multi-minute training belong in ARC Slurm jobs
  (`scripts/arc/`).

### Unattended processes

- Give every executable a hard timeout and its non-interactive flags. Never start a GUI binary or a long test without
  them: for example `VIPER.exe --selftest <report path>`, never `--selftest` alone, which opens the game.

### Background jobs

- If a command will take more than about 60 seconds, do independent work in parallel.
- When everything else is done, do not hold the final report for an optional long run: make it smaller or move it to ARC.

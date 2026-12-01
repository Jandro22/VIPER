# Agent rules for this repository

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

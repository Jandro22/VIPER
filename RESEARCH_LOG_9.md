# Research Cycle 9: duplicate HARMs, why the SEAD clone collapsed, and PPO v5

**Headline.** The clone collapse is explained and largely repaired (behaviour cloning at DR 1: 19.2 % → 63.9 %), and holding fire on covered sites restores flat-world performance.
The **90 % bar was not reached**: PPO v5 wins 95.3 % flat (final checkpoint) but **67.5-67.8 % at DR 1**, against 94.4 % for the scripted pilot, and PPO added only about 4 points to the clone.
Protocol: first-episode, 3 seeds × 120 episodes, greedy. Checkpoints/logs are local artifacts. The simulator changed again (pilot and observation), so compare within this log.

## 1. Forensics before editing

### PPO v4 after iteration 60 (`honest_sead_ppo_v4.jsonl`)
| it | fresh eval | train success | entropy | approx KL | MC EV | GAE-target EV | lr | aux loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | - | 0.000 | 4.64 | 1.1e-5 | 0.00 | 0.43 | 4e-5 | - |
| 30 | - | 0.535 | 4.55 | 9.1e-4 | 0.65 | 0.90 | 4e-5 | 0.073 |
| 60 | 0.650 | 0.544 | 4.65 | 4.8e-4 | 0.48 | 0.97 | 4e-5 | 0.076 |
| 120 | 0.590 | 0.568 | 4.20 | 2.1e-4 | 0.48 | 0.97 | 4e-5 | 0.052 |
| 180 | 0.578 | 0.613 | 3.65 | 2.3e-4 | 0.58 | 0.98 | 4e-5 | 0.044 |
| 240 | 0.625 | 0.631 | 3.49 | 7.7e-4 | 0.53 | 0.98 | 4e-5 | 0.043 |
| 290 | 0.625 | 0.646 | 3.47 | 1.3e-3 | 0.66 | 0.98 | 4e-5 | 0.048 |

Clip fraction was not logged then (it is now). No entropy collapse, the moving KL anchor refreshed five times, and updates were far below `target_kl` 0.02, i.e. small. The evals are flat within their ±2 % noise.
v5 therefore raised lr to 1e-4 - **which did not remove the plateau** (section 4), so small steps were not the binding constraint.

### Why BC3 collapsed
* **Hidden pilot state**: the teacher read an attack/egress latch and a missile-break direction latch (both inside the autopilot, updated only when the teacher was queried), and knew which sites already had a HARM coming. None was in `obs`.
* **`bc_gpu.py`**: hidden state is carried correctly (no truncation bug beyond the 16-step BPTT window), but all 4096 envs started together, so a 90 s run saw one synchronised pass through the mission while the learning rate decayed.
* **Rare fire label** (found later, from the trace of the repaired clone): the teacher squeezed the trigger only for the half second before each launch. A greedy clone almost never fired (5 HARMs in 200 episodes).
* Hypothesis **refuted**: querying the teacher writes `JetState.target`, which the observation shows. `train/diag_teacher_leak.py`: BC3 18.8 % with and without the query (the environment designates a target itself).
* DAgger β was lowered 0.35 → 0.15 together with the other changes; its own effect is unknown.

## 2. Changes
* **Hold fire** (`viper_weapons.c`): a site with a friendly HARM on the way is never selected; if every eligible site is covered the launcher refuses; it frees up when that missile is gone.
* **Observation** (`OBS_DIM` stays 289): SAM entity slot feature 13 (speed, always 0 for a site) = friendly HARM inbound; ownship `p[34]` = attack/egress cue and `p[35]` = missile-break direction in SEAD (the runway glideslope/localizer cues there meant nothing). Both latches are now environment state, updated every step.
* **Teacher** (terrain worlds): holds the trigger whenever a radiating site is in the cone and within 45 km; fire control decides. Its score is unchanged (94.4 % at DR 1).
* `bc_gpu.py --desync-steps 1200` (teacher pre-roll with staggered resets).
* `diagnose_outcomes.py` now uses the first-episode protocol. **All outcome tables in cycles 3-8 used completion counting, which over-weights short episodes.**
* Trainer: clip fraction in the log; `--critic-mc-dr0-frac`.

## 3. Causal effect of holding fire (same `honest_sead_ppo_v4` weights, no retraining, no observation change yet)
| win %, DR 0 / 0.5 / 1 | before | hold fire only |
|---|---:|---:|
| PPO v4 | 70.8 / 70.0 / 68.1 | **88.1 / 83.1 / 66.7** |
| scripted | 89.4 / 91.7 / 94.4 | 97.5 / 95.8 / 94.4 |
| BC3 | 80.8 / 50.6 / 19.2 | 83.9 / 51.1 / 19.2 |

Duplicate HARMs cost 17 points flat and 13 at DR 0.5, and **nothing at DR 1** - the DR-1 plateau has another cause. In v4's DR-1 timeouts afterwards, 66 % of refused trigger ticks were "radiating site outside the 45° cone" and only 3 % "no HARM left".

## 4. Training

### Behaviour cloning: sequential ablation (each a single run, so shares are indicative)
| clone | what changed from the row above | DR 0 / 0.5 / 1 | DR-1 deaths |
|---|---|---:|---|
| BC3 (90 s) | cycle-8 setup | 83.9 / 51.1 / 19.2 | terrain 26 %, SAM 9 %, timeout 44 % (old protocol) |
| 150 s, `p[34]` + inbound flag + desync + β 0.15 | terrain deaths vanish, SAM deaths appear | 97.5 / 50.0 / 3.3 | terrain 2 %, SAM 62 %, timeout 34 % |
| + break-direction cue `p[35]` | no improvement | 94.2 / 47.8 / 0.3 | terrain 3 %, SAM 53 %, timeout 44 % |
| + held trigger = **`honest_sead_bc4`** | the clone now fires | **94.2 / 81.4 / 63.9** | terrain 1 %, SAM 19 %, timeout 17 % |

The DR-1 target for BC4 (≥ 65 %) was missed by about one point.

### MC critic pre-training
2048 complete-episode envs (70 % DR 1, 30 % flat), 4.8 M valid steps: held-out MC EV **−0.018 → 0.530** (target ≥ 0.55 **missed**). Only 1 289 updates fitted into the 63 s here against 8 000-17 000 in earlier runs; I did not find out why.

### PPO v5
4096 × 32, 2 epochs, kl-frac 1.0, kl 0.005 (anchor every 40 it), lr 1e-4, γ 0.999, no timeout bootstrap, no PLR, S&P off, 30 % flat envs; 6.5 min, **35.3 M steps**.
Fresh DR-1 evals: 66.4, 66.0, 68.6, 64.1 %. Entropy 4.07 → 2.34, approx KL 3e-3 → 7e-4, clip fraction 0.044 → 0.007, MC EV 0.48-0.67: still a plateau.

### Unbiased SEAD table (win %)
| policy | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| scripted | 97.5 ± 1.7 | 95.6 ± 3.4 | **94.4 ± 1.7** |
| BC4 | 94.2 ± 1.7 | 81.4 ± 2.7 | 63.9 ± 1.7 |
| PPO v5 best (`honest_sead_ppo_v5.pt`) | 91.7 ± 2.9 | 83.3 ± 5.5 | 67.5 ± 3.0 |
| PPO v5 final (`..._final.pt`) | **95.3 ± 1.7** | 85.6 ± 4.9 | 67.8 ± 2.5 |

DR 0 ≥ 95 % is met by the final checkpoint only (and within noise of BC4); DR 1 ≥ 90 % is **not met**.

### DR-1 outcomes (400 episodes, first-episode protocol)
| | win | terrain | SAM kill | timeout |
|---|---:|---:|---:|---:|
| scripted | 93.5 | 0.2 | 3.2 | 3.0 |
| PPO v5 best | 66.0 | 7.5 | 19.0 | 7.5 |

The remaining gap is mostly survival: the policy's HARM shots are almost as good as the teacher's (trace: 163 kills / 85 misses / 20 terrain vs 200 / 82 / 6; no duplicate launches for either) but it dies in 28 % of episodes against 1 %.

## 5. Gates and acceptance
* `test_physics_sanity`, `test_weapons` (8/8 flat + DR), `test_bvr_recommit` (30 / 61 / 2), `test_cuda_env_equivalence`, `test_terrain_los`, `test_random_floor`: PASS. Random SEAD 1.7 / 0.8 % (floor test), 0.3 / 1.5 / 1.2 % at DR 0 / 0.5 / 1 over 3 × 200: hold-fire did not raise it. Flat CAS 96.7 %, WVR 61.4 % unchanged.
* C99 `honest_sead_ppo_v5.bin`: max error 3.8e-6, 300/300 greedy actions. CPU vs GPU: 90.7/88.6, 80.0/78.7, 64.6/64.8 → ≤ 2.1 pts (PASS).
* MoE: token routing UNIFORM; task block SPECIALISED in training (eff 3.05, half the experts active, entropy 0.94); SEAD probe task3 0.73 (eff 2.37), scenario dependence 0.22 TV (token 0.03). A SEAD-only net, so no multi-task claim.

## 6. Next
1. Attack SAM survival at DR 1: measure what the teacher does in the 20 s after a launch warning that the policy does not (break timing, altitude, egress), then either a denser defence signal or DAgger focused on those frames (β on warning states only).
2. A longer / larger BC run: it was still improving the accuracy of roll (0.63) and pitch (0.82) when the 150 s ended.
3. Do not roll the recipe onto WVR/BVR yet: it has not passed its own SEAD bar.

## 7. Watch it fly
```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/honest_sead_ppo_v5.bin --scenario sead --level 2
```

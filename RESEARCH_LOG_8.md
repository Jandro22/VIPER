# Research Cycle 8: why DR-1 SEAD timed out, the fixes, and PPO v4

**Headline.** The DR-1 timeouts were mostly a simulator problem: HARMs flew into terrain and a quarter of the episodes could not be won. After the fixes the *scripted* pilot wins 94 % at DR 1 (was 25.6 %).
PPO v4 lifts the behaviour-cloned policy from **19.2 % to 68.1 %** at DR 1, but it stays **26 points below the new scripted pilot**, and DR 0 fell to 70.8 % (target > 95 % not met).
Numbers from cycles 1-7 on SEAD are not comparable with this cycle (the simulator changed). Protocol: first-episode, 3 seeds × 120 episodes, greedy. Checkpoints/logs are local artifacts.

## 1. Forensic trace (`tests/trace_sead.c`, before any code change; 400 DR-1 episodes per pilot, level 2)
Ten timed-out episodes per pilot are printed per line by the tool; aggregates:

| | scripted | `honest_sead_ppo_v3` |
|---|---:|---:|
| timeouts (of 400) | 150 | 173 |
| HARM shots ending in terrain (all episodes) | 369 of 474 (**78 %**), on average 15.2 km short of the site | 361 of 454 (**80 %**), 14.3 km short |
| kill rate, clear / masked LOS at launch | 61 % / 4 % | 48 % / 5 % |
| episodes with fewer HARMs than sites | **23.8 %** (win rate 0 %) | **26.0 %** (0 %) |
| timeouts with 0 / 1 / 2 / 3 HARMs fired | 30 / 48 / 39 / 33 | 45 / 44 / 47 / 37 |
| in timeouts: a site radiating / terrain-clear / both (share of ticks) | 67 / 78 / 51 % | 68 / 53 / 35 % |
| site present in the observation | 67 % (= only while radiating) | 68 % |
| refused launch requests: picked site silent / off-axis | 49 % / 49 % | 36 % / 60 % |
| site siting: ring points with line of sight / height of surrounding terrain over the site | 49 % / +35 m | 49 % / −4 m |
| closest approach, peak AGL | 17.5 km, 14.9 km | 22.8 km, 10.5 km |

Answers to the questions asked:
* **HARMs**: most timeouts did fire; the shots hit terrain. The launch is allowed through terrain (ESM tracks any radiating site) and the missile flew a straight proportional-navigation line from ~2 km AGL at ~36 km.
* **Observation**: a silent site vanished from the entity slots entirely (it was visible exactly while radiating); a terrain-masked but radiating site stayed visible. Only the pre-briefed area waypoint remained.
* **Siting**: sites are *not* sitting in deep bowls (mean pit ≈ 0 m, ~half of the ring points see the radar), so siting was **not** changed. EMCON gaps are already bounded (3-14 s), so they were not changed either.
* **0.4 s dwell**: not the blocker (1-2 % of refused ticks).
* **Two more causes**: insufficient loadouts (random draw: 12 % of DR episodes had no HARM at all), and the scripted pilot zooming to ~15 km (its altitude hold cannot push below 0.8 g after a missile break), which puts the site more than 45° below the nose. The launcher also picked the *nearest* site even when it was ineligible and another was valid (2.5 k ticks).

## 2. Fixes (`core/`)
| fix | confirmed by |
|---|---|
| HARM **loft** in terrain worlds: steer at a point above the site, height 0.35 × (ground range − 1.5 km), capped 6 km; no seeker-cone drop while lofting. Flat world unchanged | 78-80 % terrain impacts |
| every DR SEAD episode carries at least (sites + 1) HARMs (RNG draws unchanged) | 24-26 % unwinnable |
| site selection only among **eligible** sites; emitter memory: launchable for 3 s after the radar goes silent | refused-while-another-valid, silent refusals |
| pre-briefed site positions stay in the observation when silent (RWR flag reads 0) | site vanishing |
| scripted pilot (terrain worlds only): flight-path-angle hold that can push over, attack the nearest site without a HARM on the way, shoot when eligible, egress inside 14 km and re-attack from 30 km, level notch against SAMs | zoom to 15 km, off-axis loiter |

After the fixes (scripted trace): terrain 10 of 284 HARM shots (3.5 %), timeouts 13 of 400, no unwinnable episodes. I did not ablate the fixes one by one, so their individual shares of the improvement are unknown.

### Reward (SEAD)
Timeout with sites standing and the jet alive −0.75; urgency −0.0002/tick (on top of the global −0.0003); missile-defeat bonus +0.05, at most twice; first HARM per site +0.15; SAM kill +1.0; mission win +1.2; reward upper clamp for SEAD raised to 2.5 (kill and win land on the same tick).
Two trainer changes were needed for the timeout penalty to be visible at all: `gamma` 0.999 (0.995^3000 ≈ 3e-7) and `bootstrap_timeouts: false` (otherwise V(final state) replaces the end of mission). Both are in `honest_sead_v4.yaml`.

## 3. Integrity gates
`test_physics_sanity` PASS, `test_weapons` 8/8 flat + DR, `test_cuda_env_equivalence` PASS, `test_terrain_los` PASS, `test_bvr_recommit` PASS (30 / 61 / 2, unchanged), `test_random_floor` PASS: random SEAD 1.7 % flat / 0.8 % DR 1 (separate 3 × 200 run: 0.3 / 1.5 / 1.2 % at DR 0 / 0.5 / 1), random CAS 0 %, WVR 10.3 / 6.1 %. Flat scripted CAS 96.7 % and WVR 61.4 % unchanged; `test_scenarios` SEAD 34/40.

Scripted SEAD after the fixes: **89.4 / 91.7 / 94.4 %** at DR 0 / 0.5 / 1 (before: 90.8 / 65.6 / 25.6); DR-1 timeout rate **2.2 %** (was 37.5 %), terrain 0, shot down 1.8 % (400 episodes).

## 4. Training
* BC (`honest_sead_bc3`, 90 s, DR ∈ [0, 1], 10.4 M frames): accuracy 0.85.
* MC critic pre-training: 2048 complete-episode envs (80 % DR 1, 20 % flat), 4.4 M valid steps, 63 s: held-out Monte-Carlo EV **−0.068 → 0.572** (target ≥ 0.55 met).
* PPO v4: 4096 × 32, 2 epochs, kl-frac 1.0, kl 0.005 (anchor every 40 it), S&P off, **no PLR** (the replay pool would mix seeds between the flat and DR envs; my choice), 20 % of envs held at dr 0 (`--dr0-frac 0.2`), 7 min, **38.4 M steps**.
* Fresh-seed DR-1 evals: 65.0, 59.0, 57.8, 62.5 %. The best checkpoint is again the first eval (iteration 60); the run did not improve after it.

### Unbiased SEAD table (win %)
| policy | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| scripted (new) | 89.4 ± 1.9 | 91.7 ± 0.8 | **94.4 ± 1.7** |
| BC3 | 80.8 ± 2.2 | 50.6 ± 5.5 | 19.2 ± 2.5 |
| **PPO v4 (best)** | 70.8 ± 4.6 | 70.0 ± 3.3 | **68.1 ± 2.7** |
| PPO v4 (final) | 70.8 ± 4.6 | 69.7 ± 4.6 | 66.9 ± 1.3 |

### DR-1 outcomes (400 episodes, %)
| | win | terrain | SAM kill | timeout |
|---|---:|---:|---:|---:|
| scripted | 96.0 | 0.0 | 1.8 | 2.2 |
| BC3 | 20.5 | 26.2 | 9.2 | 44.0 |
| PPO v4 best | 70.0 | 2.8 | 8.2 | 19.0 |
| PPO v4 final | 70.5 | 5.0 | 11.5 | 13.0 |

### Acceptance
* C99 `honest_sead_ppo_v4.bin`: max error 2.8e-6, 300/300 greedy actions. CPU vs GPU: 72.5/73.4, 69.2/68.8, 64.4/65.4 → ≤ 1.1 pts (PASS).
* Routing: token UNIFORM, task PARTIAL in training (eff 3.97); scenario probe: SEAD task2 0.81 (eff 1.98), task scenario dependence 0.28 TV (token 0.07). A SEAD-only net, so this is not evidence of multi-task specialisation.

## 5. What is still wrong
1. **Redundant HARMs.** 44 % of PPO v4's DR-1 launches (41 % at DR 0) go to a site that already has a HARM on the way; the scripted flat-world pilot does this 33 % of the time, the new DR pilot 0 %. In PPO v4's DR-1 timeouts 30 % of refused request ticks are "no HARM left"; at DR 0 it is 91 %. Spending the spare HARM on a covered site leaves the second site standing. This is the most likely cause of the DR-0 loss (not proven).
2. **BC gap.** The teacher wins 96 % but 90 s of BC reaches 20 % at DR 1. The new teacher has hidden state (attack/egress phase) and reads emitter memory the observation does not carry; this is a hypothesis, not tested.
3. PPO's gain is all early: later evals do not exceed the first one.

## 6. Next
* Hold fire when every eligible site already has a HARM in flight (launcher logic, for every pilot), then re-measure.
* Make the teacher's phase observable (or remove the hysteresis) and lengthen BC before PPO.

## 7. Watch it fly
```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/honest_sead_ppo_v4.bin --scenario sead --level 2
```

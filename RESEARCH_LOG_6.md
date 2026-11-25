# Research Cycle 6: fixing the BC → PPO hand-off on honest mountain SEAD

**Result: no breakthrough.** PPO from the behaviour-cloned Soft-MoE did not beat the scripted pilot (24.4 % at DR 1); it ended below BC. The hand-off machinery is now in place and measured, and the measurements say why.
All win rates: first-episode protocol, 3 seeds × 120 episodes, greedy; new rules since `f7070fe`. Checkpoints/logs are local artifacts.

## 1. Hygiene
* `core/src/viper_live.c:50` fixed. The warning was a real memory hazard: `ai_hook` takes `int*` weapon/CM outputs, but was handed pointers into the 1-byte `live_wpn[]/live_cm[]` arrays, so every hook call wrote 4 bytes (overrunning the neighbouring jets' slots). The call now uses local ints and narrows afterwards. CPU rebuilt (no C4133 warning any more), `test_physics_sanity` and `test_weapons` (8/8 flat + DR) pass.
* `build\viper_viewer.exe` rebuilt with `build_viewer.ps1` once the viewer window (not mine) was closed; `tools/viper_viewer.c` (another agent's uncommitted work) was not touched; smoke with the new `.bin` passes.

### BC at DR 1 and the SEAD reward terms
`honest_sead_bc.pt` at DR 1 (400 episodes): win 23.8 %, terrain impact 31.8 %, shot down 26.5 %, timeout 18.0 % (median AGL at non-win death 4 m).
SEAD reward in `viper_env.c` (not touched): +1 when all SAMs are dead, −1 on death (terrain or missile alike), +0.5 per SAM kill event (HARM/other), 0.2 × Δ potential where the potential is 1 − min(distance to a live SAM)/60 km (dense *approach* shaping),
−0.0003/tick, −0.01/tick below 150 m AGL above 80 m/s. What is **missing** for SEAD (present for BVR/WVR): any missile-defence shaping against SAM launches and any terrain-clearance shaping beyond the small low-altitude term. Nothing is broken, but the dense signal pulls the jet toward the SAM line while a terrain death costs only the same −1 as every other death - see the DR 1 outcome shift below.

## 2. Hand-off changes (`train/train_gpu_ppo.py`, `train/fresh_eval.py`)
* **Critic-only warm-up** (`--critic-warmup-iters N`): for N iterations the aux, balance and policy losses are off and the value is computed from a detached trunk, so only `critic.*` and `priv.*` receive gradients (the actor, encoder, MoE, GRU and aux head do not move). `--critic-lr-mult` gives critic + privileged encoder their own LR group.
* **Explained variance**, logged every 10 iterations and at the end of the warm-up (JSONL `explained_var`, `explained_var_mc`): the SB3-style EV against the GAE target is *optimistic* (the target contains the critic's own values: 0.83 for a cold critic) so I added a bias-free check, the exact discounted Monte-Carlo return of every step whose episode terminates inside the 16-step rollout.
* **`--snp-every N`** (0 = off) overrides the config's shrink-and-perturb period.
* **Fast fresh-seed eval**: `FreshEval.run_net` captures policy + env step + first-episode bookkeeping in one CUDA graph. Same 512-env greedy eval: **10.6 s eager → 1.1-2.4 s** (1800 steps; the 3100-step full-episode cap used in training takes ~4 s). `--eval-every` defaults to 80 and `--eval-episodes` to 256 (512 used here): 5 evals ≈ 20 s of a 450 s run (4.4 %). Agreement with the eager path: 63.5 % vs 62.1/66.2 %.
* Config `train/configs/honest_sead_v2.yaml`: kl_coef 0.01 (anchor moved every 40 iterations), lr 4e-5, critic LR × 10.

## 3. Critic warm-up: it does not lock in within 30 iterations
Monte-Carlo EV (terminating segments), same settings, `honest_sead_bc.pt` start:

| iteration | 1 | 10 | 20 | 30 (end of 30-iteration warm-up) | 40 (actor on) | 150 (end of a 150-iteration warm-up) |
|---|---:|---:|---:|---:|---:|---:|
| MC explained variance | n/a (no terminated segment yet) | −0.12 | 0.00 | **0.05** | 0.20 | **0.21** |
| GAE-target EV (optimistic) | 0.83 | 0.67 | 0.32 | 0.19 | 0.70 | 0.83 |

So after the requested 30 iterations the critic is **not** warm (EV ≈ 0.05); even 150 value-only iterations only reach ≈ 0.2. The sparse +1/−1 outcome with a 16-step window gives the value head very little supervised signal early on; the GAE-target EV (which falls to 0.19 during the warm-up because the targets absorb the improving values) is not a useful readiness test.

## 4. PPO runs
**Run v2** (`honest_sead_ppo_v2`, the requested recipe): 7.5 min, 8192 × 16, 2 epochs, kl-frac 1.0, warm-up 30, critic LR × 10, S&P off, PLR replay 0.35, fresh-seed gate every 80 iterations (512 episodes), DR start 0.55, step 0.15, threshold 0.55.
* **56.2 M steps** in 7.5 min (139 k steps/s average including evals and 30 value-only iterations).
* Fresh-seed evals: DR 0.55: 53.1 %, 59.2 % → advanced to 0.70; DR 0.70: 44.3 %, 49.4 %, 40.4 %. It never reached 0.85 (threshold 0.55 vs ≈ 45 %), so the bulk of the run was *not* spent at DR 1.
* Best-by-(dr, rate) checkpoint: DR 0.70 / 49.4 %.

**Run v2b** (`honest_sead_ppo_v2b`, warm-up 150, 8 min): the actor only trained after iteration 150 (≈ 5 min in), 28.4 M steps total, best checkpoint saved during the warm-up (so ≈ BC), DR 0.70 at 50.8 %.

### Unbiased SEAD table (win %, DR 0 / 0.5 / 1)
| policy | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| scripted pilot | 90.8 ± 1.4 | 65.6 ± 3.4 | 24.4 ± 4.6 |
| BC only (90 s) | 90.3 ± 1.9 | 64.7 ± 1.3 | 23.3 ± 2.5 |
| **`honest_sead_ppo_v2`** | 90.3 ± 1.9 | 62.5 ± 0.8 | **18.9 ± 1.3** |
| `honest_sead_ppo_v2b` | 90.3 ± 1.9 | 64.4 ± 1.3 | 21.9 ± 3.4 |
| earlier run (cycle 5) PPO | 90.3 ± 1.9 | 64.4 ± 1.0 | 21.9 ± 3.2 |

PPO v2 is 5 points *below* the scripted pilot at DR 1 and 4 below BC; v2b ≈ BC (it is BC plus a warm critic).

### DR 1 death causes (400 episodes)
| | win | terrain impact | shot down (SAM) | timeout |
|---|---:|---:|---:|---:|
| scripted | 25.7 | 19.7 | 22.3 | 32.3 |
| BC | 23.8 | 31.8 | 26.5 | 18.0 |
| PPO v2 | 19.2 | **46.1** | 25.9 | 8.7 |

PPO removed timeouts (18 → 8.7 %) but turned them into terrain impacts (32 → 46 %, median 3 m AGL); SAM kills are unchanged. That is the signature of the reward audit above: dense approach shaping and a time penalty, with no terrain-clearance term and the same −1 for a crash as for a missile kill.

### Acceptance checks on `honest_sead_ppo_v2`
* CPU vs GPU (1024 envs): 90.2 vs 88.9, 61.7 vs 60.1, 17.9 vs 16.2 → 1.4 / 1.7 / 1.7 pts - no gap.
* C99 `train/checkpoints/c99/honest_sead_ppo_v2.bin`: max error 3.5e-6, 300/300 greedy actions.
* MoE routing: training JSONL last 20 %: token UNIFORM (eff 4.00), task PARTIAL (eff 4.00, per-sample entropy 1.01); scenario probe: SEAD row task0 0.46 / task3 0.40 / task2 0.02 (eff 2.89), task-routing scenario dependence 0.196 TV (token 0.074). A SEAD-specific routing pattern exists, but it came from BC (cycle 5: 0.172) and PPO did not sharpen it.

## 5. Interpretation and next steps
The recipe fixed three real problems (critic contaminating the actor, snp noise, eval cost) but the experiment shows the bottleneck is elsewhere:
1. **Critic readiness**: MC EV 0.05 after 30 and 0.21 after 150 value-only iterations. The critic needs richer targets than 16-step windows of ±1 sparse outcomes - train it first on long teacher/BC rollouts (horizon ≥ 64 or full episodes, DAgger data) before PPO; use that EV (≥ 0.5) as the gate for turning the actor on.
2. **Reward**: add terrain-clearance shaping (and a SAM-defence term like BVR/WVR have) in SEAD, or make crashes cost more than missile kills; PPO currently trades a timeout for a ground impact.
3. **Schedule**: with threshold 0.55 the curriculum stalls at DR 0.70-0.85 because even the scripted pilot only wins 46 % there; use a lower threshold or step on a fixed budget if the goal is DR-1 time.
4. The cycle-5 conclusion stands: BC gets scripted-level SEAD in 90 s; beating it needs the critic/reward fixes above, not more teacher cloning.

## 6. Watch it fly
```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/honest_sead_ppo_v2.bin --scenario sead --level 2
```

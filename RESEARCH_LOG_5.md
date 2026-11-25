# Research Cycle 5: forensics on the exp3a CPU/GPU gap, an honest baseline table, and the first honest-rules Soft-MoE

No `v6` distillation. All win rates: first-episode protocol, 3 seeds × 120 episodes (mean ± sample SD), greedy, new rules from `f7070fe`. Checkpoints/logs are local artifacts.

## 1. `exp3a_sead_dr` CPU/GPU gap (15.5 pts at DR 0)

What the forensics showed (`train/compare_cpu_gpu.py --fp32`, `train/diag_cpu_gpu_traj.py`, `train/diag_three_way.py`):

1. **A real source bug, fixed**: C evaluates function arguments in an unspecified order (MSVC right-to-left, nvcc left-to-right). `v3(c.x + rndf(..), c.y + rndf(..), ..)` in `gen_sead_legacy`, `gen_cas_legacy`, `gen_sead`, and the wind-shear lines
   drew its two numbers in opposite orders on the CPU and GPU builds, so the same seed gave different SEAD worlds (SAM x/y swapped). Draws are now sequenced explicitly (historical CPU order kept). Initial observations of all 6 scenarios × DR {0, 0.5, 1} now agree to 1e-6 on both backends (two air-combat DR cells still show a 2.0 sensor-flag difference in ~2 % of envs, feature 57, not investigated).
   The distributions were identical either way, so this was *not* the cause of the gap.
2. **Not an inference bug**: `.pt` inference on CPU-env vs GPU-env uses the same net code; `compact` only triggers at batch ≥ 2048 (no change at 2048 envs, 9.8 pts). fp32 shrinks the gap (15.5 → 9.0 pts at DR 0, 1.5 at DR 0.5): bf16 adds sensitivity, it is not the whole story.
3. **Not a compiler/flags difference**: running the same generated source on the host (`viper_cuda_env_step_host`) reproduces the CPU binding **bit-for-bit** (512/512 first-episode outcomes identical, A vs B). Only the *device* execution (C) differs.
4. **Not a dynamics bias**: open-loop constant actions per branch (all 11/11/7/5/2/5/4 bins) agree to 1e-7; 400 ticks of neutral/AB/hard-turn flight agree; scripted pilot first-episode win rates agree (SEAD 100.0/100.0, WVR 86.6/86.5) and obs statistics agree at ticks 50/200/500.
5. **Mechanism**: device and host differ at the 1-ulp level (e.g. the `Edot` observation, a finite difference of specific energy, shows 1e-4 noise). That noise grows exponentially (≈ ×2 / 0.4 s, 1e-7 → 1e-3 in ~5 s, several metres of position after 11-17 s) and flips threshold decisions such as SAM acquisition at the 45 km range gate (both directions). A scripted pilot or `v6` is insensitive to it; `exp3a` (trained on the GPU env under the *old* rules) is not.
   Lock-step replay of CPU-policy actions on the GPU gives lopsided flips (131 CPU-win/GPU-loss vs 0) only because the actions are tuned to the CPU trajectory - an open-loop artifact, not evidence of bias.
   Noise injection on the CPU supports "fragile policy": exp3a loses 19 points (77 → 58 %) at obs noise σ = 1e-2 and is unchanged up to 1e-4, while the upgraded `v6` does not move at all.
6. **The new honest policy has no gap** (below): CPU vs GPU 1.4 / 1.6 / 1.0 pts at DR 0 / 0.5 / 1.

`exp3a` is obsolete anyway (trained against the old rules). New tooling: `compare_cpu_gpu.py` (first-episode protocol both sides, `--fp32`, `--envs`), `diag_cpu_gpu_traj.py`, `diag_three_way.py` (A = CPU binding, B = host-compiled generated code, C = GPU, with a discrete-state divergence report via new `viper_cuda_env_debug[_host]`).

## 2. Launch dwell audit
The 0.4 s dwell applies only to AMRAAM / AIM-9X / HARM. The gun and bomb release were already exempt (`WPN_GUN`, and `WPN_HARM_BOMB` when no HARM remains). Scripted pilot, same 40 flat seeds, before (`c008938`) vs after (this tree):

| scenario (n = 40) | before | after |
|---|---:|---:|
| TRAFFIC | 40 | 40 |
| WVR | 29 | 31 |
| SEAD | 38 | 35 (HARM 0.4 s later; timeouts 2 → 5) |
| CAS (bombs) | 35 | 35 (identical) |
| BVR | 18 | 9 (red now defends; 24 timeouts) |

So CAS CCIP accuracy is unaffected; no code change needed. (`test_scenarios` runs at the default dr_scale 1 with 40 episodes; ±8 pt sampling noise.)

## 3. Honest new-rules baseline (first-episode, 3 × 120)

| mode | scripted DR 0 | scripted DR 1 | C99 router DR 0 | C99 router DR 1 | `v6` .pt DR 0 | `v6` DR 1 | random DR 0 / 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| traffic | 99.7 ± 0.5 | 73.9 ± 1.7 | 99.7 ± 0.5 | 97.5 ± 0.8 | 94.2 ± 0.8 | 98.6 ± 0.5 | 0 / 0 |
| bvr | 29.2 ± 6.6 | 13.1 ± 0.5 | 4.2 ± 1.4 | 12.5 ± 0.8 | 3.1 ± 2.1 | 8.9 ± 1.9 | 0.8 / 6.4 |
| wvr | 61.4 ± 1.7 | 26.7 ± 0.0 | 47.2 ± 4.6 | 25.6 ± 5.7 | 47.2 ± 1.3 | 23.9 ± 4.7 | 10.3 / 7.8 |
| sead | 90.8 ± 1.4 | 24.4 ± 4.6 | 90.3 ± 2.1 | 16.7 ± 2.2 | 90.3 ± 2.1 | 16.9 ± 2.4 | 1.7 / 0.3 |
| cas | 96.7 ± 0.8 | 0.0 ± 0.0 | 95.0 ± 2.2 | 0.0 ± 0.0 | 96.7 ± 0.8 | 0.3 ± 0.5 | 0 / 0 |

The scripted pilot is the strongest reference in BVR/WVR (29 / 61 % flat), the router's BVR specialist is useless under the new rules, and scripted traffic degrades at DR 1 (74 %) where the learned traffic policy holds 97-99 %.

## 4. Fresh Soft-MoE on honest SEAD (level 2)

### 4a. Behaviour cloning from scratch (`bc_gpu.py --moe`, 4096 envs × 16, 1.5 min, DR ∈ [0, 0.3] per rollout, crit-weight 8)
`honest_sead_bc.pt`: 160 iterations, 10.5 M frames, per-frame accuracy 0.87, final loss 2.2; random init, **no legacy upgrade** (895 k parameters, token + task MoE).
Fresh-seed evals (CPU env): **90.3 / 64.7 / 23.3** at DR 0 / 0.5 / 1 - the scripted teacher's score (90.8 / 65.6 / 24.4) after 90 s. CPU vs GPU at 256 envs: 92.6 vs 89.1, 65.6 vs 59.0.

### 4b. PPO under honest rules - did not beat the scripted pilot
* **Run 1** (`dr_sead_softmoe.yaml`, kl 0.02, lr 4e-5, from BC, DR 0 → 0.6 in 5.5 min, 30 M steps, fresh-seed gate every 25 it): `honest_sead_stage1.pt` evaluates **85.8 / 60.6 / 18.3** - *worse* than its BC init.
  The BC checkpoint has an untrained critic; with a weak anchor the first policy-gradient steps degrade the policy.
* **Run 2** (`honest_sead.yaml`: kl 0.15, 100-iteration critic warm-up, lr 2e-5, ent 1e-4; DR 0.5 → 0.75, 6 min, 37.6 M steps): fresh-seed evals 61.3-61.7 % at DR 0.5, 43-48 % at 0.75; the policy stays within noise of BC.
  `honest_sead_moe.pt` (best by `(dr_scale, fresh rate)` = DR 0.75 / 46.7 %): **90.3 / 64.4 / 21.9** at DR 0 / 0.5 / 1, 43.3 at DR 0.75 (scripted 45.8).

| SEAD level 2 | DR 0 | DR 0.5 | DR 0.75 | DR 1 |
|---|---:|---:|---:|---:|
| scripted pilot | 90.8 ± 1.4 | 65.6 ± 3.4 | 45.8 ± 1.4 | 24.4 ± 4.6 |
| `v6` (old rules) | 90.3 ± 2.1 | 62.2 ± 1.6 (old completion-count protocol) | - | 16.9 ± 2.4 |
| BC only (90 s) | 90.3 ± 1.9 | 64.7 ± 1.3 | - | 23.3 ± 2.5 |
| BC + PPO run 1 | 85.8 ± 3.8 | 60.6 ± 1.7 | - | 18.3 ± 4.3 |
| BC + PPO run 2 (`honest_sead_moe`) | 90.3 ± 1.9 | 64.4 ± 1.0 | 43.3 ± 0.8 | 21.9 ± 3.2 |

DR 1 outcome breakdown (300 episodes): honest MoE - win 23.7 %, shot down 33.3 %, terrain 29.0 %, timeout 14.0 %; scripted - win 25.7 %, timeout 32.3 %, shot down 22.3 %, terrain 19.7 %. The learned policy times out less but is shot down more.

**Honest verdict**: a fresh Soft-MoE reaches scripted-pilot level by BC in 90 s, but 6-11 min of PPO did not exceed it. This is the first clean RL result and it is negative/neutral; it does not support "RL beats scripted" yet.
Possible causes (untested): critic never pre-trained on teacher returns, shrink-and-perturb every 250 iterations (the last eval fell to 34 % right after it), short runs, fresh-seed evals that cost 10-13 s each (a third of the wall time: 37 M steps vs the 66 M of earlier runs).

### 4c. Acceptance checks on `honest_sead_moe`
* CPU vs GPU (1024 envs, first-episode): 90.2 vs 88.9, 64.9 vs 63.4, 20.0 vs 19.0 → spread 1.4 / 1.6 / 1.0 pts - **PASS**, no CPU/GPU gap.
* C99 export `train/checkpoints/c99/honest_sead_moe.bin`: max |logit/state| error 3.3e-6, greedy actions 300/300.
* Routing (`analyze_run.py`): token experts UNIFORM, task experts PARTIAL (eff 3.97, sample entropy 0.98) in training; probed per scenario (off-distribution except SEAD) task-routing dependence on the scenario is 0.172 TV (0.04-0.08 in earlier cycles); in SEAD task0 gets 0.51 and task2 0.03. Experts differ by task, but the evidence is only for a BC-on-SEAD net.

## 5. Other changes
* `eval_matrix.py`: `scripted` pseudo-checkpoint, `USE_BF16`; best-checkpoint save moved to before `maybe_advance()` (the window was cleared first, so a fast-advancing run never saved a best checkpoint); config `honest_sead.yaml`.
* Viewer: `git diff tools/viper_viewer.c` is another agent's uncommitted work (+155/-30: blast shader/effects, scaled aircraft and SAM models, trail ribbons, more legible trails). I left it untouched. `build_viewer.ps1` compiles it cleanly; `build\viper_viewer.exe` was rebuilt, so it now runs the new launch/dwell/red-defence rules, and the smoke run with `honest_sead_moe.bin` passes (200 ticks, no tumble, SAM masking 400/400).
  `core/src/viper_live.c(50)` warns `int8_t* → int*` for `ai_hook` (pre-existing: the hook writes 4 bytes into 1-byte `live_wpn/live_cm` slots; worth fixing separately).
* Gates (rebuilt CPU + GPU): `test_weapons` 8/8 flat+DR, `test_physics_sanity`, `test_bvr_recommit` (re-based last cycle), `test_random_floor`, `test_cuda_env_equivalence`, `test_terrain_los`, `test_softmoe_parity`, `test_research_tools`: PASS.

## 6. Watch it fly
```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/honest_sead_moe.bin --scenario sead --level 2
```

## 7. Next
1. Pre-train the critic on teacher/BC returns (value-only phase on DAgger data) before PPO; disable shrink-and-perturb for short runs; make the fresh-seed gate cheaper (fewer steps/episodes or a side stream).
2. More DAgger BC (the 90 s run still has exact-7 accuracy 0.34): longer, with larger `beta-end`, then PPO with a strong anchor.
3. Only then repeat the recipe for WVR and BVR, where the scripted pilot is weaker and RL has headroom (BVR 29 %, WVR 61 % flat).

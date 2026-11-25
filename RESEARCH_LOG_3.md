# Research Cycle 3: forensic audit, saver/anchor fix, mountain-DR SEAD and mixed Soft-MoE

All evaluations: success %, mean ± sample SD over 3 seeds × ≥120 episodes (`train/eval_matrix.py`, CPU env, greedy actions) unless stated.
Checkpoints, exports and logs are local artifacts (git-ignored).

## 1. Forensic audit

### Bug A: "`best_rate` made the saver throw away the DR run" - NOT confirmed as stated; a related anchor bug was real
* `train_gpu_ppo.py` never gated checkpoint saving on `best_rate`: it wrote **one** checkpoint, at the end of the run. The Exp 2A file on disk is
  therefore the iteration-500 policy (66 M steps, dr_scale 0.60), not an early DR-0 snapshot. Evidence: the telemetry rows of
  `exp2a_sead_dr.jsonl` run to it 500 at dr 0.6, and `exp2a_sead_dr.pt` evaluates differently from v6 (WVR 59/54/58 vs 88/71/83, BVR 9-13 % vs 48-53 %).
* What `best_rate` did control is the **moving KL anchor** (`--kl-refresh-iters`): it only refreshed when `cur_rate > best_rate + 0.005`. `best_rate`
  latched the DR-0 peak and was never reset, so after dr_scale advanced (harder worlds have lower raw win rates) the anchor could not move again.
  **Fixed**: `best_rate` is reset on every dr_scale step and on every level step. (Exp 3A/3B printed anchor refreshes after dr steps.)
* Saver change as requested: with a dr curriculum active, `--out` now holds the best checkpoint by `(dr_scale, rolling success)` (needs ≥ `--min-best-episodes`
  = 500 episodes since the last step), and `<out_stem>_final.pt` always holds the final policy. Without a curriculum `--out` is the final policy as before
  (plus the extra `_final.pt`). Same for `train_gate.py`.

### The "identical scores" are real, but not a measurement bug
Per-seed SEAD DR-0 results are bit-identical (97.5 / 94.2 / 94.2) for legacy v6, upgraded-v6, Exp 2A and Exp 2B, and upgraded-v6 / Exp 2B are identical on WVR
(52.5 / 54.2 / 54.2). Evaluation is greedy on fixed seeds, all networks were distilled from the same autopilot, and small weight changes do not flip the argmax
action bins, so trajectories coincide. They differ where behaviour really changed (BVR, SEAD DR 0.5/1, WVR for Exp 2A). The file on disk is the trained one.

### Bug B: `.pt` vs C99 eval mismatch - NOT an eval bug
Unmodified `unified_gpu_v6`, `eval_matrix.py`, DR 0, 3 × 120:

| model | WVR | BVR |
|---|---:|---:|
| `unified_gpu_v6.pt` (PyTorch, GPU bf16) | 80.3 ± 8.6 | 51.1 ± 3.2 |
| `c99/unified_gpu_v6.bin` (C99 path) | 80.6 ± 7.6 | 51.1 ± 4.2 |

The two paths agree, so the earlier gap is real model difference: **`ViperNet.upgrade_from_state_dict` is lossy**. It zeroes self-attention, keeps only the mean-pool half
of the legacy mean+max pooling and replaces the encoder, so the upgraded v6 scores WVR 52.5/54.2/54.2 (vs 80) and BVR 44.2/36.7/42.5 (vs 51) *before any training*.
Every Soft-MoE run initialised from legacy v6 starts from that degraded policy. Recommendation: distill v6 into the Soft-MoE student (`distill_gpu.py`) before PPO.

### New finding: eval floors are high
`random` / `zero` pseudo-checkpoints were added to `eval_matrix.py` (DR 0, 2 × 60 episodes; mixed 3 × 120 at level 2):

| scenario | random actions | zero actions | v6 |
|---|---:|---:|---:|
| traffic | 0.0 | - | 99.7 |
| bvr | 86.7 | - | 51.1 |
| wvr | 59-67 | 2 | 80.6 |
| sead | 47-54 | 0 | 95.3 |
| cas | 0.0 | - | 100 |
| mixed L2 (DR 0 / 0.5 / 1) | 42.5 / 28.9 / 10.0 | - | router 86.9 / 69.7 / 39.7 |

`diagnose_outcomes.py` on BVR DR 0: random actions WIN 85.5 % (shot down 7.5 %), v6 wins 51.0 % and is shot down 49.0 %. Random actions include random weapon releases, so
the BVR/WVR/SEAD success metric appears to reward missile spam; **the trained BVR policy scores below a random-action floor.** The mechanism is a hypothesis, not tested.
Judge BVR/WVR/SEAD gains against these floors.

### Diagnostic C: why SEAD DR 1.0 is ~20 %
`train/diagnose_outcomes.py`, SEAD level 2, DR 1.0, 300 episodes, ownship `crash_reason` at episode end:

| outcome | v6 | Exp 3A (after) |
|---|---:|---:|
| WIN | 24.0 % | 19.7 % |
| shot down (missile) | 48.0 % | 52.0 % |
| terrain / hull impact | 23.0 % | 24.3 % |
| timeout | 5.0 % | 4.0 % |
| median AGL at non-win death | 1688 m | 1886 m |

Half of the deaths are missile kills (SAMs), a quarter terrain impacts. At DR 0 v6 loses 7.7 % to missiles and nothing to terrain.

### Diagnostic D: MoE router
* `moe_bal_loss = E·Σ mean_route² − 1` is on the **batch-mean** routing, so sharp per-sample routing is not penalised (confirmed in `entity_attention.py`); it does not
  maximise per-sample entropy. The router was already random-init (std 0.02) on upgrade, not zero.
* Added (defaults unchanged): `--router-lr-mult` (router LR multiplier, per param group, survives the LR schedule), `--router-init-std`, `--expert-noise`
  (upgrade-time symmetry breaking). Cycle 3 configs use 3×, 0.05, 0.06. Parity vs the reference is unchanged (`test_softmoe_parity.py` PASS) and C99 parity of the new exports is < 1e-5.
* Effect (below): token routing is still uniform; task routing is slightly more scenario dependent (TV distance 0.079 vs 0.040 in Exp 2B). No real specialisation.

## 2. Exp 3A: SEAD level 2, mountain DR (5 min, 68.3 M steps)
`train/configs/dr_sead_softmoe.yaml` from `unified_gpu_v6.pt`: DR 0.25 → 0.40 → 0.55 → 0.70 → 0.85 (not 1.0), moving KL anchor (60 it, kl_coef 0.02),
3× router LR. Best-by-(dr, rate) saved at DR 0.85 (70.0 % live); final = 38 % live at the end. C99 parity: max err 3.6e-6 (best), 4.8e-6 (final), 300/300 greedy agreement.

| model | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| Hard router (v6 SEAD) | 95.3 ± 1.9 | 64.4 ± 2.7 | 20.3 ± 1.7 |
| Exp 2A | 95.3 ± 1.9 | 65.3 ± 1.3 | 19.4 ± 0.5 |
| **Exp 3A** | 93.9 ± 2.9 | 66.1 ± 1.9 | 21.4 ± 1.9 |

**No meaningful improvement.** The live training success (70 % at DR 0.85) does not transfer: on the GPU env with *fresh* seeds (`eval_gpu_fresh.py`, greedy)
Exp 3A scores 37.8 % (DR 0.5), 28.0 % (0.85), 24.2 % (1.0), and 30.0 % with sampling at 0.85. The ~40-point gap between training-time success and fresh-seed success points to
PLR seed replay inflating the live rate (and the curriculum threshold) - not isolated by a `--no-plr` ablation, so it is a hypothesis. A second, unexplained gap: GPU env
fresh-seed success at DR 0.5 (37.8 %) is far below the CPU-env eval (66.1 %) for the same checkpoint; CPU/GPU dr_scale equivalence under DR should be checked (Agent #2's area).

## 3. Exp 3B: mixed level 2, Soft-MoE (5 min, 68.7 M steps)
`train/configs/dr_softmoe_mixed.yaml` (level 2 fixed) from `unified_gpu_v6.pt`: DR 0.15 → 0.30 → 0.45 (stalled; best (0.45, 57.3 %)), moving anchor, 3× router LR. C99 parity 5.5e-6, 300/300.

Mixed level 2 (3 seeds × 120):

| model | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| Hard router | 86.9 ± 3.8 | 69.7 ± 8.1 | 39.7 ± 4.6 |
| Exp 2B | 65.8 ± 4.6 | 51.9 ± 2.9 | 29.5 ± 2.6 |
| **Exp 3B** | 65.8 ± 1.7 | 42.2 ± 2.5 | 23.0 ± 2.6 |
| random actions | 42.5 ± 3.8 | 28.9 ± 8.4 | 10.0 ± 1.7 |

Standard matrix for Exp 3B (traffic/mixed at level 3):

| scenario | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| traffic | 57.2 ± 2.1 | 58.3 ± 1.4 | 59.7 ± 1.7 |
| bvr | 49.7 ± 5.9 | 35.3 ± 1.7 | 6.4 ± 1.7 |
| wvr | 70.3 ± 3.2 | 34.7 ± 2.5 | 14.2 ± 1.4 |
| sead | 95.3 ± 1.9 | 63.1 ± 1.7 | 21.4 ± 1.0 |
| cas | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| mixed (L3) | 62.5 ± 2.2 | 40.3 ± 6.0 | 24.6 ± 0.9 |

**Regression**: traffic (Exp 2B 100 / 96 / 87) and CAS (Exp 2B 74.7 / 44 / 0) collapsed; the final checkpoint is no better (traffic 66.7, CAS 0). The weaker anchor
(kl_coef 0.02) plus the lossy upgrade let mixed-DR PPO forget traffic and CAS. Do not use this checkpoint as a router replacement.

### Routing (`analyze_run.py` on `exp3b_mixed_softmoe.jsonl` and `.pt`)
Last 20 % of training: token block UNIFORM (eff 4.00/4, sample entropy 1.385 ≈ ln 4), task block PARTIAL (eff 3.98, sample entropy 1.14). Scenario × expert at DR 0, 512 envs × 60 steps:

| Scenario | Tok 0-3 | Task 0-3 |
|---|---|---|
| traffic | .258 .236 .243 .263 | .337 .238 .329 .096 |
| bvr | .248 .239 .245 .267 | .286 .302 .201 .211 |
| wvr | .248 .243 .244 .265 | .276 .310 .202 .212 |
| sead | .255 .246 .243 .255 | .267 .203 .287 .243 |
| cas | .266 .241 .249 .244 | .305 .173 .263 .260 |

Scenario dependence (TV distance): tokens 0.009, task experts 0.079. Token experts remain interchangeable; task experts show mild, mainly traffic-vs-rest, differences. No specialisation claim.

## 4. Watch live
```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/exp3a_sead_dr.bin --scenario sead --level 2
.\build\viper_viewer.exe --weights train/checkpoints/c99/exp3b_mixed_softmoe.bin --scenario mixed --level 2
```

## 5. Next steps
1. Distill v6 into the Soft-MoE student before PPO (the upgrade loses WVR/BVR/CAS-relevant features), keep `kl_coef ≥ 0.05` on mixed.
2. Run a `--no-plr` ablation and check CPU/GPU dr_scale equivalence to explain the live-vs-fresh-seed gap before trusting curriculum advances.
3. Revisit the BVR/WVR success definition: a random-action floor of 59-87 % makes them weak training and evaluation signals.
4. SEAD DR 1: half the deaths are SAM kills, a quarter terrain; needs a terrain-/SAM-aware reward or teacher, not only more steps.

# Research Cycle 7: terrain observability, SEAD shaping, full-episode critic pre-training, direct DR-1 PPO

**Result: a partial win.** The Soft-MoE trained with MC-pretrained critic + PPO beats the scripted pilot at DR 0 (97.5 vs 90.8) and is level with it at DR 0.5 (68.3 vs 65.6, within noise) and DR 1 (23.9 vs 25.6, within noise). It does **not** surpass the scripted pilot at DR 1, which was the goal.
Protocol: first-episode, 3 seeds × 120 episodes, greedy. Checkpoints/logs are local artifacts.

## 1. Audit: terrain observability and Auto-GCAS (both were blind)
* **Observation**: `write_obs()` had only nadir AGL (`p[1]`, `p[44]`) - no forward terrain. The ILS slots `p[46..48]` (localizer, glideslope, runway-heading error) are pure runway cues that mean nothing in SEAD.
  They now carry three **forward terrain-clearance probes** in `MODE_SEAD` only: minimum clearance of the jet above the terrain at 0.5× and 1× of +1.5 / +4 / +8 km along the ground track, `tanh(clearance/600 m)` (+1 clear, 0 at terrain height, <0 a ridge higher than us). Identical code on CPU and GPU (initial observations agree to 1.7e-6 at DR 1); on DR 1 SEAD worlds the probes are informative (mean 0.95 / 0.91 / 0.86, min −0.58 / −0.92 at 4 / 8 km).
  **First attempt overwrote the slots in all combat modes and broke a frozen policy**: `unified_gpu_v6` CAS fell from 96.7 % to 0.0 % (those slots were not spare for CAS), so the probes were restricted to SEAD (v6 CAS 96.7, WVR 47.2 restored; v6 SEAD 90.3 → 83.6 since it read the ILS cues there; `OBS_DIM` stays 289).
* **Auto-GCAS** (`viper_flcs.c`): it triggered only on nadir AGL and the jet's own sink rate (`vz > 1`), so a level jet closing on a rising ridge face was never protected. It now also samples the terrain along the velocity vector at 1.5 / 3 / 5 s, adds the terrain rise rate to the closure rate, and applies the same pull-out formula to the clearance that is left. On flat terrain it reduces exactly to the legacy test.
  Effect on the scripted pilot at DR 1 SEAD: terrain impacts 19.7 % → **4.5 %**, win 24.4 → 25.6 %, shot down 22 → 33 %, timeouts 32 → 38 %.

## 2. SEAD reward changes (`viper_env.c`, `viper_weapons.c`)
* Approach shaping (0.2 × Δpotential) gives **no positive credit** while a SAM missile is guiding on the jet, or while below 300 m AGL and descending (negative progress still counts).
* Smooth terrain danger zone below 250 m AGL: `−0.03·(1−agl/250)²·(1 + 2·clamp(sink/50))` per tick.
* Controlled flight into terrain costs **−1.4** (−1.0 − 0.4) vs −1.0 for a missile kill; the reward clamp became [−1.5, 1].
* Defeating an inbound SAM missile (a missile that guided on the jet last tick is gone or lost it, and health did not drop): +0.2, at most 3 per episode.
* HARM kill of a SAM: event reward +0.5 → +0.8.
* Gates: `test_physics_sanity`, `test_weapons` (8/8 flat + DR), `test_cuda_env_equivalence`, `test_terrain_los`, `test_bvr_recommit`: PASS. Random policy SEAD: 1.7 / 1.9 / 0.6 % at DR 0 / 0.5 / 1 (limit 5 %, no farming of the defence bonus); the full random floor test passes.

## 3. Full-episode Monte-Carlo critic pre-training (`train/critic_pretrain.py`, `--critic-mc-pretrain-secs`)
The frozen BC actor plays 1024 complete 3100-step episodes (800 envs at DR 1, 224 at DR 0) in 29 s; exact discounted returns (γ 0.995) are computed per episode, the unfinished tail is discarded (2.26 M valid steps), and only `critic.*` + `priv.*` train for 45 s (17.7 k updates, lr 1e-3).
Held-out-episode Monte-Carlo explained variance: **−0.207 → 0.480** (target was 0.55-0.70: improved by +0.69 but not reached). After 10 further value-only PPO iterations the in-rollout MC EV was 0.40 (it had been 0.05 after 30 iterations without pre-training).

## 4. PPO run (`honest_sead_ppo_v3`)
BC re-trained on the new observation (`honest_sead_bc2`, 2 min, DR ∈ [0, 1], 13.8 M frames, accuracy 0.865). PPO: 4096 envs × 32 steps (3.2 s windows), 2 epochs, kl-frac 1.0, kl_coef 0.008, anchor moved every 50 iterations, S&P off, critic LR × 10, PLR replay 0.35, **DR fixed at 1.0**, fresh-seed gate every 60 iterations (512 episodes, 3.7-4.0 s each, ≈ 4 % of wall time), 6.5 min, **41.2 M steps**.
Fresh-seed DR-1 evals during training: 24.4, 22.7, 21.9, 22.9, 20.5 % - flat to slightly falling; the best-by-fresh-eval checkpoint is the first one (iteration 60, 24.4 %), i.e. mostly the BC policy plus a short PPO phase.
Training-rollout MC EV stayed at 0.3-0.5 (the fine-tuned actor changes the return distribution the critic was fitted on).

### Unbiased SEAD table (win %, DR 0 / 0.5 / 1)
| policy | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| scripted pilot (new Auto-GCAS) | 90.8 ± 1.4 | 65.6 ± 3.4 | 25.6 ± 4.2 |
| (old scripted, cycle 6) | 90.8 | 65.6 | 24.4 |
| BC2 (new obs, 2 min) | 90.6 ± 1.7 | 65.6 ± 1.3 | 24.4 ± 4.3 |
| **`honest_sead_ppo_v3` (best)** | **97.5 ± 1.7** | 68.3 ± 2.2 | 23.9 ± 4.6 |
| `honest_sead_ppo_v3_final` | 92.2 ± 4.9 | 66.9 ± 4.9 | 24.4 ± 2.7 |
| cycle-6 PPO v2 (old obs) | 90.3 | 62.5 | 18.9 |

### DR 1 outcome shift (400 episodes, %)
| | win | terrain | SAM kill | timeout |
|---|---:|---:|---:|---:|
| scripted | 25.2 | 4.5 | 32.8 | 37.5 |
| BC2 | 25.0 | 10.5 | 13.8 | 50.8 |
| PPO v3 best | 22.0 | 23.5 | 14.2 | 40.2 |
| PPO v3 final | 22.0 | 10.2 | 16.2 | 51.5 |
(cycle 6 for reference: BC 31.8 terrain / 26.5 SAM; PPO v2 46.1 terrain / 25.9 SAM.) Terrain impacts of BC fell from 31.8 → 10.5 % (probes + GCAS + shaping) and SAM kills halved (26.5 → 13.8); the policies now mostly time out instead of dying. The best-by-eval PPO checkpoint still has 23.5 % terrain impacts (median AGL 3 m), the final one 10.2 %: the terrain behaviour is checkpoint-noisy.

### Acceptance
* CPU vs GPU (1024 envs): 97.9 vs 97.0, 68.6 vs 66.1, 20.6 vs 20.9 → 0.9 / 2.4 / 0.3 pts (PASS).
* C99 `honest_sead_ppo_v3.bin`: max error 1.07e-5, greedy actions 300/300.
* Routing (JSONL, last 20 %): token UNIFORM, task block **SPECIALISED** (eff 3.98, per-sample entropy 0.87). Scenario probe: SEAD row task3 0.55 / task2 0.01 (eff 2.79), task-routing scenario dependence 0.33 TV (token 0.11) - the strongest task specialisation seen so far (0.17-0.20 in cycles 5-6), still a net trained only on SEAD.

## 5. What this says
1. The terrain blindness was real and fixing it (probes + look-ahead GCAS + CFIT penalty) improved *every* policy's terrain and SAM outcomes before any RL. At DR 1 the ceiling is now timeouts (40-50 %), not deaths.
2. RL gain is visible where the world is easy (DR 0: +6.7 over the scripted pilot) and absent at DR 1: with the critic at EV 0.48 and a 6.5-minute budget PPO is not yet discovering a better DR-1 strategy; half the DR-1 episodes end at the 3000-tick timeout, so the next lever is the timeout (time penalty is −0.0003/tick) and exploration, not safety.
3. The fresh-seed best checkpoint was the first eval, so more steps did not help in this run; the DR-0 gain is the one robust RL signal.

## 6. Next
* Reward/exploration for the timeouts (SEAD jets that never reach a launch position), then a longer run from the same BC2 + MC critic recipe.
* Raise MC EV beyond 0.5 (longer collection with the PPO actor, re-fit the critic every N iterations).
* Give WVR/BVR/CAS their own probe slots only together with retrained policies (the ILS slots are in use there).

## 7. Watch it fly
```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/honest_sead_ppo_v3.bin --scenario sead --level 2
```

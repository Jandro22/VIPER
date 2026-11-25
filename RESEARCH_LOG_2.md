# Research Cycle 2

## Pilot diagnosis and gate

The Episode 4 trace showed that, following the initial break, both radar tracks disappeared. At 10 seconds Blue/Red headings were 97.7° / -95.3°, while target bearings were -6.7° / 173.3°. By 20 seconds headings were 83.8° / -105.0°, target bearings -17.4° / 162.6°, and both were following the original waypoint with a -30° cruise bank. At 40 seconds headings were 59.9° / -131.0°, bearings -38.6° / 141.4°. This trace identifies a stale-waypoint reacquisition failure after losing track; it does not prove every timeout has the same cause. The pilot now retains the last observed BVR contact position and searches toward it after track loss; weapons still require a track. Historical defensive behavior was restored, with WVR-specific protections and a high-pitch unload. The existing unused airborne-agent scratch fields store the last observed position, and are reset with the agent.

100-episode flat scripted BVR: **60 wins / 40 losses / 0 timeouts**; WVR **66 / 18 / 16**. Flat zoom-stall proxy (pitch >45°, speed <195 m/s, AGL >600 m): **0/100** in every scenario. The 120-episode frozen-router flat BVR run was **75 wins / 45 losses / 0 timeouts (62.5%)**. The separate 3-seed matrix below uses different seeds and yields 51.1% ± 3.8%. Randomized scripted BVR remains weak: 20/100 wins and 56 timeouts; WVR was 35/100 wins. The zero-timeout result applies to the flat gate, not procedural DR.

CPU/GPU rebuilds, physics sanity, SAM weapons (8/8 flat and DR), the new BVR recommit regression, and CPU/GPU environment equivalence passed. The regression is run by rebuild.ps1. The expert-upgrade synthetic PPO test produced nonzero token and task router gradient norms 0.000126 and 0.00611. C99 parity passed: upgraded v6 4.53e-06; Exp 2A 4.41e-06; Exp 2B 5.60e-06 maximum logit/state error, with 300/300 greedy-action matches for each.

## Exp 2A: SEAD level 2

Five minutes, 66,322,432 steps; DR advanced 0 → 0.15 → 0.30 → 0.45 → 0.60. Auxiliary loss went from 0.460 to 0.133 to 0.101 (first/middle/last logged). Three-seed, 120-episode-per-seed SEAD evaluation (success %, mean ± sample SD):

| Model | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| Hard router | 95.3 ± 1.9 | 64.4 ± 2.7 | 20.3 ± 1.7 |
| Exp 2A | 95.3 ± 1.9 | 65.3 ± 1.3 | 19.4 ± 0.5 |

The DR frontier advanced, but this evaluation does not show an improvement at full DR.

## Exp 2B: mixed level 2

Six minutes, 72,089,600 steps; DR advanced 0 → 0.15 → 0.30 → 0.45 → 0.60. Auxiliary loss went from 0.595 to 0.170 to 0.125 (first/middle/last logged). JSONL analyzer classifies both token and task blocks as **UNIFORM** over the last 20% of training. Nonzero initial gradients and nonidentical experts break exact symmetry but do not establish specialization.

Scenario probe at DR 0: mean routing weights, 512 environments and 60 steps per scenario.

| Scenario | Token 0 | Token 1 | Token 2 | Token 3 | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| traffic | .253 | .245 | .248 | .254 | .211 | .323 | .265 | .201 |
| bvr | .249 | .247 | .248 | .255 | .269 | .254 | .238 | .240 |
| wvr | .249 | .249 | .248 | .255 | .267 | .255 | .236 | .243 |
| sead | .251 | .249 | .248 | .252 | .254 | .223 | .288 | .235 |
| cas | .255 | .247 | .251 | .247 | .267 | .205 | .283 | .245 |

Mean scenario-dependence (total variation from average routing) was 0.003 for tokens and 0.040 for task experts. The latter shows modest between-scenario variation, but the entropy/utilization verdict remains uniform; no strong specialization claim is warranted.

### Standard evaluation matrix

Success %, mean ± sample standard deviation across three seeds of at least 120 completed episodes per cell. Traffic/mixed are evaluated at level 3; other modes at level 2. The router uses C99 and Exp 2B uses GPU bf16 inference.

| Scenario | DR 0 router / Exp 2B | DR 0.5 router / Exp 2B | DR 1 router / Exp 2B |
|---|---|---|---|
| traffic | 99.7 ±  0.5 / 100.0 ±  0.0 | 98.9 ±  0.5 / 96.1 ±  2.1 | 97.2 ±  1.7 / 87.3 ±  1.7 |
| bvr | 51.1 ±  3.8 / 8.6 ±  1.7 | 46.9 ±  3.8 / 8.1 ±  1.3 | 25.6 ±  3.8 / 9.4 ±  4.1 |
| wvr | 80.6 ±  7.6 / 53.6 ±  1.0 | 48.2 ±  3.2 / 32.0 ±  4.3 | 23.9 ±  1.7 / 11.4 ±  1.3 |
| sead | 95.3 ±  1.9 / 95.3 ±  1.9 | 64.4 ±  2.7 / 63.3 ±  0.8 | 20.3 ±  1.7 / 19.7 ±  1.3 |
| cas | 100.0 ±  0.0 / 74.7 ±  6.9 | 56.4 ±  1.8 / 44.4 ±  3.7 | 0.0 ±  0.0 / 0.0 ±  0.0 |
| mixed | 80.3 ±  2.7 / 66.7 ±  4.2 | 53.8 ±  2.9 / 44.1 ±  6.0 | 33.3 ±  0.8 / 26.8 ±  3.5 |

### Mixed level 2

Three seeds, at least 120 completed episodes per seed; success %, mean ± sample SD:

| Model | DR 0 | DR 0.5 | DR 1 |
|---|---:|---:|---:|
| Hard router | 86.9 ± 3.8 | 69.7 ± 8.1 | 39.7 ± 4.6 |
| Exp 2B | 65.8 ± 4.6 | 51.9 ± 2.9 | 29.5 ± 2.6 |

The router uses C99 inference; PyTorch checkpoint evaluations use GPU bf16 autocast.

## Watch live

```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/exp2a_sead_dr.bin --scenario sead --level 2
.\build\viper_viewer.exe --weights train/checkpoints/c99/exp2b_mixed_softmoe.bin --scenario mixed --level 2
```

Both exported checkpoints loaded and passed 100-tick viewer smoke checks. Checkpoints, exports, and JSONL telemetry are local artifacts; they are not part of this commit.

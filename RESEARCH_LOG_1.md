# Research Cycle 1

## Scripted pilot

The pilot now banks before combat pulls, targets 100 degrees during launch breaks, and unloads above 22 degrees pitch. Low-AGL recovery has priority. Scores below are 100 episodes at level 2 per cell: successes / deaths / timeouts. Before and after use the same seeds. These are results, not proof of a zero-stall fix.

| Scenario | Flat before | Flat after | DR before | DR after |
|---|---|---|---|---|
| TRAFFIC_OPS | 100/0/0 | 100/0/0 | 84/16/0 | 83/17/0 |
| BVR | 68/27/5 | 12/14/74 | 26/41/33 | 35/37/28 |
| WVR | 53/25/22 | 66/18/16 | 16/38/46 | 35/35/30 |
| SEAD | 88/2/10 | 89/11/0 | 24/46/30 | 20/29/51 |
| CAS | 96/0/4 | 96/0/4 | 0/17/83 | 0/4/96 |

A separate instrumented run flagged any episode in which pitch exceeded 45 degrees, speed was below 195 m/s, and AGL exceeded 600 m. This is a proxy, not an aerodynamic stall detector. Flat traffic/BVR/WVR/SEAD/CAS: 0/0/0/0/0 of 100. DR: 25/8/11/10/0 of 100. Thus zero zoom-stalls is not established; the flat BVR success regression and residual DR cases require further work.

## Training and checks

- CPU rebuild and physics sanity passed; weapons test passed 8/8 on flat and procedural terrain. CUDA rebuild and CPU/GPU environment equivalence passed.
- Research tools GPU check passed before and after training. A concurrent check failed its combined accuracy/loss condition under GPU contention; its accuracy rose 0.30 to 0.79.
- 8.0 minutes, 109,182,976 steps; PLR and auxiliary belief enabled. DR remained at 0.0; rolling success never met the 0.65 threshold. This is not a randomized-curriculum result.
- Auxiliary loss: 0.5902 at iteration 1, 0.1280 at 420, 0.08495 at 830. Final logged rolling success 50.9%, peak 59.2%.
- C99 parity on 300 recurrent observations: max logit/state error 6.20e-06; greedy actions agree 300/300.
- Log analysis: token UNIFORM, task UNIFORM. Checkpoint probe: token scenario dependence 0.000; task 0.029 mean total variation, below the analyzer 0.03 threshold. This does not establish meaningful task specialization.

## Scenario routing

The probe used 512 GPU environments, 60 steps, DR 0.0. Values are mean weights.

| Scenario | Token 0 | Token 1 | Token 2 | Token 3 | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| traffic | .250 | .250 | .250 | .250 | .202 | .224 | .238 | .336 |
| bvr | .250 | .250 | .250 | .250 | .224 | .239 | .253 | .284 |
| wvr | .250 | .250 | .250 | .250 | .223 | .239 | .252 | .285 |
| sead | .250 | .250 | .250 | .250 | .265 | .246 | .261 | .228 |
| cas | .250 | .250 | .250 | .250 | .237 | .252 | .243 | .268 |

## Evaluation matrix

Success %, mean ± population standard deviation across three seeds of at least 120 completed episodes per cell. The router uses C99 inference; the checkpoint uses PyTorch GPU inference with bf16 autocast. Levels: traffic and mixed 3, others 2.

| Scenario | DR 0 router / Soft-MoE | DR 0.5 router / Soft-MoE | DR 1 router / Soft-MoE |
|---|---|---|---|
| traffic | 99.7 ±  0.5 / 98.9 ±  0.5 | 98.9 ±  0.5 / 90.3 ±  3.4 | 97.2 ±  1.7 / 77.5 ±  1.4 |
| bvr | 7.2 ±  1.3 / 0.0 ±  0.0 | 8.9 ±  1.0 / 1.9 ±  0.5 | 23.9 ±  7.1 / 8.8 ±  2.3 |
| wvr | 80.6 ±  7.6 / 53.6 ±  1.0 | 48.2 ±  3.2 / 31.8 ±  3.1 | 23.9 ±  1.7 / 12.2 ±  2.1 |
| sead | 95.3 ±  1.9 / 95.3 ±  1.9 | 64.4 ±  2.7 / 64.2 ±  0.8 | 20.3 ±  1.7 / 20.6 ±  1.3 |
| cas | 100.0 ±  0.0 / 0.0 ±  0.0 | 56.4 ±  1.8 / 0.0 ±  0.0 | 0.0 ±  0.0 / 0.0 ±  0.0 |
| mixed | 73.3 ±  7.9 / 63.6 ±  4.7 | 51.4 ±  4.8 / 48.3 ±  5.9 | 35.8 ±  2.8 / 24.7 ±  1.0 |

The Soft-MoE underperformed the router in most cells; flat and DR 0.5 CAS fell to 0%, and the policy never trained above DR 0. This is not evidence of improved generalization.

## Watch live

```powershell
.\build\viper_viewer.exe --weights train/checkpoints/c99/exp1_softmoe.bin --scenario mixed --level 3
```

The .pt checkpoint, exported .bin, and JSONL log are local run artifacts.

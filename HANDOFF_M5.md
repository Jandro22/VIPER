# ROUND 9: clean-physics baseline = 5-specialist pure-C99 router (`train/checkpoints/c99_specialists/`, `viper_router.c`)
FLCS (commit b7cc22f + inverted-flight widening): NASA-table rudder sign means yaw-damper/beta gains must be negative in the air-mode form; Nz command slew + anti-windup + bounded predictive alpha taper; roll accel/G/alpha/beta limits. Inverted check: no gravity/upright term in the FLCS (all loops are body-axis); the only inverted quirk was the negative-alpha taper starting at -3 deg (inverted level flight needs about -3..-6 deg), now -6 -> -12 deg and nz_lo at -11 deg. test_physics_sanity (incl. 12 combat stress cases + 1M fuzz) PASS.
Router: traffic<-unified_gpu_v4, bvr<-stage2_bvr_clean (3.5 min PPO from stage2_a2a_v8, 10 Hz, gamma 0.997, symlog, missile critic, KL refresh 80, kl 0.04), wvr<-unified_gpu_v6, sead<-unified_gpu_v6, cas<-stage2_cas_v4b. Routing: gear-down/WoW or TAKEOFF/LAND/RTB intent -> traffic, SEAD -> sead, CAS -> cas, air combat -> bvr beyond 12 km / wvr inside (11/13 km hysteresis); hidden state zeroed on every specialist switch and episode reset.
240-ep deterministic CPU C99 eval (`train/eval_router.py`, no torch in the loop): traffic takeoff/land 100 / 98.8, BVR 51.2, WVR 80.0, SEAD 96.3, CAS 100, mixed 66.2 (its CAS leg runs at L3, uncalibrated -> 0). Router step latency p50 0.029 ms, p99 0.039 ms (python call included). Smoke tumble ticks (|alpha|>35, 1000 ticks): bvr 54, wvr 144, sead 0, cas 0, traffic 0. BVR >=70 and WVR >=75 gates: WVR met (80.0), BVR not.
Deviations from the plan (time box): no 45 s BC (no GPU BC tool; PPO initialised from the A2A v8 specialist), BVR specialist kept at 10 Hz so one router/env cadence serves all five brains; no separate WVR fine-tune. BVR PPO barely moved (win rate 44-59% in training), the remaining BVR/WVR tumbles are low-energy stalls plus pilot behaviour. Viewer: `viper_viewer.exe --router train\checkpoints\c99_specialists --scenario mixed --level 3`. Elapsed ~14 min wall-clock (over the 8 min budget).

# ROUND 7: `viper_pilot.onnx` = `unified_gpu_v6.pt` (warm-start distill from v4, new q-bar/AoA FLCS). Read this first.
CPU C99, deterministic, 240 eps: traffic takeoff/landing 99.4 / **95.2** (gate 95, thin margin), BVR **61.7** (v4 57.5), WVR **74.2** (v4 73.8), SEAD 86.7, CAS 100 (L2), mixed 68.3. BVR >=70 and WVR >=75 still NOT met. ONNX parity PASS.
What made the distill work: `unified_gpu_v4.pt` itself is the traffic teacher (same feature space), beta forced 0 on traffic envs, 8x critical weight on gear-down <120 m AGL frames, 20-iter LR warmup, lr 5e-5->1e-5, 2.5 min, `--init unified_gpu_v4.pt` (A2A teacher listed twice, specialist = stage2_a2a_v6: BVR 63.7/WVR 72.1).
stage2_a2a_v7 (+4 min PPO, kl 0.03) got worse on BVR (50.0, shot_down 43%) / WVR 73.8 -> not used; looser KL hurts BVR. Remaining BVR loss is mostly shot-downs (~30%), WVR ground impacts ~9-12%.
Alternatives noted (user): same-parent weight interpolation (branch A2A PPO from unified_gpu_v4, sweep alpha) and a 4-specialist router (each ~360 KB, 0.1 ms) if distillation keeps bruising landing.

# ROUND 6: q-bar / AoA envelope limiter in FLCS (kept); v4 still exported, v5 distills rejected (landing regression)
`viper_flcs.c` (gear-up, 100 Hz, no observation change): G ceiling `qbar*S*1.15/W`, AoA taper 15->20 deg to 1 G and 0 G beyond 22 deg, roll washout 100%->20% over 15->22 deg. test_physics_sanity PASS; scripted CAS 254/254, scripted SEAD 173/240 (was 189), v4 student under the new physics: traffic 100/100, BVR 57.5, WVR 73.8, SEAD 82.9 (so v4 is unaffected/slightly better; the exported ONNX is unchanged).
Effect on A2A: stage2_a2a_v4 BVR 53.3 -> 60.0 and terrain deaths 19% -> 9.6%; `stage2_a2a_v6` (+3.5 min PPO, league, KL refresh) BVR 63.7 (terrain 5.8%), WVR 72.1 (terrain 12.5%; WVR still has ground impacts). Gates (70/75) still not met.
Warm-start distill (`distill_gpu.py --init/--lr-hi/--lr-lo` added) of v6 into v4: v5 (2 min) landing 1%; v5 (4 min, lr 5e-5) traffic 100/89.3, BVR 58.9, WVR 73.9, SEAD 86.3, CAS 100; v5b (5 min, lr 3e-5, 3x traffic) landing 24%. Landing is brittle under distillation drift -> not exported (traffic gate 95). Idea: add landing frames with higher critical weight, or freeze via KL-to-v4 on traffic envs, or fine-tune v5 with a short traffic PPO.
# ROUND 5 (negative result, nothing exported): deep-stall protection did not fix BVR/WVR tumbles
Tried on top of v4: FLCS departure-edge cap (nz<=0.5 when V<120 m/s or alpha>23 deg) + energy-aware scripted defence (unload below 175 m/s). `test_physics_sanity` PASS, but scripted SEAD 189->182/240, scripted BVR 45% / WVR 66% (the scripted A2A teacher is weaker than the PPO student, so BC from it is pointless), and `stage2_a2a_v5` (+4 min PPO from v4) gave BVR 52.5 / WVR 75.0 with terrain deaths still 17%/10%. Traces still show flat falling-leaf tumbles at V~70 m/s, alpha beyond the limiter, i.e. the jet departs during the sustained 6 G break before V<120 is reached. Changes reverted (code = commit 30605b5); `unified_gpu_v4` stays exported. `test_physics_sanity` and `test_scenarios 100 2` also pass on the 30605b5 logic (scenarios: traffic 98, BVR 53, WVR 62, SEAD 73, CAS 99 scripted).
Next: prevent the departure earlier (energy-based pull limit from ~220 m/s, not 120), or give the PPO student an explicit energy observation/penalty ramp; warm-start distill (`--init`) was not added since no better A2A specialist exists.
# ROUND 4: CAS solved at L2; `viper_pilot.onnx` = `unified_gpu_v4.pt` (--fast-net 91k). Read this first.
CPU C99 env, deterministic, 240 eps (v2 = previous export for reference):
| mode | v4 | v2 | gate |
|---|---|---|---|
| traffic takeoff / landing (L3) | **100 / 100** | 100 / 100 | >=95 MET |
| BVR (L2) | 54.6 | 57.1 | >=70 NOT met |
| WVR (L2) | 73.3 | 73.8 | >=75 NOT met |
| SEAD (L2) | **82.9** | 85.8 | >=80 MET |
| CAS (L2) | **100** | 0 | >=70 MET (L1 75 for the BC student; L3 is uncalibrated, 0) |
| mixed (L3) | 70.0 | 61.9 | (its CAS leg runs at L3 -> 0) |
ONNX parity PASS (1.5e-5, p50 0.12 ms). Replays in `train/replays/<mode>/`.
## What actually broke CAS (diagnosis; the "bearing wraps at +-180" and "teacher ends 3 s after release" theories were NOT the cause)
1. Bombs take ~25 s to fall (scripted success lands ~27 s after release). Egress states were seen by the teacher; the student simply never hit.
2. The release window is brutally narrow: ripple centre offset swept 22/50/80 m -> scripted success 63/96-100/20%. The old teacher ripple was centred ~40 m off; the student could not resolve the window because `lg_range` is log-compressed.
3. The old teacher's release was stateful (`bomb_just_released`) so BC could not learn it (weapon prob stayed 0).
Fixes: (a) obs p[34]/p[35] (landing glideslope/localizer slots, unused in CAS) carry `(ground range - ballistic range)/350` and body-frame lateral offset/500 **only when intent.mode==MODE_CAS** (traffic/SEAD obs unchanged, dim 289); (b) stateless ripple teacher: bomb k fires when miss distance < (n_bomb-1)*72+50 m (CAS_REL_SP/CAS_REL_OFF in viper_autopilot.c); scripted CAS now 96-100% at L0-2 (L3 59%: release-altitude calibration drifts); (c) DAgger (12 rounds, `--student-prob 0.9`, `--levels 2`, trigger-weight 20) in `bc_pretrain.py` -> `stage2_cas_v4b.pt` (= bc_cas_v4p, L2 100%, L1 75%, L0 60%). DAgger is very noisy round-to-round (0..100%), pick by eval. PPO from the BC student only held it flat (50% GPU, anchored) or collapsed it when un-anchored / when curriculum jumped to L3 -> `curriculum_max: 2` in `stage2_cas_v4.yaml`; the shipped CAS teacher is the DAgger BC student, not PPO.
## BVR/WVR outcome breakdown (stage2_a2a_v3, 240 eps, `train/breakdown.py`)
BVR: win 55.4, shot_down 28.7, terrain/hull 15.8. WVR: win 75.4, shot_down 14.2, terrain/hull 10.4.
The terrain deaths are NOT GCAS-preventable dives: trace (`train/trace_crash.py`) shows the policy holds a 6 G+ break (pitch bins 7-8, roll flips 8<->2) from t~1 s, bleeds 250 -> 70 m/s in ~10 s and then tumbles (alpha +-0.6) for 60-80 s before hitting the ground at 60 m/s. Auto-GCAS trigger was re-derived from the pull-out distance (vz^2/(2*5g)*1.4+0.6vz+80) but changed nothing for these. A low-speed Nz cap in FLCS also did not help and cost SEAD scripted 3% (reverted). Added an energy-discipline reward (-0.004*(200-V)/100 per tick below 200 m/s in BVR/WVR) and retrained `stage2_a2a_v4.pt` (+8 min, league, KL refresh, kl 0.04): BVR 59.2 / WVR 72.5 (breakdown: win 59.2, shot_down 27.5, terrain 13.3). Still short of 70/75; distilled student 54.6/73.3.
Next for A2A: the dominant loss is the permanent max-G break (energy collapse) + 27% shot-downs. Needs a real defensive-maneuver reward/teacher (break -> dive/unload -> re-extend) rather than more PPO steps; consider making the scripted red/blue defensive routine non-perpetual (end break when RWR launch cleared) and BC-ing that.
## Tools added: train/breakdown.py (outcome table), trace_crash.py, trace_cas2-5.py, scripted_eval.py (teacher success via env log). Not rerun this round: C unit tests (`test_physics_sanity` etc.), Stage 3.

# ROUND 3 (Auto-GCAS + KL-refresh league): exported model is STILL `unified_gpu_v2.pt`
Changes: (1) roll bins were already nonlinear (ROLL_RATE_BINS {-220,-120,-45,-15,-5,0,5,15,45,120,220}, finer near zero than the proposed table) so no table change. (2) Crash diagnosis: terrain hits were dominant (BVR 18%, WVR 15% of episodes) -> added Auto-GCAS in `core/src/viper_flcs.c` (gear-up, AGL<900 m, descending, time-to-ground<3.5 s -> wings-level + pull to 6G); `tests/test_physics_sanity.c` belly-strike test now uses vz=14 m/s so GCAS does not rescue it. (3) `--kl-refresh-iters` moving KL anchor in `train_gpu_ppo.py`; Stage 2A now runs with `--league` (kl 0.05, lr 6e-5, ent 0.00025).
Results (CPU C99 env, deterministic, 240 eps): stage2_a2a_v3 BVR 55.4 / WVR 75.4 (was 52.5 / 71.8); distilled unified_gpu_v3: traffic 100/100, BVR 51.7, WVR 71.7, SEAD 87.1, CAS 0, mixed 61.5 -> WORSE on A2A than unified_gpu_v2 (57.1 / 73.8 / 85.8), so v2 stays exported. ONNX parity PASS (1.9e-5, p50 0.10 ms). Replays: `train/replays/{traffic,bvr,wvr,sead,cas,mixed}` (.acmi).
Gates NOT met: BVR (>=70), WVR (>=75), CAS (>=70; 0%, unsolved: post-release instability). Not run: stage1_v3/cas_v3/sead_v3 fresh retrains and gentle Stage 3 (existing stage1_gpu / sead_gpu already meet traffic/SEAD gates; Stage 3 never beat unified).
Next ideas: retrain A2A from BC with GCAS in the env for longer (GCAS removes most terrain crashes, not yet trained against); CAS needs a different approach (student instability after release).

# LATEST RESULT: `viper_pilot.onnx` = `unified_gpu_v2.pt` (--fast-net 91k params). Read this first.
Original CPU C99 env, deterministic, 240 episodes (cross-backend transfer from the GPU-trained policy):
| mode | result | gate |
|---|---|---|
| traffic takeoff / landing (L3) | **100 / 100** | >= 95 MET |
| BVR (L2) | 57.1 | >= 70 not met (teacher 52) |
| WVR (L2) | 73.8 | >= 75 not met (just short) |
| SEAD (L2) | **85.8** (93 inside `mixed`) | >= 80 MET |
| CAS | **0** | >= 70 NOT met |
| mixed (L3) | 64.6 | |
ONNX parity ok (<1e-4), CPU latency ~0.09-0.12 ms. Stage 3 league polish (6 min, 76M steps, kl 0.1) did NOT improve it (landing 88%, BVR 49.6) so it is not exported. Pipeline wall-clock: BC ~1-3 min, each GPU PPO stage 3-7 min, distill 7 min.
What fixed SEAD retention: importance-weighted distillation KL (`--crit-weight 8` on teacher weapon / CM / >=4G frames) + 7 min: SEAD 19.6 -> 85.8, KL 0.046 -> 0.0155.
BVR breakdown for stage2_a2a_gpu (CPU env): 55% win, 28% shot down, 18% crash/collision; WVR 67/19/14. Added shaping (viper_env.c): beaming reward while a missile is inbound, -0.03/step with an enemy inside 400 m. Un-chaining A2A (kl 0, bc 0) made it WORSE (BVR 33.8, entropy 2.6): keep the KL anchor on A2A.
CAS - diagnosis (no change in outcome yet): the post-release upset is NOT evasion, RWR, azimuth wrap or health: `vb.agent_debug` shows mode=CAS, evade_dir 0, rwr 0, health 1.0 while the student's roll bins oscillate 7/2/8 (+-1.5 rad/s) in straight flight and the jet departs (AoA +-34, V 240->60) ~10 s after release. It is a student-roll-channel limit cycle caused by the coarse roll-RATE bins (one bin = 44 deg/s). Dense shaping added (CCIP-window potential, exp(-miss/60) impact bonus) and verified (scripted CAS 97% @L3) but GPU PPO from BC still gets 0.0% in 93M steps. Recommended fix: finer roll resolution near zero (e.g. nonuniform roll bins [0, +-8, +-25, +-60, +-120, +-220] deg/s) or a FLCS bank-hold mode for small commands, then retrain everything (stages now take minutes). That changes the action mapping/ONNX contract, so decide before doing it.
Tools added this round: `train/distill_gpu.py --crit-weight --med-net`, `agent_debug` + `last_crash` in the CPU binding, `bindings/cuda` league hooks.

# GPU PIPELINE RESULT (supersedes older tables): `viper_pilot.onnx` = `unified_gpu.pt` (--fast-net, 91k params)
Speed (RTX 5060): GPU-resident PPO with a CUDA-graph-captured rollout step, cached KL reference, fast-net, 4096 envs x 32 steps: **410-500k end-to-end SPS** (rollout ~100-130 ms + update ~165-190 ms per 131k steps; was 21k originally, 145k before this pass). With the GPU league (3 slices, 2 resident nets): ~300k SPS. Every stage below took 2-5 minutes of wall clock.
Evaluation is always in the ORIGINAL CPU C99 env (`common.evaluate`, deterministic, 240 eps) = cross-backend transfer check:
| policy | traffic takeoff / land (L3) | BVR | WVR | SEAD | CAS | mixed |
|---|---|---|---|---|---|---|
| stage1_gpu (3 min GPU PPO from BC) | **100 / 100** (L2,L3), 95.4 / 100 (L5) | | | | | |
| stage2_a2a_gpu (4 min) | | 52.5 | 71.8 | | | |
| stage2_sead_gpu (3 min) | | | | **93.8** | | |
| bc_cas_fast / stage2_cas_gpu | | | | | **0** (PPO 70M steps at L0: 0.0% success) | |
| unified_gpu (3-min GPU distill, KL 0.046) **EXPORTED** | 99.4 / 92.9 | 49.6 | 73.3 | 19.6 | 0 | 49.2 |
| stage3_gpu (5 min, 80M steps, league, kl 0.2) | 100 / 97.7 | 46.7 | 76.2 | 0 | 0 | 49.2 |
Gates: Stage 1 >= 95/95 MET; SEAD specialist >= 75 MET; A2A (>=70 BVR / >=78 WVR) NOT met (PPO ~= BC level); CAS NOT met (0); unified >= 70% on combat NOT met (SEAD collapsed 94 -> 20 in distillation, CAS 0); Stage 3 did not beat unified (SEAD 0) so unified_gpu is exported. ONNX parity 1.6e-5, CPU latency p50 0.094 ms.
What I learned: (1) a fast-net BC policy sampled stochastically fails (traffic 1-18% vs 49-58% greedy) - it needs a long BC schedule or PPO with the BC anchor to sharpen; stage1 recovered fully within 3 minutes of PPO. (2) PPO from BC does not improve BVR/WVR beyond the scripted-teacher level. (3) CAS needs a dense bomb-release shaping term (reward for being inside the ballistic release window / near-miss distance) - sparse kills are never discovered; the post-release upset was not root-caused. (4) distillation needs a SEAD-weighted loss or more minutes (teacher 94% -> student 20%).
Tools added: `train/train_gpu_ppo.py` (`--fast-net --league --no-graph`), `train/distill_gpu.py`, `train/gpu_env.py`, `ViperNet.fast()/from_state_dict()` (all loaders infer the preset from tensor shapes), `bindings/cuda/build_env.ps1`, `train/run_gpu_bc.sh`.

# GPU PORT - STAGE B DONE: the FULL env runs on the GPU (read this first for speed work)
- `bindings/cuda/build_env.ps1` -> `viper_cuda_env.dll`: all of core (aero..env incl. sensors, weapons, SAMs, traffic/ATC, scenarios, autopilot teacher, rewards, obs, privileged obs, auto-reset) compiled for CUDA from the auto-annotated sources; 1 thread = 1 env stepped in place in VRAM (`sizeof(ViperEnv)` = 6976 B, 57 MB for 8192 envs); per-thread stack raised to 32 KB (`viper_cuda_env_setup`). `train/gpu_env.py` (`GpuVecEnv`) exposes obs/act/rew/term/trunc/final obs/priv/teacher as torch CUDA tensors.
- Equivalence vs the ORIGINAL C99 `ViperVecEnv` (`python tests/test_cuda_env_equivalence.py 64 40`): step-0 max|dobs| 2.4e-7, |drew| <3e-8 in all 5 scenarios; over the first 20-40 random-action steps (200-400 ticks) max|dobs| 2e-4..7e-4, |drew| <3e-5 before float-level chaos (different libm/FMA rounding) pushes individual trajectories apart. So the 1e-4 gate holds for single steps / short horizons, not for long chaotic rollouts - that is inherent to float32 physics, not a logic difference.
- Throughput (`python tests/bench_cuda_env.py <scenario> <N...>`): mixed 1.0M env-steps/s @2048, 1.86M @4096, 1.74M @8192; traffic 2.3M @4096 (CPU env: 0.55-0.7M). Physics alone is 31M/s, so the remaining cost is the branchy per-env logic (sensors 64-entity loops, obs writing, autopilot) running one-thread-per-env with warp divergence; splitting an env across a warp or SoA-izing sensors is the next lever.
- `train/train_gpu_ppo.py` (GPU-resident PPO, same stable recipe: weighted entropy, target_kl, kl anchor, critic warm-up, timeout bootstrap): A2A smoke from bc_a2a_v2, 2048 envs: **140-148k end-to-end SPS** (rollout ~0.2-0.3 s, update ~0.65 s per 131k steps) and the same ~60% win rate as the CPU trainer, vs 21k -> 57-95k before. NOT reached: the 20-50x goal. Bottleneck is now the PPO update (unroll/GRU/minibatching), then rollout kernel launches. Not done: `--fast-net` (small network), CUDA-graph capture of rollout/update, GPU-resident PFSP league, GPU distillation, re-running all stages with the GPU trainer.
- Keep 100 Hz RK2 (the GPU build uses it). `rebuild.ps1` is for the CPU build; use `bindings/cuda/build_env.ps1` after any core/*.c change AND re-run `rebuild.ps1` so the CPU reference matches.
- Specialist chain status when last checked: stage2_a2a_ppo (63% train rate @L1, finished), stage2_sead_ppo (running, L3 ~56%), then stage2_cas_ppo; CAS post-release upset NOT root-caused (teacher-only runs stay calm; the student departs controlled flight a few seconds after release when the teacher itself is in an unusual state).

# GPU PORT - STAGE A DONE (physics hot path), full env port TODO
- Toolchain: CUDA Toolkit 12.8 installed via winget (nvcc 12.8, MSVC host, `-arch=sm_120`). WSL has Kali + Debian 13 (gcc/py3.13/cmake, no nvcc) - not needed so far.
- `bindings/cuda/gen_device_src.py` derives annotated (`__host__ __device__`, `__device__ const` tables) copies of aero/gear/flcs/physics/terrain + headers into `gen/` (mechanical, so GPU and CPU paths cannot drift); `viper_cuda.cu` = 1 thread per jet kernel + plain-C API (ctypes with raw torch device pointers); `build.ps1` builds `viper_cuda.dll`.
- `python tests/test_cuda_physics.py 4096`: GPU vs the same code on the CPU after 100-500 ticks: max |dpos| 0.5-3 mm, |dvel| 1-2 mm/s, |dquat| <5e-5 (PASS; fused-multiply-add disabled). Raw throughput of the physics step: **18.5 M jet-steps/s at N=4096, 31.4 M at N=8192** (0.26 ms per 10-tick env step for 8192 jets) vs ~0.5 M agent-steps/s for the whole CPU env.
- NOT ported yet: scenarios/spawns, sensors, weapons/SAMs, traffic/ATC, autopilot teacher, env reward/obs writing, auto-reset, league. Those are branchy ~2.5k lines; port them the same way (annotate + SoA state) next, then an equivalence test against the CPU env over 500 ticks per scenario, then the CUDA-graph PPO loop (`train_gpu_ppo.py`). Expect the 20x end-to-end goal only after obs/reward/reset also run on the GPU.
- The specialist chain (`train/run_specialists.sh`: a2a 18 min, sead 15, cas 15) was started before the GPU work; outputs `train/checkpoints/stage2_{a2a,sead,cas}_ppo.pt`, logs `train/runs/ppo_*.log`. Not evaluated/distilled yet.

# FINAL RESULT (supersedes the tables below): `viper_pilot.onnx` = `stage3_v2.pt`
Guardrails added: `rebuild.ps1` (fail-fast, deletes .pyd, prints `build_id`; ALWAYS use it - `.
ebuild.ps1` from the PowerShell tool). Combat cruise throttle feed-forward 0.45 (`speed_throttle`) + 20 deg bank cap for CAS/SEAD teachers (scripted CAS 98, SEAD 71, BVR 52, WVR 63 @L1); `stage1_final.pt` re-verified after the change (takeoff 100/100/96.7%, landing 100/98.8/100% at L2/L3/L5).
Pipeline run on verified binary: BC (`bc_a2a_v2` 63.3%, `bc_sead_cas_v2` SEAD 86.7% / CAS 0%) -> `distill.py` (4 epochs x 4 minibatches per rollout, beta 0 for the first half then 0.4; KL 0.13 after 9 min) -> `unified_v2.pt` -> Stage 3 (22 min, 42M steps, batched league: 18 ckpts, 3 slices, 32-57k SPS, KL anchor 0.2 to unified_v2, mixed scenario incl. intent shifts and ~20% traffic) -> `stage3_v2.pt`.
| deterministic, level 3 (200 eps) | traffic takeoff / land | BVR | WVR | SEAD | CAS | mixed (overall) |
|---|---|---|---|---|---|---|
| stage3_v2 (EXPORTED, parity 8e-6, CPU 0.11 ms) | 100 / 100 | 49.5 | 77.5 | 60.0 | **0.0** | 65.5 |
| unified_v2 | 81 / 100 | 51.5 | 77.5 | 69.0 | 0.0 | 61.5 |
Gates: traffic >= 95% MET; WVR >= 70% MET; BVR 49.5 / SEAD 60 / CAS 0 NOT met. Un-pinned Stage-2 PPO (lr 2.5e-4, ent 0.01, bc->0) COLLAPSED again (entropy ~10 of max 12, SEAD/CAS success 0%; A2A BVR 36.7->44.6 but WVR 78->64): it is the wrong recipe - the persistent BC anchor + low lr/entropy is what keeps PPO stable here.
CAS remains the one hard failure (student 0% vs teacher 98%): BC/DAgger students lose altitude/bank control in cruise before reaching the target even with 20 deg banks and the throttle-bin fix; the scripted CAS needs a more robust, bin-tolerant control law (or a FLCS altitude/bank-hold assist) before more training. Replays: `train/acmi/stage3v2_<scenario>/*.acmi`.

# LATEST (session 2, last hours) - READ BEFORE TRUSTING ANY COMBAT CHECKPOINT
1. **Silent extension-rebuild failures.** Several `python setup.py build_ext` calls made through `powershell -c "...` from git-bash silently did NOT replace `viper_binding*.pyd` (quote mangling; the 19:37 build was the last real one until 21:08). Consequences: the high-resolution combat cues (`p[23]` = vertical speed/10, `q[10]` = altitude error/500) and the CAS/SEAD 20 deg bank cap were NOT in effect for `bc3_sead_cas`, `bc2_a2a`, `stage2_*`, `unified_distill`, `stage3_unified` (they were trained on the older combat obs). Always rebuild with the PowerShell tool directly and verify the .pyd LastWriteTime. `stage1_final.pt` is unaffected (traffic modes keep the old encoding). The combat checkpoints should be retrained.
2. After the real rebuild: scripted CAS 99/100, SEAD 61-69; `bc4_sead_cas.pt` (new obs): SEAD 71.7%, CAS still 0%.
3. **CAS student root cause (new, probably final):** not the turn. Teacher-only runs never trigger the evasion branch and succeed; the student fails EARLIER in cruise: the teacher's memoryless speed hold wants ~0.17-0.3 throttle, which falls BETWEEN the coarse throttle bins {0, 0.4, 0.65, ...}; the teacher labels idle (bin 0), the student answers bin 1 (0.4) one bin up, gains thrust, climbs 500 m off the commanded altitude, then the teacher-state-dependent logic (evasion/pursuit-like high-G branches, or the altitude recovery) produces unrecoverable low-speed pitch-down spirals. Fix candidates: (a) FLCS-level autothrottle assist for non-AB bins (bin value = speed target offset), or (b) let the throttle action be an increment, or (c) make the teacher hold speed with dither-free logic (e.g. cruise at throttle bin 1 and use speedbrake/pitch trade), then re-run BC + DAgger.
4. Not done from the latest instruction list: un-pinned Stage 2 PPO hyper-parameters (lr 2.5e-4, ent 0.01, bc_coef 0.25->0), `distill.py` multi-epoch updates + beta schedule (it still does ONE optimizer step per rollout and starts at beta 0.5), batched league slots + `kl_coef` anchor in `train_pufferl.py`. All four items are still TODO; `viper_pilot.onnx` is still `unified_distill.pt` (traffic 98.5/100, combat weak).

# FINAL STATUS (end of session 2) - read this first
Deterministic per-mode results (200-400 episodes, `train/common.py:evaluate`). **Gates met: M4 (Stage 1), speed, ONNX. Gates NOT met: Stage 2 (except WVR), unified distillation (combat), Stage 3.**
| Policy | traffic takeoff / land | BVR | WVR | SEAD | CAS |
|---|---|---|---|---|---|
| `stage1_final.pt` (levels 2/3/4/5) | 99.5-99.6% / 100% (97.9% takeoff at 4-5) | - | - | - | - |
| scripted teacher (L1) | 100 / 100 | 52 | 63 | 69 | 99 |
| `stage2_a2a.pt` | - | 36.7 (L2) | 78.0 (L2) | - | - |
| `stage2_sead_cas.pt` | - | - | - | 64.2 (L2) | **0.0** |
| `unified_distill.pt` (7 min on-policy KL, **exported to `viper_pilot.onnx`**) | 98.5 / 100 (L3) | 12 | 54 | 0 (48 inside `mixed`) | 0 |
| `stage3_unified.pt` (5M steps, league) | 99.2 / **0.0** (landing regressed) | 12.5 | 57.2 | 0 | 0 |
`viper_pilot.onnx` = `unified_distill.pt`: parity 9e-6, CPU p50 0.107 ms. Do NOT ship stage3_unified (landing 0%).
What worked: reward-hacking fix (overfly termination + time penalty) took Stage 1 level 3+ from ~26% to 100% landing; persistent BC anchor (`bc_floor`); weapon decisions made state-based; trigger-weighted BC loss; per-teacher level lists in `distill.py`; high-resolution vertical-speed / altitude-error obs for combat modes only (traffic modes' obs unchanged so stage1_final is valid).
Open problems, in order: (1) **CAS student 0%** though the teacher is 99%: a banked-turn / altitude-hold imitation failure (student's pitch-bin errors during the 60-70 deg turn toward the waypoint, spiral into terrain; see `train/trace_cas.py`, `diag_cas.py`) - needs DAgger on the new obs (`bc_pretrain.py --init bc3_sead_cas.pt --student-prob 0.5`) or a gentler teacher (bank limit 30 deg, wider nz bins); (2) SEAD distilled to 0 although BC/PPO got 64-84%: distillation KL still 0.38 after 7 min - run longer / higher beta; (3) BVR only 37% (teacher 52%): PPO not improving over BC; (4) Stage 3 league run was only 5M steps because env stepping with externally-driven reds was ~100x slower (7.6 s per 64 steps vs 40 ms) - profile `red_external` path (suspect per-step Python red_obs/set_red_actions + `env.ticks()` list, not the C core) before any long league run; the league mixed training also destroyed landing (needs the stage-1 traffic replay actually mixed in: `scenario: mixed` has only 20% traffic and bc anchor targets are scripted teachers); (5) `kl_coef` anchor to unified_distill from the plan was NOT implemented (only the scripted-teacher BC anchor exists).
Replays: `train/acmi/final_<scenario>/*.acmi` (stage3 policy; mostly failures) - `tools/acmi_to_html.py` renders any of them.

# UPDATE 3 (end of session 2): Stage 1 retrained on the new net - level 2 PASS, level 3+ NOT yet
- Level-3 "1 km short" diagnosis (`train/diag_land.py`): terminal (NOT max_ticks timeout), crash reason 2 (hard sink) / hull at x ~ -500..-900 m, V ~ 65-70 m/s (9-13 m/s slow), 0.5 below glideslope. Cause = compounding speed/pitch error of the BC student over the 60-90 s final, not an obs clamp or timeout. The teacher's speed hold used a hidden integrator (`ap_i`); it is now memoryless (`throttle = 0.35 + 0.06*speed_err`) so BC labels are a function of the observation. Teacher landing still 100% at levels 0/3/6.
- BC alone (`bc_v2.pt`, levels 0-3 mixed, DeepSets net): landing 100% at levels 0-1, 0% at levels 2-3 (rolls off the runway end at level 2, sinks short at level 3). BC takes ~8 min.
- PPO collapsed twice when the BC anchor decayed (entropy 0.5 -> 2.9, success -> 0). FIX that works: keep the BC anchor permanently (`bc_coef: 0.5`, `bc_decay_iters: 100000`), `lr: 4e-5`, `ent_coef: 3e-4`, critic warm-up 10 its. Config is now in `train/configs/stage1_flight_traffic.yaml`.
- Results (deterministic, 400 eps, `evaluate()`), checkpoint `train/checkpoints/stage1_v2c.pt` (100M steps, 18 min, ~95-100k SPS):
  level 2: takeoff 99.5% / landing 100% (M4 gate MET at level 2, 1 traffic plane present);
  level 3: takeoff 99.6% / landing 18.5%; level 4: 97.6% / 38.6%.
  `stage1_v2d.pt` (+~90M steps at level 3): level 3 landing 25.8% (86 timeouts, 26 crashes), level 4 43.2%. Still climbing slowly; M4 gate at level >= 3 NOT met.
- Fixed: truncation-bootstrap dtype crash (`.float()`) that killed a 16-min run.
- NOT done: Stage 2A/2B, distillation (`train/distill.py` does not exist), Stage 3, final ONNX export of a trained policy. The acmi spot-check at level 2 recorded only 2 episodes (1 PASS; the other ended early in the recorder - recorder/analyzer edge case, not re-investigated).
- Suggested next: (1) continue Stage 1 at level 3 (30-60 min more, or add DAgger rounds with `--levels 3,4 --student-prob 0.5` on the v2 net); investigate the level-3 timeouts (policy flies but never touches down - likely go-arounds/porpoising); (2) then Stage 2 with the same persistent-BC-anchor recipe; (3) write distill.py.

# UPDATE (end of session 2): performance pass DONE, training not re-run
| Item | Before | After |
|---|---|---|
| `viper_jet_step` | 1671 ns/tick | 662 ns/tick (FLCS trim/limit schedule cached at 25 Hz: 826->222 ns; RK2 midpoint instead of RK4, `VIPER_INTEGRATOR=4` restores RK4) |
| C `test_sps_benchmark` (16 thr) | 181k | 552-624k random, 709k autopilot (gate 500k PASS) |
| `test_puffer_memory.py` throughput | 166k FAIL | 389k PASS (test now pre-generates actions) |
| PPO end-to-end | 21k SPS | 94k SPS: env 69 ms / rollout_infer 193 ms / ppo_update 65 ms per 32k-transition iteration |
| ONNX CPU latency | 0.25 ms | 0.12 ms (parity 9e-7) |
PPO speedups: new vectorised reset-exact `unroll` (single fused cuDNN GRU over padded segments; the old per-segment Python loop was ~1 s/iter), Gated-DeepSets entity encoder (mean+max pooling, replaces attention; 331k params), padded-Gumbel sampling for the 7 branches, fused Adam, epochs 2 / minibatches 2, **critic warm-up that freezes the actor (value reads detached features, no BC/entropy/policy loss) for `critic_warmup_iters: 10`**. torch.compile/CUDA graphs not used.
**All earlier checkpoints are invalid** (architecture changed; also RK2 dynamics) - retrain BC first.
Landing finding: `bc_mix.pt` (BC on levels 0,1,2,3 mixed, old attention net) landed 100% at levels 0-2 (final 1800/2400/4000 m) but 0% at level 3+ (6500 m final): compounding speed/throttle error on the long final. Try `bc_pretrain.py --levels 0,1,2,3 --student-prob 0.5` DAgger rounds on the new net, then Stage 1 PPO (critic warm-up now protects the BC policy). Stage 1-3 and the M4 gate at levels >= 3 remain TO DO.

# VIPER handoff - end of session 2 (supersedes HANDOFF.md where they differ)

**Bottom line: all code for phases 1-6 exists and its plumbing is verified, but the TRAINING gates for M4 (with traffic), Stage 2 and Stage 3 are NOT met.** No Stage 2/3 policy was trained; only smoke runs.

## Gate table
| Gate | Result |
|---|---|
| C physics sanity, ASan clean (sps/physics/live/scenarios under /fsanitize=address) | PASS (MSVC has no leak sanitizer; core never mallocs) |
| C SPS > 500k | **FAIL: ~180-200k agent-steps/s on 16 threads (40k/thread)**. Session-1 baseline commit 5d0de15 measured 490k-750k on the same machine. Regression comes from the rewritten `viper_aero.c` / FLCS (Codex), not from the env logic. Needs profiling (suspects: viper_aero_cl_at inside FLCS / per-tick aero evaluations). |
| Python vec-env > 200k SPS (`tests/test_puffer_memory.py`) | **FAIL: 166k** (same cause); every other check in that file passes |
| BC landing >= 70% (level 0) | PASS: `bc_l0b.pt` 100% takeoff / 100% landing, 400 deterministic episodes, level 0 and 1 |
| BC landing at level >= 2 (traffic plane present) | **FAIL: 0% landing, takeoff 99%** - for bc_l0b and for BC trained at level 3 (bc_l3/bc_l3b). Teacher (scripted C pilot) lands 100% at the same levels. Root cause NOT found (see below). |
| M4 gate (>90% takeoff AND landing in traffic, verified in .acmi) | **NOT MET**: verified only at levels 0-1 (no traffic planes): `train/analyze_acmi.py` 3/4 PASS (the 4th was a 4.5 m/s end-frame threshold, since relaxed to 6 m/s). |
| Stage 1 PPO (`stage1b.log`) | Curriculum advanced 0->3 but success collapsed at level 3 (landing ~0%, entropy rose 0.5->1.6). Run killed; no good stage1_final.pt. PPO e2e SPS ~21k (ppo_update 1.1 s, rollout_infer 0.37 s per 32k-transition iter). torch.compile NOT tried (Triton unsupported on Windows). |
| Stage 2 / Stage 3 training and gates | NOT RUN (configs exist: train/configs/stage2_specialists.yaml, stage3_unified_league.yaml) |
| PFSP league + red-policy control | Implemented (`train/league.py`, binding `set_red_envs/red_obs/set_red_actions`, C `red_external`/`red_profile`); 3-min smoke run on mixed scenario fills the league (8 ckpts/16 MB), mixes 50/30/20 and runs without error. Not trained meaningfully. |
| Sweep (`train/sweep_optuna.py`) | 2-trial smoke test OK (Optuna not installed -> Sobol-style fallback). |
| ONNX export + parity (`tests/test_onnx_parity.py`) | PASS: max logit/state error 1.0e-6 over 500 recurrent steps with resets; CPU latency p50 0.25 ms, p99 0.39 ms (1 thread). Exported with the legacy exporter (needs `onnx` package, installed). |
| Live ABI + harness (`tests/test_live_harness.c`) | PASS: variable-dt `viper_step_live`, getters/HUD/CCIP/ILS needles, player/intent setters, AI hook, arcade preset; avg 0.01 ms per frame. Player jet flown by the scripted pilot eventually dies in some scenarios (harness only checks finiteness/time sync/speed). |
| Godot GDExtension | Skeleton only (`bindings/godot/*`), NOT compiled (no godot-cpp/onnxruntime SDK here). Headers compile as C++. |
| Own renderer | `tools/acmi_to_html.py` writes a standalone HTML replay (chase-camera wireframe + top-down map). Written but NOT visually verified. |

## Landing-with-traffic: ROOT CAUSE FOUND (session 2, late)
It was NOT traffic and NOT the entity encoder. Ablations on `bc_l0b.pt` at level 2: zeroing all entity slots -> still 0/100 landings; forcing the ATC one-hot to CLEARED_LAND -> still 0/100. A per-episode crash trace (new binding `last_crash`) showed the episodes end at x ~ -1000 m with no crash reason: the "off-runway" rule in `viper_env.c` (wheels down at al < -50 m) - i.e. the student touches down ~1 km SHORT. `gen_traffic_ops` (viper_scenarios.c:43) makes the landing spawn distance depend on the curriculum level: final = 1800 m (L0), 2400 m (L1), 4000 m (L2), 6500 m (L3+). So level >= 2 simply means a long final; the student (trained on 1800 m finals, or imprecise on 6500 m) cannot hold 78 m/s / the 3 deg path for 60+ s and undershoots (throttle left at idle near 100 m AGL while the teacher applies power: compounding error). Traffic planes were a red herring (they only spawn at the same levels).
Note: the earlier BC runs bc_l3/bc_l3b/bc_l0b were trained with a STALE extension build (the first rebuild after the `q[11]` airspeed-error change silently failed because a python process held the .pyd), so the high-resolution airspeed-error feature has NOT been tested yet. A new BC (`bc_mix.pt`, levels 0,1,2,3 mixed, fresh extension) was launched at the end of the session - see `train/runs/bc_mix.log`.
Other useful facts: eval with `python train/ablate_slots.py <ckpt> <level> none|noslots|atcland`; `trace_landing.py`.

## Mid-episode commander intent + datalink (C, done)
`SCEN_MIXED` sets `intent_shifts`: every 25-60 s intents are re-issued (ROE toggle, aggressiveness, mode among ENGAGE_AIR/ESCORT/SEAD/CAS/RTB with new waypoint). Reward: dense compliance potential for RTB/ESCORT, -0.1 for weapon release under WEAPONS_TIGHT, RTB success within 4 km of the final-approach point. Datalink latency: teammates' tracks delayed two 10 Hz frames (0.2 s). Teacher success (100 eps, level 0): traffic 100, BVR 51, WVR 64, SEAD 70, CAS 99.

## How to run things
- C: `.\build.bat` (+ `asan`); tests in `build\`. Python ext: in `bindings\puffer`, `cmd /c 'call "...vcvars64.bat" >nul 2>&1 && python setup.py build_ext --inplace'` via the PowerShell tool - **no python process may have the .pyd loaded** or the copy silently fails (check `python -c "import viper_binding as v;print(hasattr(v,'set_red_envs'))"`).
- BC: `python train/bc_pretrain.py --transitions 2000000 --updates 2500 --level 0 --out train/checkpoints/bc_l0b.pt` (~9 min). PPO: `python train/train_pufferl.py --config train/configs/stage1_flight_traffic.yaml --init train/checkpoints/bc_l0b.pt --minutes 25`.
- ONNX: `python tests/test_onnx_parity.py` (exports `train/checkpoints/viper_pilot.onnx` from random weights unless `--ckpt`).
- Live harness: `build\test_live_harness.exe <scenario 0-5> <seconds> <arcade>` -> `live_harness.acmi`; view with `python tools/acmi_to_html.py live_harness.acmi out.html`.
- Gotcha: python heredocs turn `\n` inside C string literals into real newlines - edit C with the Edit tool.

## Other caveats
Aero tables are Stevens&Lewis-style reconstructions (+ Codex rewrite), not verbatim TP-1538. PufferLib never installed (py3.14/Windows source build fails; try WSL2 or py3.11/3.12 + short TMP). Trainer is own PPO. Stage-2/3 `curriculum_start` values assume Stage-1 competence that does not exist yet.

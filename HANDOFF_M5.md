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

## Landing-with-traffic mystery (highest priority next)
Facts: students crash 100% of landings whenever `curriculum_level >= 2` (traffic planes spawn: `nt = level/2`), regardless of whether trained on level 0 or 3 data, and also when BC is trained on level-3 data and evaluated at level 0 (so it is not just distribution shift). Teacher succeeds. Trace of a level-3 student (`python train/trace_landing.py <ckpt> 3`) shows it drifting on throttle/roll from ~100 m AGL (teacher says throttle mil, student idle) then diverging laterally. `ATC_GO_AROUND` is set by `viper_atc_update` but the autopilot ignores it (obs one-hot flips only). Ideas not yet tried: ablate traffic slots / ATC one-hot from obs in BC; check `viper_separation_check` collisions (traffic is spawned on the pattern legs that cross the final); DAgger/student-prob collection; weighting throttle branch in critical-landing windows; check whether level-3 BC data contains many go-around-labelled states.
Also: the intent speed feature was changed to airspeed error ((des_speed - V)/60) in `viper_env.c` (q[11]); it did not fix landing but is kept.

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

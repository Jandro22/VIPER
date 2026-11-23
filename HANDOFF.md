# VIPER handoff (status at end of session 1)

Implementing the TDD "Project VIPER" (C99 F-16 6-DOF + combat sim `libviper`, RL training on top).
Repo: `C:\Users\Jandro\Documents\ChatGPT\ProjectPlanes` (git repo, **no commits yet**, everything untracked).
Machine: Windows 10, MSVC 2022 (no gcc/clang/make), Python 3.14, RTX 5060 (torch 2.11+cu128 installed, CUDA works), 10c/16t CPU.

## Milestone status
| M | State | Gate |
|---|---|---|
| 1 core 6-DOF/gear/FLCS/ACMI | DONE | `build\test_physics_sanity.exe` PASS (1G trim, 9G turn, takeoff, landing, crash detection, 1M fuzz steps, valid .acmi) |
| 2 traffic/sensors/weapons/scenarios/autopilot/env | DONE | SPS 756k (random) / 1.01M (autopilot) agent-steps/s on 16 threads; ASan clean (MSVC has no LeakSanitizer; core never mallocs) |
| 3 PufferLib binding | DONE (own CPython ext, NOT real PufferLib) | `python tests/test_puffer_memory.py` PASS; 657k SPS |
| 4 network + BC + Stage 1 | **IN PROGRESS** | gate (>90% takeoff/pattern/landing success verified in .acmi) NOT yet met/evaluated |
| 5 Stage 2/3 curriculum, PFSP league, ONNX export, Godot GDExtension | NOT STARTED | |

## Build / run
- C tests: `.\build.bat` (add `asan` for ASan build into build\asan; run asan exes via vcvars env or the ASan DLL is not found). Exes in `build\`: test_physics_sanity, test_sps_benchmark, test_scenarios.
- Python ext: from `bindings\puffer`: `cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && python setup.py build_ext --inplace'` (run via the PowerShell tool; running it through git-bash `cmd /c` hung once). Rebuild after ANY core/*.c or binding.c change.
- Scripted-pilot check: `build\test_scenarios.exe 40 0` (episodes, level).
- Gotcha: when editing files via python heredocs, `\n` inside C strings gets turned into real newlines; use the Edit/Write tools for C source.

## Layout (see TDD for spec)
core/include: viper_types.h (all structs/consts), viper_math.h, viper_dynamics.h (internal aero/gear/flcs/physics API), viper_env.h (public ABI, obs 284 / act 7 branches bins 11,11,7,5,2,5,4), viper_sim.h (internal traffic/sensors/weapons API), viper_acmi.h, viper_f16_tables.h.
core/src: aero, gear, flcs, physics, terrain, traffic, sensors, weapons, scenarios, autopilot, env, acmi.
bindings/puffer: binding.c (zero-copy vec env + C thread pool, acmi recording, set_curriculum, teacher_actions, privileged), viper_puffer.py (ViperVecEnv), setup.py.
train/: models/entity_attention.py (355k params), common.py (evaluate(), config reader), bc_pretrain.py, train_pufferl.py (own recurrent PPO, NOT PufferLib), analyze_acmi.py, configs/stage0_sanity.yaml + stage1_flight_traffic.yaml, checkpoints/ (bc.pt, stage0.pt, stage1.pt), runs/stage1.log, acmi/.

## Known issues / honest caveats
- F-16 aero tables are Stevens&Lewis-STYLE reconstructed from memory, NOT verbatim NASA TP-1538 (header says so). Lift/drag via CL(alpha)+polar. Peak Nz in 9G test only 8.4.
- PufferLib could not be installed: pip must build numpy/Cython from source on py3.14/Windows and fails (LNK1104, likely >260-char path; untested guess). Options: short TMP path / long paths, Python 3.11-3.12, or WSL2 (available). binding.c and the PufferEnv adapter in viper_puffer.py are unverified against real PufferLib.
- Scripted autopilot success @level0 (40 eps): traffic 34, BVR 22, WVR 29, SEAD 37, CAS 0 (single bombing pass kills nothing). Level-0 BVR/WVR is exploitable by random missile spam (reds don't evade).
- Datalink 0.2 s latency not implemented. Pitch Nz bins are nonuniform (-3,-1.5,0,.5,1,1.5,2.5,4,6,7.5,9).
- Landing failures: at least some are tail strikes when flare pitch >~12 deg.
- Trainer: truncations not bootstrapped; early curriculum advance is noisy (jumped 2->4 within a few iterations on few episodes).

## M4 results so far
- BC (3M transitions, 5000 updates, level 3, `train/checkpoints/bc.pt`): deterministic eval takeoff 99.5% (214/215), landing 54.1% (46/85), all 86.7%.
- Stage 1 PPO was launched as a detached process (PID 31572): `python train/train_pufferl.py --config train/configs/stage1_flight_traffic.yaml --init train/checkpoints/bc.pt --minutes 28`, log `train/runs/stage1.log`, checkpoint `train/checkpoints/stage1.pt` (saved every 25 iters and at end; line starting `saved` in log = finished). At last look: iter 180, 5.9M steps, curriculum level 7 (config curriculum_max 8), rolling success ~69-81% (drifting down at level 7). May finish on its own (~28 min wall budget) - check whether the process is still alive before launching another.

## Next steps (in order)
1. Wait for / inspect Stage 1; then `python -c` using `train/common.py:evaluate(net, dev, 'traffic', level, episodes=400, acmi_dir='train/acmi')` on stage1.pt vs bc.pt (start from level 3-4; level 7 has many traffic planes), then `python train/analyze_acmi.py train/acmi/*.acmi` for the .acmi verification. Gate: >90% success. Likely needs: more landing training (landing is the weak mode - consider separate takeoff/landing weighting, longer run, lower entropy, better teacher landing/flare to avoid tail strikes), fixing curriculum advance (min episodes, per-mode success), bootstrapping on truncation.
2. Commit the repo (user has not asked yet; `.gitignore` already excludes build outputs/checkpoints). Commit trailer: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
3. M5: stage2/3 configs, PFSP league (64 checkpoints RAM, 50/30/20 sampling), commander-intent changes mid-episode, protein sweep script (needs real PufferLib or own random/Bayesian sweep), `train/models/export_onnx.py` (ActorOnly wrapper in entity_attention.py is export-ready: GRUCell, obs+h_in -> logits+h_out; check <1 ms CPU), Godot GDExtension skeleton in bindings/godot (viper_step_live not yet written; ViperPhysicsPreset exists in ViperWorld).
4. Fix known issues above (verify/replace aero tables, CAS teacher, red evasion).

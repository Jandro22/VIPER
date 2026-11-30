# VIPER

[![CI](https://github.com/Jandro22/VIPER/actions/workflows/ci.yml/badge.svg)](https://github.com/Jandro22/VIPER/actions/workflows/ci.yml)

A standalone C99 six-degree-of-freedom air-combat sim with a neural fighter pilot. The pilot is a 960 KB GRU network that flies the AI jets; you fly with War Thunder-style mouse aim, and the replay theater is inspired by Ace Combat.

![VIPER duel over the alpine cloud sea](docs/media/hero.jpg)

## Download and play

**[Latest release: VIPER-v1.0.zip](https://github.com/Jandro22/VIPER/releases/latest)**

The zip contains `VIPER.exe`, a single self-contained Windows program with the neural weights, fonts and sounds built in. Extract it and run `VIPER.exe`. Windows 10 or later, 64-bit, with an AVX2 processor.

Windows SmartScreen may warn on first launch because the executable is not code-signed. To check the download, compare its hash with the one in the release notes:

```powershell
Get-FileHash .\VIPER.exe -Algorithm SHA256
```

## Results

One network flies all six missions. The final model was trained once (one seed, 130.9 million decisions in 29 minutes) and evaluated greedily on 500 fixed seeds per cell. DR is the domain-randomisation scale: 0 is the nominal world, 1 is fully randomised. Figures are win or success rate in percent, with 95 % Wilson intervals on the network.

| Mission | Network, DR 0 | Script, DR 0 | Network, DR 1 | Script, DR 1 | Random, DR 1 |
|---|---|---|---|---|---|
| Beyond visual range | 37.4 [33.3, 41.7] | 37.0 | **49.8** [45.4, 54.2] | 22.6 | 1.4 |
| Within visual range | 59.2 [54.8, 63.4] | 58.4 | **42.6** [38.3, 47.0] | 31.8 | 1.0 |
| Mixed | 77.2 [73.3, 80.7] | 75.4 | **69.8** [65.6, 73.7] | 62.6 | 10.8 |
| Air-defence suppression | 94.8 [92.5, 96.4] | 97.0 | 95.4 [93.2, 96.9] | 96.8 | 54.8 |
| Ground attack | 100.0 [99.2, 100.0] | 100.0 | 36.6 [32.5, 40.9] | **94.0** | 0.0 |
| Traffic and landing | 100.0 [99.2, 100.0] | 100.0 | 96.0 [93.9, 97.4] | 96.0 | 0.0 |

"Script" is the hand-written pilot on the same interface and seeds; "Random" is a policy picking uniformly among the legal actions.

**The pre-registered gates were not passed.** The gates were fixed in [`train/prereg.yaml`](train/prereg.yaml), where later amendments are recorded alongside the lines they replace.

| Gate | Result | Threshold | Outcome |
|---|---|---|---|
| Air-defence suppression, normalised score, DR 1 | 0.976 | at least 0.864 | Pass |
| No wasted or duplicate anti-radiation shots | 0 | 0 | Pass |
| No regression, DR 1 win rate (traffic, BVR, WVR) | 96.0, 49.8, 42.6 % | at least 7.4, 5.6, 9.6 % | Pass |
| Ground attack, normalised score, DR 1 | 0.389 | at least 0.532 | **Fail** |
| BVR exchange ratio, normalised score, DR 0 | 0.714 | at least 0.810 | **Fail** |
| Training seeds | 1 | 5 | **Fail** |

Limits on what these numbers show:

- Robust ground attack was not learned. The network matches the script in the nominal world and falls far behind it under randomisation.
- With one training seed there is no estimate of seed-to-seed variation.
- Traffic scores equal the script's exactly, so they don't separate the network from the script.
- The table was measured on 26 November 2026. The simulator has changed since, including added aircraft collision avoidance. Raw results are in [`results/final_eval.json`](results/final_eval.json).

Reprint the table and gate outcomes from the raw results (needs the Python extension, NumPy and PyTorch):

```powershell
python train\eval_matrix.py --load results\final_eval.json --prereg train\prereg.yaml --rung unified
```

### Next run (registered, not yet trained)

Amendment 6 in [`train/prereg.yaml`](train/prereg.yaml) registers a v3 pilot to retry the failed gates. It uses five training seeds of 10⁹ decisions each, with the same gates and evaluation as before. Its configuration is [`train/configs/v3_final.yaml`](train/configs/v3_final.yaml):

- **Larger pilot:** a GRU 192 wide (was 128) and one residual LayerNorm block before the action heads, about 500,000 weights in total. That takes 0.078 ms per decision at p99, inside the 0.125 ms budget. Larger shapes were measured and miss it.
- **DR prediction:** a training-only head that predicts the hidden randomisation (wind, mass, air density) from the pilot's memory.
- **Per-mission critic:** one value head per mission, and a randomisation curriculum per mission that reaches full DR by halfway through the run.
- **Ground attack:** the student flies a growing share of the episodes, then also learns from reward from 60% of the run onward.

The C99 runtime reads the new format (VNN4: residual blocks, a GRU up to 512 wide, optional float16 weights) and still loads every earlier file unchanged. `tests/test_nn_c99.py` checks both formats against PyTorch.

### Uncertainty sweeps

[`train/uq_sweep.py`](train/uq_sweep.py) asks how outcomes change when real-world parameters are uncertain, and which ones matter. It works by varying the simulator's own parameters: missile kill probability (jet-launched and SAM), radar and IR range, datalink loss, track position and velocity error, and sensor latency. All of them are off by default, so normal runs are unchanged. The core also logs each kill chain (detection, launch, hit or miss, kill) with timestamps.

```powershell
python train\uq_sweep.py screen --scenario sead --seeds 512
python train\uq_sweep.py sweep --scenario bvr --n 64 --seeds 32 --out build\uq\uq_bvr.json
python train\uq_sweep.py recover --sweep build\uq\uq_bvr.json --truths 12 --episodes 128
```

- **`screen`** moves one parameter from its low to its high end on the same seeds and gives each effect with a 95% interval.
- **`sweep`** runs a Sobol sensitivity analysis. It includes a dummy parameter that changes nothing, so only effects above the noise floor count as drivers.
- **`recover`** checks whether hidden parameters can be inferred back from observed outcomes (rejection ABC).

First results, with scripted pilots on both sides, flown on the laptop:

- **SEAD:** jet-launched kill probability (the HARMs) drives the win rate, +0.43 ± 0.04 from low to high. SAM kill probability, radar range and sensor noise had no measurable effect on the win rate.
- **BVR:** only missile kill probability (+0.06 ± 0.03 win, +0.11 ± 0.03 own losses, since both sides' jets fire) and IR range register. The fight is mostly decided by chance at this scale.
- **Sobol on BVR:** epistemic shares of 0–10% and a noise floor near 1, so it ranks nothing yet. Separating these small effects needs far more episodes than a laptop run.
- **Recovery:** true parameters fall inside the 90% interval about 90% of the time, but the posteriors are barely narrower than the priors. The outcomes carry little information about these parameters.

These describe this simulator under these priors. They are not predictions about real systems.

## Showcase

| Spectate with live neural brain graphs | Hologram replay of a 2v2 furball |
|---|---|
| ![Spectate with live neural brain graphs](docs/media/neural_spectate.jpg) | ![Hologram replay of a 2v2 furball](docs/media/replay_hologram.jpg) |

Missile cam, held with Space, following an AIM-9X:

![Missile camera following an AIM-9X](docs/media/missile_cam.jpg)

## Modes

- **WVR Dogfight:** close-range fight starting at 13 km, with AIM-9X and guns.
- **BVR to Merge:** starts at 32 km with the full loadout, through to the merge.
- **Ace Gauntlet:** three named aces in order, with repairs between waves: KESTREL-1 (scripted rookie), VANGUARD-1 (veteran, 0.6 s reaction time), and SOL-1 (neural ace).
- **2v2 Furball:** you and the neural wingman VIPER-2 against two bandits.
- **Spectate:** watch the AI fly itself, with the live neural brain graph.
- **Missile cam:** hold Space to follow a launched missile.
- **Replay theater:** hologram view, 3D director, chase cameras for each side, and free orbit, with play, pause and 1×/2×/4× speed.

Every fight takes place over the **Isle of Man**. The terrain is real elevation data from the open Copernicus GLO-30 model, resampled to a 40 m grid covering 54 km × 54 km, with Snaefell (617 m) as its highest point and open sea beyond the coast. `--procedural` brings back the generated mountains. To build a `.vmap` for another area from a GLO-30 tile, use `tools/build_vmap.py`. In Python, `env.use_island()` puts the CPU training scenarios on the island: SAM sites and CAS targets are placed on land. The CUDA simulator keeps its procedural terrain.

## Controls

| Key | Action |
|---|---|
| Mouse | Aim (the jet follows) |
| W / S | Pitch |
| A / D | Roll |
| Q / E | Rudder |
| Wheel, Shift / Ctrl | Throttle |
| B (G gear) | Airbrake |
| C | Free look |
| Right mouse | Padlock the bandit |
| Z | Zoom |
| V | Camera view |
| Left mouse | Vulcan cannon |
| Space (tap) | Fire missile |
| Space (hold) | Missile cam |
| 1 / 2 | AIM-9X / AMRAAM |
| X / middle mouse | Target |
| F | Flare salvo |
| G / T | Neural brain graph |
| Esc | Pause |
| R | Rematch |
| F11 / Alt+Enter | Fullscreen |
| F1 | Controls screen |
| Tab | Spectate: next jet |

## Under the hood

- **Simulation:** `core/` is `libviper`, a C99 library with the six-degree-of-freedom flight model, weapons, sensors and terrain. The viewer and the tests build on it directly.
- **Pilot:** a 5 Hz GRU network with weights stored as `train/checkpoints/final/viper_pilot.bin`. The C99 implementation picks the same actions as the trained model in all 480 parity test cases (largest logit difference about 1e-5).
- **Flight control:** the FPEC and the flight control system live in `core/`, with envelope limits on dynamic pressure, angle of attack and G.
- **Performance:** on the development machine (RTX 5060), uncapped frame time at 1440×810 was under 4.5 ms across the duel, spectate and replay views.

## Build from source

You need Windows, Visual Studio or the Build Tools with the C++ x64 tools, and Python 3 on your `PATH` (used to pack the weights and sounds into the executable). The scripts find Visual Studio with `vswhere`; to use a specific install, set `VIPER_VCVARS` to its `vcvars64.bat`.

A clone has everything the build needs, including the pilot weights in `train/checkpoints/final/`.

Development viewer (console build, downloads raylib 6.2 on first run):

```powershell
.\build_viewer.ps1
```

Single-file release build, written to `build\VIPER.exe`:

```powershell
.\build_release.ps1
```

C tests:

```powershell
.\build.bat
```

This writes the test programs to `build\`. CI runs on pushes to `master` and on pull requests: it runs the C tests (the slow flight controller gates in their own job), builds both executables, and checks the C99 pilot against PyTorch.

One test is known to fail and CI leaves it out: `test_dlz_drift` rejects the committed launch-zone table because `viper_weapons.c` has changed since the table was built. Its numerical comparison is within limits (mean difference in kill probability 0.014 against a limit of 0.05, largest 0.093 against 0.15). Rebuilding the table needs a CUDA GPU (`tools\build_dlz.ps1`).

## Driving the game from code

The development build (`build_viewer.ps1`) can be run entirely through text, so a script or a coding agent can play, inspect and test it without looking at the screen. Screenshots are kept for questions that are really about pixels. `VIPER.exe` contains none of this.

```powershell
python tools\viperctl.py launch
python tools\viperctl.py load wvr seed 7 player countdown
python tools\viperctl.py step 600
python tools\viperctl.py describe
python tools\viperctl.py click pause.main_menu
python tools\viperctl.py stop
```

`launch` keeps one hidden game process alive between commands. It steps at a fixed 1/60 s, so the same commands always give the same result. `help` lists every command:

- **`describe`** gives the screen as text: which screen, the IDs that can be clicked, the visible text, the aircraft in view and where, and layout problems.
- **`inspect`** dumps one subsystem as JSON: `ui`, `camera`, `physics`, `neural`, `audio`, `input`, `animation`, `match`, `renderer`, `performance` or `timeline`.
- **`click`** takes a widget ID such as `main_menu.settings` or `settings.bloom`; `key`, `hold` and `mouse` queue input; `set` changes a setting.
- **`assert`** checks the UI (overlapping, off-screen or overflowing widgets), the state, non-finite physics, and the rendered frame (black frame, NaN or Inf in the HDR buffer).
- **`render-report`** reads the frame back: luminance and clipping, NaN/Inf, and which aircraft and missiles are on screen, in front of the camera and not behind terrain.
- **`rewind`**, **`goto`** and **`replay-check`** restore a snapshot (one is taken every second) and replay the recorded input, comparing every tick with the first run.
- **`repro save`** writes the session's commands and per-tick fingerprints to a `.viper` file. Running it later with `--ctl-script` reports the first tick where the simulation diverges and which fields changed. A step that hits a non-finite value saves one by itself, in `build\repro\`.
- **`fuzz`** clicks, types and flies at random, guided by which screens and transitions it has not yet seen. It saves every failure it finds, minimised, as a `.viper` file.
- **`corpus`** replays every file in `tests\corpus`.

```powershell
.\build\viper_viewer.exe --ctl-script tests\corpus\menu_walk.viper
```

The same commands are available to coding agents as an MCP server, `tools\viper_mcp.py`, which `.mcp.json` registers for this folder. It provides `viper` (any command), `viper_screenshot` and `viper_restart`.

## Layout

- `core/`: `libviper`, the C99 simulation
- `tools/`: the raylib viewer and the asset packers
- `train/`: training code and checkpoints
- `tests/`: physics, weapons, flight controller and parity tests
- `assets/`: sounds and fonts

## License

The project's code, sounds and pilot weights are released under the [MIT License](LICENSE). The Michroma and Aldrich fonts keep their SIL Open Font License, and raylib keeps its zlib/libpng license; see [CREDITS.txt](CREDITS.txt).

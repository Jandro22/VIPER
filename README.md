# VIPER

A standalone C99 six-degree-of-freedom air-combat sim with a neural fighter pilot. The pilot is a 960 KB GRU network that flies the AI jets; you fly with War Thunder-style mouse aim, and the replay theater is inspired by Ace Combat.

![VIPER duel over the alpine cloud sea](docs/media/hero.jpg)

## Download and play

**[Latest release: VIPER-v1.0.zip](https://github.com/Jandro22/VIPER/releases/latest)**

The zip contains `VIPER.exe`, a single self-contained Windows program with the neural weights, fonts and sounds built in. Extract it and run `VIPER.exe`. Windows 10 or later, 64-bit, with an AVX2 processor.

Windows SmartScreen may warn on first launch because the executable is not code-signed. To check the download, compare its hash with the one in the release notes:

```powershell
Get-FileHash .\VIPER.exe -Algorithm SHA256
```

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
- **Pilot:** a 5 Hz GRU network with weights stored as `train/checkpoints/final/viper_pilot.bin`. The C99 implementation matches the trained model exactly on all 480 parity test cases.
- **Flight control:** the FPEC and the flight control system live in `core/`, with envelope limits on dynamic pressure, angle of attack and G.
- **Performance:** on the development machine (RTX 5060), uncapped frame time at 1440×810 was under 4.5 ms across the duel, spectate and replay views.

## Build from source

You need Windows, Visual Studio 2022 with the C++ tools, and Python 3 on your `PATH` (used to pack the weights and sounds into the executable).

Development viewer (console build, downloads raylib 6.2 on first run):

```powershell
.\build_viewer.ps1
```

Single-file release build, written to `build\VIPER.exe`:

```powershell
.\build_release.ps1
```

## Layout

- `core/`: `libviper`, the C99 simulation
- `tools/`: the raylib viewer and the asset packers
- `train/`: training code and checkpoints
- `tests/`: physics, weapons, flight controller and parity tests
- `assets/`: sounds and fonts

## Credits

See [CREDITS.txt](CREDITS.txt) for the raylib, Michroma and Aldrich attributions.

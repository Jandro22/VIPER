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

One network flies all six missions. The table below is the pilot that ships with the game: it was trained once (one seed, 130.9 million decisions in 29 minutes) and evaluated greedily on 500 fixed seeds per cell. A later pilot that [passes the gates](#v3-the-registered-retry-passed) is not in the game. DR is the domain-randomisation scale: 0 is the nominal world, 1 is fully randomised. Figures are win or success rate in percent, with 95 % Wilson intervals on the network.

| Mission | Network, DR 0 | Script, DR 0 | Network, DR 1 | Script, DR 1 | Random, DR 1 |
|---|---|---|---|---|---|
| Beyond visual range | 37.4 [33.3, 41.7] | 37.0 | **49.8** [45.4, 54.2] | 22.6 | 1.4 |
| Within visual range | 59.2 [54.8, 63.4] | 58.4 | **42.6** [38.3, 47.0] | 31.8 | 1.0 |
| Mixed | 77.2 [73.3, 80.7] | 75.4 | **69.8** [65.6, 73.7] | 62.6 | 10.8 |
| Air-defence suppression | 94.8 [92.5, 96.4] | 97.0 | 95.4 [93.2, 96.9] | 96.8 | 54.8 |
| Ground attack | 100.0 [99.2, 100.0] | 100.0 | 36.6 [32.5, 40.9] | **94.0** | 0.0 |
| Traffic and landing | 100.0 [99.2, 100.0] | 100.0 | 96.0 [93.9, 97.4] | 96.0 | 0.0 |

"Script" is the hand-written pilot on the same interface and seeds; "Random" is a policy picking uniformly among the legal actions.

**The shipped pilot did not pass the pre-registered gates.** The gates were fixed in [`train/prereg.yaml`](train/prereg.yaml), where later amendments are recorded alongside the lines they replace.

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

### v3: the registered retry passed

Amendment 6 in [`train/prereg.yaml`](train/prereg.yaml) registered a v3 pilot to retry the failed gates, with the same gates and evaluation as before. Five seeds of 10⁹ decisions each were trained, one checkpoint per seed was selected on separate selection seeds, and all five were evaluated once on the registered seeds (500 episodes per cell, 1 December 2026). Win or success rate in percent, mean over the five seeds with the lowest and highest seed:

| Mission | v3, DR 0 | Script, DR 0 | v3, DR 1 | Script, DR 1 |
|---|---|---|---|---|
| Beyond visual range | 81.9 (71.2 to 92.4) | 37.0 | 67.0 (59.2 to 72.8) | 22.6 |
| Within visual range | 63.9 (59.8 to 72.2) | 58.4 | 63.6 (57.2 to 70.4) | 31.8 |
| Mixed | 83.4 (80.8 to 85.6) | 75.4 | 74.8 (74.0 to 75.8) | 62.6 |
| Air-defence suppression | 97.0 (all 97.0) | 97.0 | 96.8 (96.6 to 97.0) | 96.8 |
| Ground attack | 99.9 (99.4 to 100.0) | 100.0 | 92.9 (86.6 to 95.8) | 94.0 |
| Traffic and landing | 97.5 (88.0 to 100.0) | 100.0 | 94.4 (88.0 to 96.2) | 96.0 |

| Gate | Result | Threshold | Outcome |
|---|---|---|---|
| Air-defence suppression, normalised score, DR 1 | 1.001 | at least 0.864 | Pass |
| No wasted or duplicate anti-radiation shots | 0 | 0 | Pass |
| No regression, DR 1 win rate (traffic, BVR, WVR) | 94.4, 67.0, 63.6 % | at least 7.4, 5.6, 9.6 % | Pass |
| Ground attack, normalised score, DR 1 | 0.988 | at least 0.532 | Pass |
| BVR exchange ratio, normalised score, DR 0 | 9.92 | at least 0.810 | Pass |
| Training seeds | 5 | 5 | Pass |

- A normalised score is 0 for the random policy and 1 for the script. The exchange ratio's score is large because the script's own ratio is low (0.89); by seed the pilot's is 19.3, 9.5, 2.7, 9.9 and 3.0, so it varies widely between seeds.
- It is well above the script beyond visual range, in the mixed mission and, under randomisation, within visual range (about 5 points above it there at DR 0). It matches the script in air-defence suppression and is slightly below it in ground attack at DR 1 and in traffic.
- The game still ships the earlier pilot. The raw v3 results are not in the repository yet.

The configuration is [`train/configs/v3_final.yaml`](train/configs/v3_final.yaml):

- **Larger pilot:** a GRU 192 wide (was 128) and one residual LayerNorm block before the action heads, about 500,000 weights in total. That takes 0.078 ms per decision at p99, inside the 0.125 ms budget. Larger shapes were measured and miss it.
- **DR prediction:** a training-only head that predicts the hidden randomisation (wind, mass, air density) from the pilot's memory.
- **Per-mission critic:** one value head per mission, and a randomisation curriculum per mission that reaches full DR by halfway through the run.
- **Ground attack:** the student flies a growing share of the episodes, then also learns from reward from 60% of the run onward.

The C99 runtime reads the new format (VNN4: residual blocks, a GRU up to 512 wide, optional float16 weights) and still loads every earlier file unchanged.

### Interface extension (optional)

The simulator now writes 15 extra inputs after the original 1,627: the mission, and for ground attack the bomb release geometry (fine along-track and cross-track error, time to release, whether the release point is past, and height against the 3,600 m floor). The original inputs, the actions and the shipped pilot are unchanged. A pilot trained with `--ext 1` reads the extra inputs and is exported as VNN5, whose header declares every input and output shape; the runtime refuses a file whose shapes differ from its own. `--init` with `--ext 1` widens an earlier pilot with zero weights, so it starts out choosing exactly the same actions.

An exploratory candidate ("brain v2": these inputs, mission conditioning, a layer-normalised GRU and an HL-Gauss critic together) was trained on five seeds of 10⁹ decisions. On development seeds, not the registered ones, it was above v3 in win rate at DR 1 by 11.8 ± 6.1 points beyond visual range and 11.4 ± 9.8 within (paired over seeds, 95 %), with no mission measurably worse. Its shape (507,072 weights) takes 0.077 to 0.081 ms per decision at p99 in two runs, inside the 0.125 ms budget. Because four things changed at once, the gain cannot be attributed to any one of them.

Amendment 11 then registered it as the arm `brain2`, with the v3 conditions unchanged. That registration is weaker than v3's: it came after the five seeds had trained and after the development comparison. It was run once on the registered seeds (1 December 2026) and **passed every gate**: normalised scores 1.001 for air-defence suppression (at least 0.864), 1.018 for ground attack (at least 0.532) and 15.41 for the exchange ratio (at least 0.810), no wasted shots, and DR 1 win rates of 96.0, 77.2 and 72.7% in traffic, beyond and within visual range. Win or success rate in percent, mean over five seeds with the 95% interval over seeds:

| Mission | `brain2`, DR 0 | `brain2`, DR 1 | v3, DR 1 (mean) | Script, DR 1 |
|---|---|---|---|---|
| Beyond visual range | 88.7 [82.4, 94.9] | 77.2 [73.0, 81.3] | 67.0 | 22.6 |
| Within visual range | 68.9 [66.2, 71.6] | 72.7 [70.2, 75.1] | 63.6 | 31.8 |
| Mixed | 83.4 [82.2, 84.7] | 75.8 [74.6, 77.1] | 74.8 | 62.6 |
| Air-defence suppression | 97.0 | 96.9 [96.4, 97.3] | 96.8 | 96.8 |
| Ground attack | 100.0 | 95.7 [95.0, 96.5] | 92.9 | 94.0 |
| Traffic and landing | 100.0 | 96.0 | 94.4 | 96.0 |

The game still ships the earlier pilot.

`tests/test_nn_c99.py` checks every format against PyTorch, stage by stage: entity tokens, ownship encoding, attention result, memory, mission conditioning, each residual block and the outputs.

### Training options under test

All off by default. Each is a separate option of `train/train_gpu_ppo.py`, so it can be tried on its own.

| Option | What it does |
|---|---|
| `--cas-offaxis 120`, `--cas-inside 0.3` | Ground-attack training starts: heading up to 120° off the run-in; 30% of starts already inside the release distance |
| `--cas-eye-lo 0.5` | Draws each ground-attack episode's visual range from 0.5 to 1 times normal. Ground targets are briefed, so this changes how a target is reported, not whether it is known |
| `--prev-dropout 0.5` | In half the episodes the pilot sees its previous steering choices as zeros (the scripted teacher still sees them) |
| `--change-weight 3` | Triples the imitation weight where the teacher changes target, weapon or steering reference |
| `--self-attn 1` | Self-attention over the entity tokens |
| `--film 1` | Mission conditioning: the mission one-hot scales and shifts the memory output (needs `--ext 1`) |
| `--ln-gru 1` | Layer-normalised GRU |
| `--value-bins 101` | HL-Gauss distributional critic (training only) |
| `--priv-ext 1` | The critic also reads 80 further hidden values: site timers and multipliers, randomisation, switches (training only) |

The selection evaluation always flies the standard starts. The scripted pilot wins 91 to 95% of 128 ground-attack episodes on the new starts (93% on the standard ones).

**Brain budget** (p99 0.125 ms per decision), measured pinned to one performance core of the development laptop, whose clock speed varies between runs. For the v3 shape reading the extension, median decision times are 0.053 ms; mission conditioning and the normalised GRU add 1 to 3%; self-attention adds about 40% (0.074 ms), with a p99 of 0.125 to 0.136 ms in two runs, so it is at the budget rather than clearly inside it.

`scripts/arc/ablations.sh` queues the registered ground-attack ablations (amendment 8): ten arms, three seeds each.

### Uncertainty sweeps

[`train/uq_sweep.py`](train/uq_sweep.py) asks how outcomes change when real-world parameters are uncertain, and which ones matter. It works by varying the simulator's own parameters:

- missile kill probability, separately for blue jets, red jets and SAMs;
- radar range, separately for blue jets, red jets and SAM batteries;
- IR and visual range for each side;
- datalink loss, track position and velocity error, and sensor latency.

All of them are off by default, so normal runs are unchanged. The core also logs each kill chain (detection, launch, hit or miss, kill), with a timestamp, the actor's side and the range.

Either pilot can fly the blue jet: the scripted tactician, or the shipped neural pilot through its C99 runtime (`--pilot neural`). The neural pilot flies every mission here, including CAS, which the game normally hands to the tactician. `--pilot both` runs the screen for each pilot and reports the neural-minus-scripted difference of every effect. `--red` picks who flies the red jets.

```powershell
python train\uq_sweep.py screen --scenario cas --pilot both --seeds 512
python train\uq_sweep.py screen --scenario bvr --seeds 512 --island --sep-km 60 90
python train\uq_sweep.py screen --scenario sead --pilot both --seeds 512 --sam-doctrine 1
python train\uq_sweep.py sweep --scenario bvr --n 64 --seeds 32 --out build\uq\uq_bvr.json
python train\uq_sweep.py reference --scenario bvr --n 2048 --seeds 16 --out build\uq\ref_bvr.json
python train\uq_sweep.py recover --sweep build\uq\ref_bvr.json --truths 20 --episodes 128 --stats killchain
```

- **`screen`** moves one parameter from its low to its high end on the same seeds and gives each effect with a 95% interval.
- **`sweep`** runs a Sobol sensitivity analysis. It includes a dummy parameter that changes nothing, so only effects above the noise floor count as drivers.
- **`reference`** flies random draws from the priors as a reference set for recovery.
- **`recover`** checks whether hidden parameters can be inferred back from what is observed (rejection ABC). It can use the outcomes alone, or the outcomes together with the kill-chain statistics (hit rate per side, detection and launch timing).

Results from the laptop (512 seeds per screen; red flown by the tactician):

- **CAS:** the neural pilot's gap is not a sensor problem.
  - None of the parameters affect the scripted pilot, and sensor noise, latency and datalink loss have exactly zero effect on either pilot.
  - The one parameter that moves the neural pilot is its visual range. Below about 0.8 times the default it never finds the convoy (2.6% wins at 0.6 times). Above the default it gains nothing: 0.39 at 1.0 times, 0.34 at 2.0 times.
  - So its 38% against the tactician's 94% (at the same seeds) comes from the policy, not from what it can see.
- **SEAD:** the HARMs' kill probability decides the fight, about +0.43 win from low to high for both pilots. SAM kill probability has no effect on the win rate.
  - The kill-chain log shows why. The SAMs do fire in about 40% of episodes, but the scripted jet defeats 268 of 272 SAM missiles by manoeuvre before any reach the fuze, and kill probability is only rolled at the fuze.
  - The neural pilot draws far fewer SAM shots (0.35 per episode against 1.03), and a few more of them hit.
- **BVR:** the neural pilot wins more often (0.49 against 0.27) and responds more to its own missiles' kill probability (+0.16 win against +0.09).
  - Red's kill probability cuts the neural pilot's win rate more than the scripted one's (−0.10 against −0.03).
  - Radar range moves the first detection by only about 0.3 s: the fights start inside detection range, so the search phase hardly plays a part.
- **BVR from beyond detection range** (`--sep-km 60 90`, scripted pilots): radar range now drives detection. From 0.6 to 1.2 times range, first detection comes 53 s sooner and 33 km further out (at the default 8–31 km start it was 0.3 s). The win rate still does not move (+0.01 ± 0.04): the scripted pilots' fights are decided at the missile exchange, not by who sees first.
  - Over the island (`--island`), terrain masking delays the first detection by about 2 s on average. The effects are otherwise the same.
- **Why the CAS gap and the SAM result** (instrumented, nothing rebalanced):
  - The scripted CAS pilot bombs the briefed strike point by CCRP and never needs to see the convoy. 39% of its releases at 0.6 times visual range come before any sighting.
  - The neural pilot releases in only 39% of episodes, although at 1.0 times it sights the convoy at 12 km. The next section traces why.
  - Of 529 SAM missiles in 512 SEAD episodes, 6 reached the fuze. 57% lost guidance because their own battery went dark: 157 shut down for an inbound HARM and 94 followed their emission-blink schedule. Most of the rest ran out of energy after launches near the edge of their reach (27.5 km on average).
- **Recovery at the default start range:** with 2048 reference draws, posteriors are calibrated (the truth falls inside the 90% interval 75–100% of the time) but no narrower than the priors, whether the outcomes alone or the kill-chain statistics are used.
  - A linear fit across the draws explains at most 12% of any statistic's variance, and 0–3% for the hit rates and timings.
  - These BVR fights barely respond to the parameters, so no choice of statistic can recover them. The 5–35% narrowing of earlier small runs (64 reference samples) was sampling noise.
- **Recovery from 60–90 km** (1024 reference draws, 20 hidden parameter sets of 128 episodes each): the kill-chain statistics now identify blue radar range.
  - Its posterior is 56% narrower than the prior, on the procedural terrain and over the island, and holds the truth in all 20 cases.
  - From the outcomes alone it narrows by 1–2%. No other parameter narrows by more than 6% either way.

### Why the neural pilot misses its ground attacks

Measured on 384 CAS episodes, with the scripted tactician asked what it would do at every decision of the neural pilot:

- **It rarely starts anything new.** When the tactician would start a bomb request and the pilot has not, the pilot agrees on 3.0% of decisions (0.1% at 0.6 times visual range). Once it is requesting, it agrees on 100%. Starting an extension away from the target: 4.9%. Staying in one: 100%.
- **It never sets up a second pass.** While extending, the tactician would turn back on 262,023 decisions, and the pilot did so on none. All 209 episodes without a release request ended at the 150 s time limit, still extending, 82 km away on average.
- **Low starts decide it.** 216 of the 384 episodes start less than 2,000 m above the target. The pilot wins 12% of those (the tactician 92% of the same starts) and 81% of those starting above 3,600 m.
- **With shorter visual range it asks too late.** At 0.6 times, the bomb's impact point was already past the target in 37 of the 49 episodes that armed it, and none of those released.

How the shipped weights were trained ([`train/configs/v2_final.yaml`](train/configs/v2_final.yaml)) fits this. Ground attack was learnt by imitation only, with no reward signal, so reward shaping played no part. The observation includes the previous weapon and steering choices, and in tactician-flown episodes a bomb request starts on only 0.18% of decisions and an extension on 0.26%. "Repeat the last choice" is then almost always right in training. No training code has been changed.

Hiding the previous choices from the shipped pilot while it flies (128 episodes, same measurements) does not fix this:

| Previous-choice inputs | Won | Requested a bomb |
|---|---|---|
| As flown | 32% | 38% |
| Only the weapon held at its starting value | 31% | 37% |
| Only the steering choices held at their starting values | 0% | 0% |
| All held at their starting values, or zeroed | 0% | 0% |

- **The weapon input is not what holds it back.** Hiding it changes almost nothing.
- **The pilot relies on the steering input.** Without it, it starts and drops extensions again and again (866 starts in 128 episodes) and never sets up an attack.
- **This does not test training.** A pilot trained without these inputs, or with them randomly dropped, could behave differently. That needs a training run.

### SAM doctrine 1 (optional)

`set_sam_doctrine(1)` in Python, or `--sam-doctrine 1` in `uq_sweep.py`, changes two things. A battery skips its scheduled emission blink while one of its missiles is flying, and it launches only if the missile can reach the target within 35 s, allowing for how fast the target is closing or opening. Shutting down for an inbound HARM is unchanged. Doctrine 0, the default, behaves as before.

512 SEAD episodes on the same seeds, scripted blue pilot:

| | Doctrine 0 | Doctrine 1 |
|---|---|---|
| SAM missiles fired | 529 | 195 |
| Mean launch range | 27.5 km | 24.4 km |
| Reached the fuze | 6 | 2 |
| Guidance lost to the battery's own blink | 94 | 0 |
| Guidance lost to a HARM shutdown | 157 | 128 |
| Win rate | 95.5% | 95.9% |
| Blue jet lost | 1.0% | 0.2% |

- **It does not make the SAMs more dangerous.** About 1% of missiles reach the fuze under both doctrines. SAM kill probability still has no effect on the win rate with either pilot.
- **The HARM shutdown now dominates.** It ends guidance for 128 of the 195 missiles, and most of the rest run out of energy or are decoyed.
- **The neural pilot** draws fewer SAM shots (0.12 per episode against 0.35), and a larger share of them hit (29% against 8%). Its win rate is 93.6% against 94.9%, a difference not tested for significance.

These describe this simulator under these priors. They are not predictions about real systems.

### Coast and handoff (optional)

Two more bits of `set_sam_doctrine`: **2**, a missile that loses both command track and seeker steers at the predicted target for up to 8 s and resumes if either returns; **4**, another site tracking the same jet can take over its guidance. `1` is doctrine 1 above, and the bits add (`7` is all three).

128 SEAD episodes per row on the same seeds, scripted blue pilot, up to two sites:

| Setting, original interceptor | SAM missiles | Reached the fuze | Blue jet lost | Win rate |
|---|---|---|---|---|
| Original | 134 | 2 | 1.6% | 95.3% |
| Coast | 137 | 1 | 0.8% | 96.1% |
| Handoff | 133 | 2 | 1.6% | 95.3% |
| All three bits | 52 | 0 | 0.0% | 96.9% |

**Coast and handoff do not get the original missile to its target.** It is launched at about 27 km on average and covers only about 23 to 25 km in its first 45 s. Coast works as intended (targets dropped because a site switched off fell from 64 to 8), but those missiles then run out of energy or flight time, or hit the ground. Differences of a few missiles between rows are noise.

### Longer-reach interceptor (optional)

Bit **8** replaces the interceptor with a generic medium-range one: about 65 s of flight, peak Mach 3, and a still target at 5 km reached out to 46 km (original 26 km; head-on at 250 m/s, 62 against 37 km). Sites launch to 40 km instead of 35, the discipline gate of bit 1 uses this missile's own flight path, and the pilots' site-range cues follow. The figures are in [docs/PHYSICS_SOURCES.md](docs/PHYSICS_SOURCES.md).

128 SEAD episodes per row on seeds not used while building it:

| Sites | Interceptor | SAM missiles | Reached the fuze | Blue jet lost | Win rate |
|---|---|---|---|---|---|
| Up to 2 | Original | 149 | 0 | 0.0% | 96.1% |
| Up to 2 | Longer reach (8) | 186 | 16 | 8.6% | 88.3% |
| Up to 2 | Longer reach, discipline and coast (11) | 171 | 13 | 9.4% | 87.5% |
| Up to 4 | Original | 224 | 1 | 0.8% | 92.2% |
| Up to 4 | Longer reach (8) | 307 | 19 | 10.9% | 82.0% |
| Up to 4 | Longer reach, discipline and coast (11) | 314 | 17 | 10.9% | 81.2% |

- **Ground defences now show up in the results.** Blue losses go from under 1% to about 10%.
- **Most missiles still miss** (about 92 to 95%), mostly while still holding their target: they run out of energy or flight time, or fly into the ground.
- **SAM kill probability is still not resolved.** In `uq_sweep.py screen` (128 seeds, bits 11), raising it from 0.5 to 1.3 times changed the win rate by -0.8 ± 1.5 points. With so few missiles reaching the fuze, it needs far more episodes.
- **The launch gate is open to change.** It looks 60 s ahead, the missile's full flight. A 35 s limit fired about half as many missiles for a similar number of hits with up to two sites, and fewer hits with up to four. The sample is too small to choose on.

### Sensor physics (optional)

`env.set_rf(flags)` replaces parts of the sensor model: knife-edge diffraction over terrain, radar-equation detection with aspect-dependent cross-section and a look-down clutter notch, VHF search and X-band fire-control radars at the sites, noise jamming with burn-through, one-way warning receivers, and a cloud deck that blocks infrared and visual sensors. All of it is off by default. The equations, their sources, which numbers are this simulator's own assumptions and what is left out are in [docs/PHYSICS_SOURCES.md](docs/PHYSICS_SOURCES.md).

```powershell
python train\uq_sweep.py screen --scenario sead --pilot scripted --seeds 128 --island --rf 15 --jam-w 1000 0 --sam-doctrine 11
```

Against a 1 kW self-protection jammer, a site's fire-control radar burns through at about 16 km (42 km without jamming). That comes from an anti-jamming margin of 20 dB that was set to give this distance, so vary it along with the jammer power. Over the island with all the physics on and the longer-reach interceptor, the jammer cuts site launches from 281 to 45 in 128 episodes. `tests/test_rf.c` checks each effect.

### Neural ground-defence operator (optional, exploratory)

`env.set_sam_external(True)` hands the sites to an outside decision maker, the way opposing jets can already be flown from outside. Once a second each site sees its own state, the aircraft it can place (by its own radar, a neighbour's, or its optical tracker; otherwise only a bearing, if the aircraft is transmitting), inbound anti-radiation missiles, the other sites and its own interceptors. It answers with a target, a radar mode (off, search, track), hold or launch, and an optional 5, 10 or 20 s shutdown ([`core/include/viper_sam.h`](core/include/viper_sam.h)). The built-in doctrine can answer in the same actions. The default sites and the pilot's interface are unchanged.

Two more settings, both off by default:

- **A defended convoy** (`env.set_defended_strike(3, 2)`): 1 to 3 sites stand 2 to 8 km from the target of a ground-attack episode, and the bombers also carry two anti-radiation missiles.
- **An optical tracker** (`env.set_sam_optics(20000)`): a passive sensor that places aircraft within 20 km in clear sight, with the radar off. Its range is an assumption of this simulator. Without it a silent site has no range to anything, so it cannot choose when to light up.

The operator:

- **Reward:** health taken from attacking aircraft, plus 0.5 per aircraft brought down, minus 1 per site lost, 0.05 per interceptor, and up to 3 for the convoy's four armoured vehicles, shared by the episode's sites.
- **Network:** the pilot's design at about 300,000 weights ([`train/models/sam_policy.py`](train/models/sam_policy.py)). It exports as a VNN5 `.bin` with its own schema hash, and `libviper` runs it (`viper_sam_think`).
- **Training:** [`train/train_sam.py`](train/train_sam.py) imitates the doctrine first, then runs PPO on the defended convoy against the scripted tactician, with the longer-reach interceptor, coast, handoff, the sensor physics and jammers in half the episodes. Three seeds of about 300 million decisions have been trained (results below).
- **Checks:** `tests/test_sam.c` (observation, actions, rewards, defended convoy), `tests/test_sam_nn.py` (PyTorch against C99), the external-action cases of `tests/test_cuda_env_equivalence.py`, and `tests/test_sam_train.py` (train, resume, export, evaluate).

**Hand-written rules on the defended convoy.** The pop-up ambush ([`train/sam_rules.py`](train/sam_rules.py)) stays dark until an aircraft is within 16 km, then lights up, fires, and shuts down when an anti-radiation missile comes in. 128 episodes on the same seeds, scripted attacker:

| Sites | Reward per episode | Convoy destroyed | Attack succeeded | Blue jet lost | Sites lost | Radar on |
|---|---|---|---|---|---|---|
| Every radar off | −2.95 | 98% | 94% | 0% | 0% | 0% |
| Built-in logic | −1.64 | 44% | 32% | 41% | 39% | 54% |
| The same doctrine through the new actions | −1.62 | 44% | 34% | 43% | 38% | 56% |
| Pop-up ambush, 16 km | −1.51 | 44% | 36% | 48% | 40% | 34% |

- **Hiding no longer pays here.** Ambush against silence, paired: reward +1.44 ± 0.42. It stays ahead for any convoy weight above about 0.35.
- **The ambush is not shown to beat the built-in sites.** It transmits less and spends fewer interceptors (3.6 against 4.4), but the paired reward difference is +0.14 ± 0.46. At 14 km it is +0.26 ± 0.45 and at 18 km +0.07 ± 0.45.
- **Against the shipped neural pilot, silence still wins** (−0.83 against −1.42 for the ambush). That pilot destroys under 1% of an undefended convoy, so there is nothing to protect. Training therefore uses the scripted attacker.
- **With the sites as the only target** (`--scenario sead`, the built-in doctrine's usual mission), silence also still wins; the ambush loses 79% of its sites against 95% for the built-in logic.

```powershell
python train\eval_sam.py --episodes 128
```

**The trained operators** on 1,024 episodes of the defended convoy, against the scripted attacker they trained on (evaluation seeds of their own; the three seeds shown as a range):

| Sites | Reward per episode | Convoy destroyed | Episodes with a blue jet lost | Sites lost | Radar on |
|---|---|---|---|---|---|
| Every radar off | −2.96 | 99% | 0% | 0% | 0% |
| Built-in logic | −1.49 | 40% | 46% | 40% | 54% |
| Pop-up ambush, 16 km | −1.12 | 37% | 56% | 36% | 30% |
| Neural operator | +0.91 to +1.00 | 4 to 7% | 90 to 92% | under 1% | 38 to 55% |

Paired against the ambush rule they gain 2.0 to 2.1 reward per episode. Losing almost no sites suggests they exploit habits of the scripted attacker, and the margin does not carry over to the neural attackers. One seed each of v3 and brain v2, neither trained on a defended convoy:

| Attacker | Sites | Reward per episode | Convoy destroyed |
|---|---|---|---|
| v3 | Every radar off | −1.10 | 13% |
| v3 | Built-in logic | −1.90 | 32% |
| v3 | Neural operator | −1.04 to −1.37 | 18 to 25% |
| Brain v2 | Every radar off | −0.76 | 8% |
| Brain v2 | Built-in logic | −2.49 | 42% |
| Brain v2 | Neural operator | −1.13 to −1.66 | 21 to 31% |

The neural operators beat the built-in sites against both, but switching every radar off still does as well or better: these attackers destroy less of a convoy when nothing transmits. Two-sided training would need an attacker that learns on the defended convoy first, and there is no trainer for both sides together.

### Helicopter mission (optional, no pilot trained yet)

[`core/include/viper_helo.h`](core/include/viper_helo.h) is a generic helicopter: a six-degree-of-freedom body with rotor thrust, ground effect, vortex-ring thrust loss and a power limit, flown through an inner loop. [`core/include/viper_helo_env.h`](core/include/viper_helo_env.h) puts it in a mission of its own, on the CPU and the GPU, separate from the jet environment: fly in from 9 to 12 km over the Isle of Man and destroy a convoy of four vehicles.

- **Weapon:** four generic anti-armour missiles with semi-active laser homing, 0.5 to 8 km. The helicopter has to keep sight of the target while the missile closes the last 2 km.
- **Defence:** up to three passive optical and infrared teams that also hear a close helicopter, and from level 2 a radar that cues them with the return of the airframe or of the rotor's blade flash. Terrain and trees block sight.
- **Pilot's view:** its own state, the contacts, and an 11×11 patch of ground height, canopy and exposure around it. Five times a second it picks a target, speeds, a height mode, a turn and whether to fire.
- **Network:** two small strided convolutions read the patch into the jets' entity brain with a layer-normalised GRU, 342,214 weights ([`train/models/helo_policy.py`](train/models/helo_policy.py)). It exports as a VNN5 `.bin` that `libviper` runs (`viper_helo_think`).
- **Training:** [`train/train_helo.py`](train/train_helo.py) imitates the scripted pop-up attack first (optional), then runs PPO. A 67 s smoke run checks the path; **no pilot has been trained.**
- **Checks:** `tests/test_helo.c` and `tests/test_helo_env.c`, `tests/test_helo_nn.py` (PyTorch against C99), `tests/test_helo_equivalence.py` (CPU against GPU) and `tests/test_helo_train.py` (train, resume, export, evaluate).

**Scripted baselines** on 128 episodes per level, same seeds (`python train\eval_helo.py --episodes 128 --seed 910003`):

| Level | Script | Reward per episode | Vehicles destroyed (of 4) | Whole convoy | Shot down | Crashed |
|---|---|---|---|---|---|---|
| 2 | Do nothing | −2.99 | 0.00 | 0% | 0% | 0% |
| 2 | Fly in high | −0.62 | 1.62 | 22% | 16% | 1% |
| 2 | Nap-of-the-earth pop-up | +0.77 | 2.47 | 31% | 1% | 3% |
| 3 | Do nothing | −2.99 | 0.00 | 0% | 0% | 0% |
| 3 | Fly in high | −0.76 | 1.66 | 21% | 25% | 0% |
| 3 | Nap-of-the-earth pop-up | +0.85 | 2.50 | 34% | 2% | 0% |

The pop-up script's pop-up height and waiting time were tuned once, on a different set of level 2 seeds. On these seeds it beats flying in high by +1.39 ± 0.39 (level 2) and +1.61 ± 0.41 (level 3) reward per episode, paired. Air defence and missile numbers are game-balance assumptions ([docs/PHYSICS_SOURCES.md](docs/PHYSICS_SOURCES.md), section 7).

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

Every fight takes place over the **Isle of Man**. The terrain is real elevation data from the open Copernicus GLO-30 model, resampled to a 40 m grid covering 54 km × 54 km, with Snaefell (617 m) as its highest point and open sea beyond the coast. `--procedural` brings back the generated mountains. The cumulus deck sits at 6,000–7,800 m, above the altitude where fights begin, so the island stays in view. `--cloud-base` and `--cloud-thick` move it (a base of 0 turns it off). To build a `.vmap` for another area from a GLO-30 tile, use `tools/build_vmap.py`. In Python, `env.use_island()` puts the training scenarios on the island, on the CPU simulator and on the GPU (`GpuVecEnv.use_island()`, which copies the terrain into device memory). SAM sites and CAS targets are placed on land.

The viewer also draws the island's land cover, forests, buildings, roads, bridges and runways. For the jets these are scenery: they fly over the heights alone, and trees and buildings neither block their sight nor collide. The helicopter mission also reads the forest and town classes as canopy that blocks sight. The map file adds these layers from three open datasets: land cover from ESA WorldCover, building footprints from Overture Maps, and roads and runways from OpenStreetMap. Version 1 and 2 files still load. To build the extra layers, pass `--worldcover`, `--osm` and `--overture` to `tools/build_vmap.py` (needs `osmium`, `shapely` and `geopandas`). Features tagged as military are left out.

#### Tactical map layers (for ground units, not yet used by any mission)

Version 3 of the file keeps the version 2 contents byte for byte and appends what a ground unit needs, all from OpenStreetMap:

- **Road graph:** 14,763 junctions and way ends, 16,549 edges in three road and four speed classes, and 236 bridges that can be destroyed and repaired.
- **Water:** rivers, canals and streams as barriers on the 40 m grid, with the cells where a road crosses them (bridge or culvert) and 48 fords.
- **Places:** the airfields at Ronaldsway, Andreas and Jurby (marked disused) with their runways, harbours including Douglas, Ramsey and Peel, towns, villages and 61 major junctions.

[`core/include/viper_tactical.h`](core/include/viper_tactical.h) answers questions about it on the CPU: cross-country speed for wheeled, tracked and foot movement (surface class, slope, water, fords), whether a straight line can be driven, cover and concealment including inside and beside buildings, whether a street is wide enough, and the quickest road route around destroyed bridges. The slope and the building and road indexes are computed when the map is opened. The factors are this simulator's assumptions ([docs/PHYSICS_SOURCES.md](docs/PHYSICS_SOURCES.md), section 8). Of the 48 bridges that carry a road over a river, destroying one leaves its two ends connected by another route in 35 cases and cuts them apart in 13.

To add the layers to a version 2 file (needs `osmium`, `shapely` and `pyproj`):

```powershell
python tools\vmap_tactical.py core\data\isle_of_man.vmap build\dem\isle-of-man-latest.osm.pbf core\data\isle_of_man.vmap
```

`tools\dev_test.ps1 test_tactical` checks the queries on a made-up map with known answers and on the island.

Over the island, terrain line of sight is exact:

- **Accuracy:** the ray is checked at the grid's own 40 m resolution, with a pyramid of block maxima so it costs about 2 µs on the CPU. The original check took 32 samples along the ray, which stepped over Snaefell on 68% of the summit-grazing rays in `tests/test_terrain_los.c`.
- **Curved Earth:** the Earth bulges under the ray, with a 4/3 effective radius for radar and radio and 7/6 for the eye. Two aircraft at 50 m lose each other on radar at about 57 km.
- **What it covers:** radar, IR and visual detection, SAM search and command guidance, missile seekers and the datalink. The datalink only passes a jet's tracks when it has line of sight to a teammate.

`set_terrain_los()` turns the exact check on for the procedural terrain too. Otherwise the procedural terrain keeps the original check, so default results are unchanged. On the GPU the island costs 10–33% of the throughput.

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
- **Pilot:** a 5 Hz GRU network with weights stored as `train/checkpoints/final/viper_pilot.bin`. The C99 implementation picks the same actions as the trained model in all 672 parity test cases (largest logit difference about 1e-5).
- **Flight control:** the FPEC and the flight control system live in `core/`, with envelope limits on dynamic pressure, angle of attack and G.
- **Performance:** on the development machine (RTX 5060), uncapped frame time at 1440×810 was under 4.5 ms across the duel, spectate and replay views.

## Build from source

To build the game you need Windows, Visual Studio or the Build Tools with the C++ x64 tools, and Python 3 on your `PATH` (used to pack the weights and sounds into the executable). The scripts find Visual Studio with `vswhere`; to use a specific install, set `VIPER_VCVARS` to its `vcvars64.bat`.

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

This writes the test programs to `build\`. CI runs on pushes to `master` and on pull requests: it runs the C tests (the slow flight controller gates in their own job), builds both executables, and checks the C99 pilot, ground-defence and helicopter runtimes against PyTorch.

While working on a feature, `tools\dev_test.ps1 test_sam` rebuilds only the changed core files and runs that one test, in a few seconds. The GPU simulator (`bindings\cuda\build_env.ps1`) takes about 100 s on the development laptop, most of it NVIDIA's assembler; `-Dev` assembles at a lower optimisation level and takes about 90 s.

`test_dlz_drift` fails when the launch-zone table no longer matches how missiles fly: after a change to the missile constants (`core/include/viper_dlz_params.h`) or the table's own definition, or when a fixed set of 512 flyouts ends differently. Rebuild the table on a CUDA GPU (`tools\build_dlz.ps1`, or `scripts/build_dlz.sh` on Linux; under 2 minutes on the development laptop). A new table also changes the launch probabilities the pilots see. Other weapons code, such as ground-defence behaviour, can change without a rebuild.

### Linux and ARC

The simulator, the Python extension and the GPU simulator have Linux build scripts. The viewer is Windows only. You need GCC, CMake, Python 3 with NumPy and setuptools, and the CUDA toolkit for the GPU parts.

```bash
scripts/build_linux.sh              # libviper and the C tests, the Python extension, the GPU simulator
scripts/build_linux.sh core test    # CPU only, then the C tests
scripts/build_dlz.sh                # rebuild the launch-zone table on a GPU and check it
```

Builds target the CPU they run on (`VIPER_MARCH=native`), so build on the same kind of node that will run the code. Fused multiply-adds are switched off, which keeps the physics matching the Windows build.

`scripts/arc/` holds Slurm jobs for the ARC clusters: queues `l40s` and `a30` on Falcon, `a100` and `h200` on TinkerCliffs. Create the Python environment once per partition, in one task of a job on that partition:

```bash
srun --partition=l40s_normal_q --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --account=<account> --time=01:00:00 bash -l scripts/arc/setup_env.sh
```

Then submit from a login node:

```bash
export VIPER_ACCOUNT=<account>
scripts/arc/submit.sh l40s build_test    # build everything and run the checks
scripts/arc/submit.sh l40s dlz           # a new launch-zone table
scripts/arc/submit.sh l40s train         # one array task per seed, 0 to 4
scripts/arc/submit.sh a30 sam_ew         # the ground-defence operator, seeds 0 to 2, then its evaluation
scripts/arc/submit.sh a30 helo           # the helicopter pilot, seeds 0 to 2, then its evaluation
```

Each job snapshots the tracked files at submission, builds them on the node's local disk, and writes logs and checkpoints under `/scratch/$USER/viper/runs/`. Scratch is purged after 90 days, so copy out what you keep. The modules loaded are `Miniforge3` and `CUDA`; set `VIPER_MODULES` if `module spider cuda` shows another name.

A training run can span several jobs. Ten minutes before the time limit Slurm warns the job, and the trainer saves and stops. Continue it with the same code and options:

```bash
VIPER_CONTINUE=/scratch/$USER/viper/runs/<run folder> scripts/arc/submit.sh l40s train
```

By hand, add `--resume <out>_resume.pt` to the original `train_gpu_ppo.py` command. The resume file holds the policy, critic, optimiser, iteration and decision counters, training time, curricula, replay buffer, league and random generators. It does not hold the simulator, so a resumed run starts new episodes and is not bit-for-bit the same as an uninterrupted one. `--minutes` and `--total-steps` count across all sessions. `tests/test_resume.py` checks this on a CUDA GPU.

The CPU build is tested on Debian and Kali under WSL. The GPU build and the `build_test` job run on ARC's Falcon cluster (L40S and A30); the training and launch-zone jobs have not been run there yet.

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

The project's code, sounds and pilot weights are released under the [MIT License](LICENSE). The Michroma and Aldrich fonts keep their SIL Open Font License, and raylib keeps its zlib/libpng license. The map data in `core/data/isle_of_man.vmap` has its own terms: its road, building and tactical tables are under the Open Database License (© OpenStreetMap contributors, Overture Maps Foundation), and its land cover is CC BY 4.0 (© ESA WorldCover project). See [CREDITS.txt](CREDITS.txt).

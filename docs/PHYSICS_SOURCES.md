# Optional sensor physics: equations, numbers and sources

Code: [`core/src/viper_rf.c`](../core/src/viper_rf.c) and [`core/include/viper_rf.h`](../core/include/viper_rf.h).
Everything here is off by default (`ViperEnv.rf.flags = 0`), and the ground-defence bits below are off by default too.

How to read this file:

- **Equations** are the standard open-literature ones; each names the work to check it against.
- **Numbers are this simulator's assumptions.** None is a measured or published figure for any real system, and none was
  copied from the works below. The ranges are for uncertainty sweeps.
- The citations name works, not page or equation numbers, and have not been checked line by line against copies. Do that
  before quoting this file elsewhere.

## Switching it on

| Flag (`set_rf`) | Value | What changes |
|---|---|---|
| `RF_DIFFRACTION` | 1 | Radio paths lose power over terrain instead of being blocked outright |
| `RF_RADAR` | 2 | Radar equation, aspect cross-section, clutter notch, search and fire-control radars at ground sites, one-way warning receivers |
| `RF_JAMMING` | 4 | Noise jamming (implies `RF_RADAR`); each side's power is `jam_blue_w` / `jam_red_w` |
| `RF_CLOUD` | 8 | A cloud deck attenuates infrared and visual sensors and heat seekers |

`uq_sweep.py` takes `--rf N` and `--jam-w BLUE RED`.

## 1. Terrain diffraction

Single knife edge, ITU-R Recommendation P.526, *Propagation by diffraction*:

- `nu = h * sqrt( (2 / lambda) * (1/d1 + 1/d2) )`
- one-way loss `J(nu) = 6.9 + 20 log10( sqrt((nu - 0.1)^2 + 1) + nu - 0.1 )` dB for `nu > -0.78`, otherwise 0
- radar uses twice the loss (out and back); warning receivers, jammers and the datalink use it once

`h` is the terrain height above the straight ray over an Earth of 4/3 radius (the usual standard-refraction
approximation; see ITU-R P.834). Every terrain sample is a candidate edge and the largest `nu` sets the loss. Real
terrain is sampled every half grid cell (20 m on the island).

| Number | Value | Note |
|---|---|---|
| VHF wavelength | 1.5 m (about 200 MHz) | ground search radar |
| L-band wavelength | 0.30 m | datalink; survives up to 20 dB of terrain loss |
| X-band wavelength | 0.03 m (about 10 GHz) | fighter radar, fire control, jammers |

Grazing costs 6.0 dB at every wavelength. Wavelength matters on either side of grazing: a longer wave loses less behind a
ridge and starts losing earlier above it.

## 2. Radar detection, cross-section and the clutter notch

Radar range equation (Skolnik, *Introduction to Radar Systems* and *Radar Handbook*): received signal over noise goes as
`sigma / R^4`. Written against a reference range `R0` for 1 m^2, a target is detected when

`40 log10(R0 / R) + 10 log10(sigma) - 2 L_terrain - L_clutter - 10 log10(1 + J/N) >= 0`

| Radar | `R0` | Note |
|---|---|---|
| Fighter | 45 km | the original simulator's figure |
| Ground fire control (X) | 31.82 km | 45 km against the original 4 m^2 |
| Ground search (VHF) | 47.73 km | 1.5 times fire control |

Each side's and the ground radars' range multipliers (`ViperUQ`) scale `R0`.

**Aspect cross-section** (dependence on aspect: Knott, Shaeffer and Tuley, *Radar Cross Section*). A generic fighter with
four smooth lobes weighted by the squared direction cosines `u` of the view in body axes:
`sigma = nose * max(ux, 0)^2 + tail * min(ux, 0)^2 + beam * (uy^2 + uz^2)`.

| Lobe | Default | Assumed range |
|---|---|---|
| Nose | 3 m^2 | 1.2 to 5 |
| Beam (also top and bottom) | 15 m^2 | 10 to 30 |
| Tail | 3.5 m^2 | 2 to 5 |

Traffic (8 m^2) and missiles (0.1 m^2) stay isotropic. The VHF radar uses the same figures, which is a simplification:
at metre wavelengths a fighter's cross-section behaves differently.

**Look-down clutter notch** (pulse-Doppler mainlobe clutter: Stimson, *Introduction to Airborne Radar*). A target loses
`L_clutter` when both hold:

1. the ray, extended past the target for up to 40 km, meets terrain or sea;
2. the target's own radial speed over the ground is below `v_notch`.

| Number | Default | Assumed range |
|---|---|---|
| `v_notch` (`notch_ms`) | 38 m/s | 25 to 55 |
| `L_clutter` (`clutter_db`) | 20 dB | 15 to 25 |

**Ground sites** have two radars. The nearest jet that fire control holds is tracked and engaged. If there is none, a
jet that only the search radar holds starts the site's dwell (a cue), so fire control can take it as soon as it sees it.
It cannot be tracked or fired on until then. Command guidance needs fire control, and a missile's own seeker also loses a
notched target.

## 3. Noise jamming and warning receivers

Adamy, *EW 101* and *EW 102*; Schleher, *Electronic Warfare in the Information Age*. A jammer's power adds to the victim
receiver's noise, one way:

`J/N (dB) = 10 log10(ERP / B_j) + G_r + 20 log10(lambda / (4 pi R)) - L_terrain - 10 log10(N0) - M_eccm`

Both jamming and thermal noise are taken as spectral densities, so the receiver bandwidth cancels: it does not appear.

| Number | Default | Assumed range |
|---|---|---|
| Jammer effective radiated power (`jam_*_w`) | 0 (silent); 1 kW is the reference case | 0.5 to 20 kW |
| Jammer bandwidth `B_j` | 1 GHz | fixed |
| Noise density `N0` | -199 dBW/Hz (kT0 with a 5 dB noise figure) | fixed |
| Victim main-lobe gain `G_r` | 34 dBi, beam half-width 1.5 degrees | fixed |
| Sidelobes (`sidelobe_db`) | 30 dB below the main lobe | 25 to 35 |
| Anti-jamming margin `M_eccm` (`eccm_db`) | 20 dB | 10 to 30 |

**`M_eccm` is a calibration, not a derivation.** It stands for what a radar gains against noise jamming that this model
does not resolve (frequency agility that forces the jammer to spread its power, longer dwell on a jammed bearing). The
default was chosen so that a site's fire-control radar burns through a 1 kW self-protection jammer between 12 and 22 km.
Without it (`J/N` of 28.5 dB at 40 km against these short-ranged radars) that distance is under 2 km, and sites never
launch.

The antenna has two zones: main lobe if the jammer is within 1.5 degrees of the line to the target, sidelobes
otherwise. A self-protection jammer's burn-through range falls as about `1 / sqrt(ERP)`. With the defaults and a nose-on
fighter:

| Radar | Clean | 1 kW | 4 kW | 16 kW |
|---|---|---|---|---|
| Ground fire control (target at 500 m) | 41.9 km | 16.3 km | 8.3 km | 4.2 km |
| Fighter (both at 9000 m) | 59.2 km | 31.5 km | not tabulated | not tabulated |

Jammers cover X band only, affect only the other side, and every living jet of a jamming side jams.

**Warning receivers** hear a transmitter one way (`1 / R^2`), out to twice the transmitter's range against a jet (the
assumed factor; 1.5 to 3). A fighter must be inside the emitter's scan. A jamming jet gives away its bearing even with
its radar off.

## 4. Cloud deck

Beer-Lambert attenuation over the length `d` of the sight line inside the deck. A threshold sensor whose signal goes as
`exp(-beta d) / R^2` keeps a range factor of `exp(-beta d / 2)`. A heat seeker drops its target above an optical depth of
3 (about 5 % transmission).

| Number | Default | Assumed range |
|---|---|---|
| Base and top (`cloud_base_m`, `cloud_top_m`) | 6000 m, 7800 m | scenario choice |
| Extinction `beta` (`cloud_beta`) | 0.01 /m | 0.005 to 0.02 |

By Koschmieder's relation (visibility about `3.912 / beta`) that range is 200 to 800 m of visibility. Radar is not
attenuated: cloud loss at X band, which ITU-R P.840 (*Attenuation due to clouds and fog*) quantifies, is of the order of
0.1 dB/km or less for ordinary water content and is neglected.

## 5. Ground-defence engagement behaviour

Bits of `set_sam_doctrine`. These are simulator rules in the spirit of the open literature on networked air defence, not
a model of any real system.

| Bit | Rule |
|---|---|
| 1 | No scheduled emission blink while a missile of the site is flying; launch only inside the kinematic envelope |
| 2 | Coast: with neither command track nor seeker, the missile steers at the predicted target (last position plus velocity) for up to `coast_s` (default 8 s; assumed 6 to 12) and resumes if either returns |
| 4 | Handoff: another site tracking the same jet, with line of sight to the missile, can send the commands |
| 8 | Longer-reach interceptor: a generic medium-range missile in place of the original one; sites launch to 40 km instead of 35, and the pilots' site-range cues follow |

| Interceptor | Boost and sustain | Flight time | Peak Mach | Longest launch reaching a still / closing / opening jet at 5 km |
|---|---|---|---|---|
| Original | 90 m/s^2 for 3 s, then 60 to 12 s | 45 s | 2.3 | 26 / 37 / 15 km |
| Longer reach | 130 m/s^2 for 5 s, then 65 to 12 s | 65 s | 3.0 | 46 / 62 / 30 km |

Both are this simulator's own point-mass figures, measured with the site tracking throughout (closing and opening at
250 m/s); neither describes a real missile. The pilots' scripted tactics were not changed for the longer reach.

`set_sam_optics(range_m)` gives each site a passive electro-optical tracker: it places an aircraft inside that range with
a clear line of sight (and, with the cloud deck, no cloud in the way), with the radar off and without emitting. It cannot
guide a missile. The 20 km used by the ground-defence operator is an assumption of this simulator, with perfect position
inside it and nothing outside; there is no night, haze or contrast model.

## 6. Helicopter (`viper_helo.h`)

The methods are textbook rotorcraft aerodynamics (for example Leishman, *Principles of Helicopter Aerodynamics*): momentum
and blade-element thrust, tip-path-plane tilt, ground effect after Cheeseman and Bennett. Every number is this simulator's
own assumption for a generic light helicopter, not data of any real type.

| Part | Rule and assumed numbers |
|---|---|
| Airframe | 5,000 kg; inertia 6,000 / 24,000 / 22,000 kg m^2; flat-plate drag areas 2 / 9 / 7 m^2 in body axes |
| Main rotor | radius 6.6 m, 4 blades, tip speed 220 m/s, solidity 0.09, lift slope 5.7 /rad, profile drag 0.01; thrust coefficient over solidity capped at 0.15 |
| Inflow | momentum theory with a 0.12 s lag; in descent the momentum branch is held at half the hover value |
| Vortex ring | up to 30% thrust loss when sinking at about the induced velocity with little forward speed (an empirical bump, not a wake model) |
| Ground effect | Cheeseman and Bennett, fading with forward speed, at most 1.3; applied by lowering the induced velocity |
| Disc and tail | disc follows the cyclic (0.2 rad at full) with a 0.08 s lag and rate damping; tail thrust up to 8 kN at 8 m |
| Power | induced (1.15 x ideal), climb, blade profile and airframe drag, capped at 2,000 kW times density ratio |
| Inner loop | velocity, then attitude, then body rate, then controls at 100 Hz; commands are forward and sideways speed, climb rate and heading |
| Ground | skids rest after a level touchdown below 3 m/s down and 8 m/s along; otherwise a crash |
| Canopy | 15 m over forest cells and 8 m over built-up cells of the terrain file's surface map; entering it is a crash and it blocks sight |
| Blade flash | one flash per blade per turn (two with an odd blade count); cross-section 0.8 m^2; Doppler spread = tip speed x sine of the angle from the rotor axis, in clutter only inside the notch; counted when the dwell always holds a flash |

Not modelled in the airframe: autorotation, rotor speed changes, blade flapping modes and aerodynamic interference between
rotors, gusts, brownout, wire or building strikes, and infrared signature.

## 7. Helicopter mission (`viper_helo_env.h`)

One generic helicopter attacks a stationary convoy of four armoured vehicles, 40 m apart, defended by short-range
air-defence teams. **Every number in this section is a game-balance assumption of this simulator.** The anti-armour missile
is a generic semi-active-laser weapon: its ranges and speed are round figures of the order open sources give for that
class, were not checked against any source, and describe no real weapon. The air defence is not modelled on any real system.

**Mission.** Start 9 to 12 km from the convoy, 40 m above the trees at 20 m/s, with the convoy's briefed position known.
300 s limit, one decision every 0.2 s. Level 0 has no air defence, level 1 one team, level 2 one or two teams and a cueing
radar, level 3 one to three teams and the radar. Teams stand 700 to 2,500 m from the convoy and the radar 200 to 900 m, on
open ground.

| Anti-armour missile | Rule and assumed numbers |
|---|---|
| Load and launch | 4 carried, at most 2 in flight, 3 s between launches; 500 to 8,000 m, target within 45 degrees of the nose |
| Path | with line of sight at launch inside 7,100 m a flat path (up to 60 m above the target line), otherwise lofted (up to 320 m); the aim point comes down inside 1,200 m |
| Flight | 150 m/s^2 for 2.5 s, then losing 8 m/s each second; at most 430 m/s (about Mach 1.26 at sea level); turns at up to 15 g; 38 s life |
| Laser | needed inside the last 2,000 m: line of sight from the helicopter, target within 100 degrees of the nose and 9 km; more than 1.5 s without it in total and the missile is lost |
| Effect | passing within 5 m destroys the target with probability 0.85 |

| Air defence | Rule and assumed numbers |
|---|---|
| Optical / infrared team | passive: sees the body or the rotor hub along a clear line of sight (terrain and canopy) to 5,000 m, 6,000 m when cued |
| Acoustic cue | no line of sight needed, radius 2,500 m at 1 MW of rotor power, from half that to 1.1 times it with the power drawn; lasts 10 s |
| Engagement | 400 to 5,000 m after 4.5 s of sight, 2 s when cued (the track decays twice as fast as it builds); 3 missiles, 8 s between launches |
| Heat-seeking missile | 300 m/s^2 for 1.5 s, then losing 30 m/s each second; at most 600 m/s; 20 g; 12 s life; lost for good after 1 s without sight; passing within 8 m it kills with probability 0.75 |
| Cueing radar | X band, 14 km against 1 m^2, one look a second with a 0.05 s dwell, through the models of section 2 and the blade flash above; a detection cues every team for 4 s |
| Warnings | the crew gets a radar warning (bearing only until the radar is seen) inside 28 km with a clear line to the rotor hub, and a missile-approach warning for every live heat seeker |

**What the crew knows.** The convoy's vehicles always; a team or the radar once seen from within 6 km (a team also when it
launches in sight). The observation carries an 11 by 11 patch (150 m cells, turned with the nose) of ground height, canopy
and, per cell, how many of the known emitters would see a helicopter there; it is refreshed once a second.

**Reward.** +1 per vehicle, +2 more for all four, +0.3 per team or radar, -3 shot down or crashed, -0.05 per missile fired,
-0.002 per decision, and 0.3 per 3 km closed on the convoy from farther than 6 km (lost again on leaving).

Not modelled: moving or firing vehicles, guns, infrared countermeasures, laser warning, communication delays between teams
and radar, night and weather in the helicopter's sensors, and damage short of destruction.

## 8. Tactical terrain (`viper_tactical.h`)

The geography is open data (OpenStreetMap, ESA WorldCover, Overture Maps; see `CREDITS.txt`). **What it does to a unit is
entirely this simulator's game assumption**: no mobility, concealment or cover figure comes from a field manual or a
measurement. Nothing in the simulation reads these yet. Sites tagged as military are left out; Andreas and Jurby are former
airfields now in civilian use (a flying club, and disused runways).

Cross-country speed on good level ground: wheeled 12 m/s, tracked 11 m/s, foot 1.4 m/s, times the factors below.

| Surface | Wheeled | Tracked | Foot | Bog per km | Seen: optical | IR | Radar | Ground cover |
|---|---|---|---|---|---|---|---|---|
| Beach and cliff | 0.35 | 0.55 | 0.60 | 0.02 | 1.00 | 1.00 | 0.90 | 0.20 |
| Moor and heath | 0.45 | 0.70 | 0.80 | 0.05 | 0.85 | 0.85 | 0.80 | 0.15 |
| Grass and farm | 0.70 | 0.85 | 0.95 | 0.02 | 0.90 | 0.95 | 0.90 | 0.10 |
| Forest | 0.15 | 0.30 | 0.65 | 0.03 | 0.15 | 0.35 | 0.45 | 0.45 |
| Urban | 0.50 | 0.45 | 0.90 | 0 | 0.30 | 0.50 | 0.30 | 0.50 |
| Road and runway | 1.00 | 1.00 | 1.00 | 0 | 1.00 | 1.00 | 1.00 | 0 |

"Seen" multiplies a sensor's detection range against a unit there; "cover" is the share of blast and fragment effect
stopped. The map's surface layer holds no road cells (roads are in the graph), and the bog figure is stored but not used.

| Rule | Assumption |
|---|---|
| Slope | Horn's 3 by 3 gradient of the 40 m heights; limits 18 degrees wheeled, 30 tracked, 40 foot; speed falls linearly from 5 degrees to a fifth at the limit |
| Open water, river, canal | impassable, except where a road crosses (bridge or culvert) or at a ford (0.30 / 0.50 / 0.40 of level speed) |
| Stream | impassable to wheels away from fords and crossings; tracked 0.30 and foot 0.40 of the ground's speed |
| Water layer | OpenStreetMap waterway lines marked on 40 m cells joined edge to edge, so no diagonal step slips through; a narrow river therefore blocks a whole cell |
| Crossing | the water cells a road passes where it meets a waterway or open water; a destroyed bridge restores the barrier |
| Road speed, m/s (fast / medium / slow / rough) | wheeled 22 / 16 / 11 / 6; tracked 17 / 14 / 10 / 7; foot 1.5 / 1.5 / 1.5 / 1.3; half on an edge with a ford |
| Road routing | quickest time; one-way rules, access restrictions, width, weight limits and traffic are ignored |
| Building cover | inside: civic or commercial 0.75, house 0.70, industrial 0.45, hangar 0.30; within 5 m of a wall half that; the better of building and ground counts |
| Inside a building | seen at most 0.10 optical, 0.20 IR, 0.30 radar |
| Footprints | each building is its smallest enclosing rotated rectangle, which overstates irregular shapes |

## 9. War environment (`viper_war.h`, sprint B1)

Units are generic classes (29, in the table of `core/src/viper_war.c`): their speeds, cruise heights, signatures,
endurance and load are **game assumptions** that describe no real system.

**No hit points.** A unit is 14 component slots, each with an integrity (0 to 255; below 64 it has failed) and flags
(leaking, on fire, jammed; for a soldier suppressed or incapacitated). What it can do follows from them:

| Family | Destroyed when | Cannot move | Cannot fire / see / talk |
|---|---|---|---|
| Aircraft | cockpit, a wing or the tail fails | every engine fails, or the controls | weapons or sight / radar nose and sensor both / radar nose |
| Rotorcraft | the above, or main rotor or gearbox | also tail rotor | as aircraft |
| Ground vehicle | ammunition or crew | power pack, running gear or fuel system | weapon / optics and radar / radios |
| Infantry squad (a slot per soldier) | no soldier left | no soldier left | all suppressed / none left / fewer than two left |
| Vessel | hull or magazine | propulsion or fuel system | weapons / mast / radios |
| Structure | the structure | always fixed | equipment / equipment / radios |

**Tick (0.1 s).** Land units drive straight at their goal at the terrain's speed (section 8) or their own if lower, scaled
by power pack and running gear and by suppression, and stop before water, ground too steep, or a wreck. Vessels keep to sea
cells. Aircraft fly straight at their cruise height at 40 to 100% of speed by engine state; without engines, controls or
fuel they descend at 25 m/s (a placeholder until the flight models). Wind is a 4 by 4 grid taking small random steps; smoke
drifts with it, spreading 0.5 m/s, and fires add a cloud every 5 s. Munitions fall ballistically with weak wind drag and
stop at the ground. Cover and concealment are refreshed twice a second. Signatures: a stationary unit shows 60% of its
infrared figure and 25 dB less noise, a fire adds four times its infrared figure, a dug-in unit shows 40% of its size.

**Not yet modelled.** Sensors, tracks and cues (B2: the arrays exist, empty), weapon effects (B3), flight dynamics (B4),
route following, collisions between units.

**Planned for B3 (not implemented, nothing here is a result).** Directional zones with a material and a thickness in front
of the components; fragment penetration by the THOR equations of the US Army Ballistic Research Laboratories; armour by
equivalent rolled-steel thickness with open kinetic and shaped-charge penetration relations; the framework of R. E. Ball,
*The Fundamentals of Aircraft Combat Survivability Analysis and Design*. The formulas, coefficients and their provenance
will be written here when they are implemented, after checking them against the sources.

## Not modelled

Multipath, atmospheric absorption, several edges in series, sea state, sidelobe clutter, range and Doppler blind zones,
home-on-jam, deceptive jamming, friendly interference, infrared attenuation in clear air, cloud-deck curvature, and the
air-to-air radar missile's seeker (unchanged). The assumed ranges above are not yet parameters of `uq_sweep.py`.

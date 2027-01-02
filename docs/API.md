# Names you can rely on

Draft for version 1.0. From 1.0 on, the **stable** names and their arguments stay until 2.0; new arguments come at the end, with a default.
A repair of a wrong result may change numbers, and then stands in the [changelog](../CHANGELOG.md). Images of one seed may change between versions.

| Stable | For |
|---|---|
| `World`, `Scene`, `Seabed`, `Scattering`, `Water` | ground and water |
| `Trajectory` | path and attitude |
| `Beam`, `Receiver`, `Recording`, `Instrument`, `from_profile`, `waveform.ToneBurst`, `waveform.Chirp` | the sonar |
| `Simulator`, `Numerics`, `Image` | the run and its result |
| `SEDIMENT`, `MIXED`, `ROCK`, `MUD`, `UNKNOWN` | class codes 0, 1, 2, 3, 255 |
| `xtf.write_xtf` | files |
| `demo_world`, `demo_track` | trying things out |

| May change at any time | Why |
|---|---|
| `Experimental`, `InPing`, `Motion`, `Attitude`, `random_yaw`, `rock_fine.RockFine` | models without an independent test |
| `presets`, `randomized` | fitted or assumed numbers |
| `simulate`, `Record`, `Sonar`, `normalise`, `REF_75`, `REF_100`, `mode="legacy_v4"` | kept only to repeat earlier results |
| everything else, also inside `physics` and `fast` | internal |

## Units

Metres, seconds, hertz and degrees, unless the name says otherwise (`_khz`, `_us`, `_deg`, `_db`). Elevation is positive upwards, heading clockwise from
north, pitch nose-up, roll starboard-down.

## What the fields of an image mean

| Field | Quantity | Includes noise, pulse, gain |
|---|---|---|
| `amplitude`, `db` | recorded number; relative unit, no pressure or voltage | yes |
| `expected_power` | mean echo of the ground in this range cell, relative unit | no (but the late echo of the ping before, with `range_ambiguity`) |
| `label`, `shadow`, `x`, `y`, `class_share`, `visible_share` | geometry and mean echo of this ping | no |
| `first_return` | slant range of the nearest ground in the main lobe; not a detection | no |
| `slant_range` | middle of each range cell | |
| `meta["sonar_pose"]` | with movement inside the ping: x, y, z, heading, pitch, roll of the sonar, one row each; otherwise None | |
| `meta["noise_power"]` | noise power per signal sample that `snr_db` led to (linear, same units as `expected_power`, which is the sum over a whole range cell: divide that by `meta["signal_samples"]` to compare). It changes with the beam: for two antennas on the same receiver, set `snr_db` so that it stays equal | |
| `meta["scale"]` | true amplitude = `amplitude` × scale, for `number_format="float"` | |

With `normalize=True` (default) every line is divided by its own rms: compare levels only inside one line. Use `normalize=False` to compare runs of one instrument.

# SeaScanSim

**A sidescan sonar simulator for underwater robotics and machine learning.** You give it a depth map, a map of seabed classes and a
vehicle track. It returns port and starboard sonar records, with a class label, a shadow flag and a ground position for every pixel.
Python, NumPy and PyTorch; runs on a processor or a graphics card.

![Depth map, simulated sidescan record and labels](assets/cover.png)

*Simulator output. The scene is invented; [examples/cover_image.py](examples/cover_image.py) draws it again.*

> **Beta, research software.** SeaScanSim is not a validated model of any instrument, and its output is not calibrated target strength.
> See [Validation](#validation) and [Known limitations](#known-limitations) before you rely on it.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/rerorerori/SeaScanSim.git
cd SeaScanSim
pip install ".[examples]"
```

Without a graphics card on Linux, install the smaller processor version of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Quick start

```bash
python examples/quickstart.py
```

This writes `quickstart.png` and `quickstart.npz`. The same in your own code:

```python
import numpy as np
from seascansim import Scene, Simulator, Trajectory, World

# 1. the ground: elevation in metres (positive upwards) and a class for every cell; north is up
depth = -30 + 2 * np.sin(np.arange(300) / 20)[None] * np.ones((300, 1))
classes = np.zeros((300, 300), np.uint8)          # 0 sand, 1 mixed, 2 rock, 3 mud, 255 unknown
classes[:, 150:] = 2                              # rock in the eastern half
world = World(depth, classes, cell_m=1.0, x0=0.0, y1=300.0)

# 2. the vehicle: 100 pings northwards, 10 m above the bottom
y = np.arange(100) * 0.3 + 50
track = Trajectory.above_bottom(world, np.full(100, 120.0), y, altitude=10.0, heading=0.0, ping_s=0.14)

# 3. the sonar. What a data sheet leaves open has no silent default: you choose it
sonar = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=75.0, engine="fast")

image = sonar.simulate(Scene(world), track, seed=1, terrain_seed=1)
```

| Output | Shape | Meaning |
|---|---|---|
| `image.db`, `image.amplitude` | pings × 2 × samples | record in dB, and as amplitude; side 0 is port, 1 starboard |
| `image.label` | pings × 2 × samples | class with the largest share of the echo; 255 in water and shadow. At a border every patch counts for the class at its centre |
| `image.shadow` | pings × 2 × samples | true where the sonar sees no ground |
| `image.x`, `image.y` | pings × 2 × samples | position on the ground, in metres of the map |
| `image.slant_range` | samples | slant range in metres |
| `image.expected_power` | pings × 2 × samples | mean echo before speckle and noise |
| `image.meta["assumptions"]` | list | every assumed value this run used |

Keep `terrain_seed` and change `seed` to pass over the same ground again with new speckle.

## Examples

All of them run without any download. Times were measured on a laptop processor that had other work to do.

| Script | Shows | Time |
|---|---|---|
| [quickstart.py](examples/quickstart.py) | first image with labels | 30 s |
| [flat_seabed.py](examples/flat_seabed.py) | flat sand against the closed-form echo | 15 s |
| [rocky_terrain.py](examples/rocky_terrain.py) | rock outcrops and their shadows | 30 s |
| [sand_ripples.py](examples/sand_ripples.py) | ripples seen across and along their crests | 30 s |
| [acoustic_shadows.py](examples/acoustic_shadows.py) | objects of known height, shadow length against geometry | 20 s |
| [own_bathymetry.py](examples/own_bathymetry.py) | your own depth map (ESRI ASCII grid, GeoTIFF, `.npz`) | 20 s |
| [vehicle_motion.py](examples/vehicle_motion.py) | weaving, yaw, pitch and roll | 50 s |
| [segmentation_dataset.py](examples/segmentation_dataset.py) | labelled lines with randomly drawn sonar and ground | about 7 min per line |
| [xtf_export.py](examples/xtf_export.py) | saving as XTF and reading it back | 15 s |

![Objects of 1, 2 and 2.5 m height and their shadows](assets/acoustic_shadows.png)

## Physical model

For every ping the seabed is walked outwards along a fan of directions inside the horizontal beam. Each visible patch of ground returns

`class level × cos(incidence)^n × area × horizontal beam² × vertical beam² × r⁻⁴ × absorption`

into its slant-range cell. The sum is the mean power of a complex Gaussian signal, which gives the speckle. It then passes the pulse
response (tone burst or chirp with matched filter), receiver noise, time-varying gain and number format. Shadow, label and
position come from the same sum as the mean echo. They describe the ground seen by this ping: noise, the length of the pulse and,
if switched on, the late echo of the ping before (`range_ambiguity`) reach the image but not the labels.

| Part | Basis |
|---|---|
| Shadows, first return, attitude, lever arm | geometry |
| Absorption, sound speed | Francois & Garrison (1982), Mackenzie (1981) |
| Angle dependence | Lambert's law, **assumed**; the exponent can be changed |
| Echo level of each class | round numbers, **assumed**; give your own with `Scattering` |
| Rock and sand relief finer than the map | published roughness spectra; amplitudes partly fitted to one survey |
| Sonar settings | data sheets where known; everything else has to be named |

Details and the list of assumptions: [docs/ENGINE.md](docs/ENGINE.md), names and units: [docs/API.md](docs/API.md), [docs/DEVICES.md](docs/DEVICES.md).

## Processor and graphics card

```python
sonar = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, engine="fast")
image = sonar.simulate(scene, track, device="cuda")          # or device="cpu"
```

`engine="reference"` (the default) is the plain implementation; `engine="fast"` works in batches and is meant for graphics cards. Echo,
labels and shadows of the two agree closely: the tests allow 1e-5 of the echo and one label in a thousand. They share parts of their code,
so this is no independent check of the equations. The speckle pattern of a given seed differs between them.

## Synthetic training data

```bash
python examples/segmentation_dataset.py my_data 10 4         # 10 random sonars, 4 lines each
python examples/segmentation_dataset.py try 1 1 16          # one short line as a first try
```

Without a graphics card a line of 256 pings takes about seven minutes, so the first command is an overnight-size job there.
Every `.npz` file holds the image, label, shadow, ground coordinates and all drawn settings. Split by survey, never by tiles of one line.
Rock is easier to recognise in these data than in recordings we looked at, and we do not claim that they improve a network on real
data. Always test on real labels.

## XTF export

```python
from seascansim.xtf import write_xtf

write_xtf("line.xtf", image, track, sound_speed_m_s=1500.0, frequency_khz=445.0, origin_lat_lon=(30.0, -40.0))
```

Without `origin_lat_lon` the positions are local metres, which some programs misread as degrees. The files were read back with the
independent library [pyxtf](https://github.com/oysstu/pyxtf); they have not been tried in commercial sonar software.

## Validation

What the tests in this repository show, and you can repeat with `pytest`:

| Check | Result |
|---|---|
| Mean echo of flat ground against the closed form, far-field beam, 14–75 m | within 0.001 dB (`examples/flat_seabed.py`) |
| End of the shadow of a 2 m wall at 25 m range | 31.6 m; geometry gives 31.9 m (`examples/acoustic_shadows.py`, 0.25 m cells) |
| Near field of the beam against a sum over the elements of the antenna, 12–50 m | within 0.05 dB |
| Mean echo of flat and sloping ground and a class border, near-field beam, chirp, 15–70 m, against a separate time-domain calculation | within 0.01 dB |
| Speckle of one look | exponential power, correlation as the pulse demands |
| Mirrored, turned, shifted and doubled scenes | the echo changes as it must, in both engines |
| Reference engine against fast engine | summed echo difference within 1e-5 of the total, at least 99.9 % of labels and shadows equal |
| Sloping plane with the sonar pitched up to 65° against a sum over directions | within 0.01 dB (above 45° with 61 rays; 15 rays: 0.06 dB) |

These tests show that the equations are computed correctly. They do not show that the equations describe your sonar. `presets.calibrated`
was fitted to recordings of one towed 445 kHz sonar, and compared only with areas used in its development. **No independent test
against recordings has been passed.** More in [docs/VALIDATION.md](docs/VALIDATION.md).

## Other open simulators with a sidescan sonar

Read in their code and documents on 2 January 2027. Most of them do more than sidescan; choose by what you need.

| | Sidescan model | Shadow | Echo by material | Horizontal / vertical beam | Noise | Also offers | Needs | License |
|---|---|---|---|---|---|---|---|---|
| [HoloOcean](https://github.com/byu-holoocean/HoloOcean) 2.4.1 | octree, ray casting or GPU, one ping at a time | yes | impedance per material | opening angles | Rayleigh and Gaussian | vehicles, many sensors, several robots, ROS 2 | Unreal Engine worlds | MIT, engine parts under the Unreal EULA |
| [Stonefish](https://github.com/patrykcieslak/stonefish) 1.6 | rendering on the GPU | yes | restitution factor | both, with tilt | Gaussian | vehicle dynamics, contact, many sensors, ROS | Linux, OpenGL 4.3 | GPL-3.0 |
| [SideScanSim](https://github.com/andreluissena/SideScanSim) 4.1 | sonar equation over a flat, uniform seabed, with objects | yes | level per sediment, 9 object materials | vertical (assumed shape) | speckle | object boxes and shadow masks, browser interface | Python | MIT |
| [BlAInder](https://github.com/ln-12/blainder-range-scanner) | ray casting in Blender, gives points | from the geometry | from the Blender material | opening angles | on the distance | labelled point clouds, lidar, water layers | Blender | GPL-3.0 |
| SeaScanSim | rays over a depth map, echoes summed per sample | yes | level per class (assumed) | both, with side lobes | speckle and receiver noise | pulse length and bandwidth, class per pixel, XTF files | Python, GPU optional | MIT |

SeaScanSim has no vehicle dynamics, no control, no camera and no real-time operation. For those, use HoloOcean or Stonefish.
None of these rows says which images are closest to a real sonar: we have not compared them.

## Known limitations

- Not modelled: multipath, surface and volume echo, refraction, penetration into the seabed, saturation, absolute source level.
- Refraction, by our own ray calculation 10 m above flat ground with a linear sound speed profile: positions on the ground move by less
  than 0.5 m up to 150 m. Shadows change more: 1 m/s over the 10 m shortens those at 100 m by 3 %, 5 m/s by 14 %, 10 m/s by 26 %.
- Without an echo from the water, far shadows are too dark in turbid or shallow water.
- Class levels are assumptions. On a real seabed rock can be darker than sand.
- Rock is smoother than real rock below about 1 m.
- Your depth map is used as it is, and random relief fills in what the map cells cannot show. This sets in gradually: with 1 m cells, a 4 m
  wave gets 59 % of its random height on top of the map, a 10 m wave 25 %. So a map that is smoother than
  the real ground, for example an interpolated one, gives rock that is too smooth. `Seabed(map_detail="replace")` is for such maps: it
  smooths the map by 2.5 m and puts random relief in its place. That changes rock and mixed ground, and with a
  sediment slope above zero (the default is 5 degrees) everything else too, and lowers
  narrow objects: mark boulders, walls and wrecks with `world.with_objects(mask)`. The engine warns when objects are lowered.
- Near field: nearer than about L²/λ (L: length of the antenna) the beam of an unfocused antenna is wider and weaker than its far-field shape.
  This is computed by default, for a uniform line whose length follows from the beam width: 0.81 m and L²/λ = 197 m for 0.21° at 445 kHz. Real
  antennas may be shaded or focused. It costs about 3 s for the first line of a setting, later lines reuse it. `near_field=False` (in
  `Simulator` with a profile, or in `Beam`) keeps the far-field shape everywhere; for the beam above the mean echo is then too strong by
  7.3 dB at 25 m, 4.5 dB at 50 m and 2.5 dB at 75 m. For a 1° beam the error is below 0.3 dB from 12 m on.
- `horizontal_deg` is the one-way width between the -3 dB points. Makers give one-way or two-way widths, often without saying which
  ([EdgeTech 2005](https://www.edgetech.com/wp-content/uploads/2019/07/app_note_beamwidth.pdf)). Multiply a two-way width by 1.39 first. The data
  sheet behind the 0.21° of the Klein profile does not say; if it is two-way, the antenna is 0.59 m instead of 0.81 m and the near field
  takes 4.7 dB at 25 m instead of 7.3 dB.
- An output sample is the signal at one moment, not a mean over its range cell. With a short pulse and few samples (50 µs at 1024 samples
  over 100 m: the pulse covers 38 % of a cell) a small bright object can fall between two samples. Real recorders may average; we do not know.
- The receive filter has the ideal shape of the pulse, and its noise is set by `snr_db`. So noise does not follow from bandwidth, and a longer
  pulse does not gain by itself. With `antenna_m` or `taper` the noise stays that of the plain beam.
- Pitched far towards falling ground the beam grazes it, and 15 rays are not enough: 8 dB off at 72° over a slope of 0.21, 0.6 dB with
  61 rays (`Numerics(61)`). Survey attitudes of a few degrees are not affected.
- The beam is computed at the centre frequency. A tone burst that starts and stops in no time has a very wide spectrum and returns more:
  for 50 µs and a 0.81 m antenna 1.0 dB at 15 m, 0.3 dB at 70 m. With a rise time of 2 µs less than 0.1 dB is left.
- The moving near-field beam is experimental and needs many rays; the engine warns when there are too few.
- Random relief is joined every 150 m. Heights fit, but the slope changes by a small step there: typically 0.1° on sediment, where the relief
  itself has 5°, and 1° on rock of average strength, where it has 19°.
- `mode="legacy_v4"` repeats an older engine, with its errors: `Motion` accepts an attitude record that ends before the last echo, and
  `correlated_speckle` needs a number of samples that fits its grid of 128 steps. Its rock brightness varies at random from cell to cell; do not train networks on it.

## Tests

```bash
pip install ".[test]"
pytest tests/quick          # two to four minutes
pytest                      # everything; 12 minutes in five parallel parts on a fast laptop, over an hour on a slow machine
```

## Citation

Use the "Cite this repository" button or [CITATION.cff](CITATION.cff). There is no paper yet.

## License

[MIT](LICENSE). The repository contains no survey data. Some effective values in `presets.py` and the `klein_3000h_445` profile were
estimated from *BenthiCat – Raw* (H. Rajani, 2026, [doi:10.7910/DVN/UMABNT](https://doi.org/10.7910/DVN/UMABNT), CC BY 4.0). Product names
belong to their owners; the project is not connected with any sonar maker.

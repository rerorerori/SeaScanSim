# Physics engine

## Three modes

| `mode` | What it is | Use |
|---|---|---|
| `physics` (default) | Geometry, scattering, spreading, absorption, pulse, speckle, noise. No fitted curves | New instruments, studies of cause and effect |
| `legacy_v4` | The earlier engine, with level and gain curves fitted to one 445 kHz survey | Reproducing earlier results |
| `experimental` | `physics` plus switches that have no independent support | Research only |

`legacy_v4` calls the unchanged code of an earlier, unpublished version.

## What the physics engine computes

For every ping, side and one of `Numerics.rays` directions (15 by default) across the horizontal main lobe, the ground is walked outwards. A visible patch returns
`level(class) * cos(incidence)^n * area * beam^2 * r^-4 * absorption` into its slant-range cell. The sum is the variance of a complex
Gaussian signal; it passes through the pulse response, envelope detection, optional averaging, time-varying gain and number format.
Image, shadow map, labels and ground positions come from the same sum.

| Part | Basis | Status |
|---|---|---|
| Ray geometry, shadow, first return, attitude, lever arm | geometry | tested against hand calculations |
| Spreading, area, beam integral | integral of the flat bottom | tested, 0.01 dB |
| Absorption, sound speed | Francois and Garrison 1982; Mackenzie 1981 | tested in `test_physics.py` |
| Tone burst, chirp, matched filter | signal theory | tested: width, delay, sample correlation |
| Speckle | many scatterers per cell, circular Gaussian | tested: 31.0 dB^2, skewness -1.14 |
| Incidence law | Lambert, exponent 2 | assumption |
| Class levels (sand 0, mixed 3, rock 8, mud -7 dB) | round numbers | **assumption, not measured** |
| Vertical beam | Gaussian with side lobes at -40 dB | **assumed shape** |
| Noise | `snr_db`, to be given by the user; 50.9 dB is offered for the Klein profile | **assumed**: upper bound from the darkest areas, not measured noise |
| Rock and sediment relief | Olson et al. 2016 (rock), Olson & Hansen 2022 (sediment) | amplitudes partly fitted on one survey |

As soon as random relief is used anywhere (one rock or mixed cell on the map is enough, or a sediment slope above zero), the **whole** map
is first smoothed by 2.5 m, sand included, because the relief fills in that band. Small objects in the map are blurred by this; set `sediment_slope_deg=0` and avoid rock classes around targets.

Not modelled: vehicle motion inside a ping, refraction, multipath, surface and volume echo, penetration, saturation, absolute source level.
Few scatterers per cell (heavy-tailed speckle) is not modelled either.

## Experimental switches (`Experimental`)

| Switch | Why it is not a default |
|---|---|
| `near_field_beam` | Uniform unshaded line, aperture derived from the beam width; the real aperture and shading are unknown |
| `range_ambiguity` | Geometry is sound, but the vertical pattern that sets its strength is unknown |
| `ping_gain_db` | Statistical; its cause is unknown and no version passed the acceptance test on recordings |

Level-dependent speckle was tested twice, failed, and is not included.

## Instruments

Unknown values are refused with `MissingValue`. A profile may offer an assumed value; it is used only when named in `alternative=(...)`, and
`image.meta["assumptions"]` lists every assumption of a run.

## Rays, fine relief and the fast engine

- **Rays.** `physics.rays_needed(range_m, length, wavelength)` tells how many rays a moving near-field beam needs. Too few make the fading
  between pings too strong or give it the wrong sign. The engine warns.
- **`Experimental(rock_fine=RockFine(...))`.** Own strength for rock relief shorter than about 3 m. Fitted, off by default.
- **`Simulator(engine="fast")`.** Batched engine for a graphics card, tested setting by setting against the reference engine. Two runs with
  one seed agree to about 1e-5 on a graphics card.
- **`presets.calibrated`, `randomized.draw`.** See the table in the README.

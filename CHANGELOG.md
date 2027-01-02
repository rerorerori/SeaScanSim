# Changelog

## Unreleased

Changed:
- Settings that lose speckle are refused: `overlap_speckle` needs an antenna of 2 cm or more.
- The near field of the beam is computed by default. Narrow beams give a weaker and wider echo close by: for 0.21 degrees at 445 kHz by 7.3 dB at
  25 m. `snr_db` and the scale of `normalize=False` now refer to this beam. `near_field=False` brings the old beam back.
- The depth map is used as it is; random relief is added only where it is finer than the map cells. Before, the map was smoothed by 2.5 m
  under random relief. `Seabed(map_detail="replace")` brings that back. Images of rock and sloping ground differ from 0.9.0-beta.
- With "replace", ground without random relief is no longer smoothed, and the smoothing fades in over 5 m.
- `write_xtf` stores the position of the sonar, not of the vehicle, when the instrument has a lever arm.
- `Recording` takes 2 to 32 whole bits.
- `first_return` is the nearest ground in the whole main lobe, no longer only on the middle ray, and a sample with echo always has a label.
- Spreading follows r^-4 below 1 m too.
- Water outside the range of the sound speed formula gives a warning: -2 to 30 degrees, salinity 30 to 40, down to 8000 m.
- The signal grid changed, so a seed gives another speckle pattern for some combinations of pulse and sample interval.
- `overlap_speckle` gives another speckle pattern for the same seed when the heading or the speed changes.

Fixed:
- Output samples lie in the middle of their range cell. Before, a tone burst came back one signal sample too near (a quarter of an output
  sample or less) and a chirp up to an eighth.
- `overlap_speckle`: a sonar that turns slowly kept its speckle from ping to ping, also without `in_ping`; a large turn between two pings
  (4.8 degrees at 445 kHz) could bring the same speckle back; the kernel nearer than 2 m was too coarse; a change of speed moves the phase centre.
- Movement within a ping with a horizontal beam of 40 degrees or more lost rays, and did not finish from about 42 degrees on.
- Ground beyond the reach of single precision (508 m at 900 kHz) was marked as shadow.
- A profile of your own with `snr_db` marked as unknown gave a picture without noise; now it asks for the value.
- `from_profile(..., max_range_m=None)` works for an instrument with a fixed sample interval.
- `randomized.draw` also records the corner frequency and the seed of the yaw.
- `meta["signal_samples"]`: signal samples per range cell, needed to compare `noise_power` with `expected_power`.
- XTF time stamps are rounded to hundredths of a second, no longer cut.
- The ray warning of a moving near-field beam read the depth up to half a metre off in UTM coordinates.
- A sonar pitched far over sloping ground: the search for the ground stopped too early (0.03 dB at 45 degrees, 0.85 dB at 65).
- `overlap_speckle` with an antenna shorter than about 2 cm lost whole pings (NaN, or silence in the fast engine).
- GeoTIFF maps in feet were read as metres. They are refused now.
- XTF: pitch, roll, heading and depth include the movement added within the ping; records of one sample work, a range axis of zeros is refused.
- Wide beams get the width that was asked for (50 degrees gave 51.7).
- Movement within a ping: a sonar on a boom to the side now moves with the turning vehicle in the beam too.
- Pings exactly one record apart were refused when the times were rounded; a class named twice in `level_db` is refused; `looks=2.0` works;
  `Beam.vertical_db` takes a number; the tests run with NumPy 1.
- Horizontal beams wider than about 50 degrees stopped with an overflow.
- Echo of a pitched sonar was too weak (0.3 dB at 20 degrees, 1.2 dB at 40), and on ground sloping both ways up to 0.9 dB off.
- Energy was handed unevenly to the signal samples when a range cell was split into three, five, six or seven parts (up to 1.8 dB for
  a single part; even ground was not affected).
- Pulses were rounded to whole signal samples: 50 us became 65 us at 1024 samples over 100 m.
- Map files with unknown class codes were accepted (258 became 2), and `from_profile` replaced 0, empty or broken settings by defaults.
- `from_profile` ignored `max_range_m` for recorders with a fixed sample interval; it now refuses it.
- Settings that are not numbers, not finite or out of range are refused with a clear message, also pitch beyond 80 degrees.
- With `soft_labels=True`, cells in partial shadow were missing from the class shares.
- The outermost entry of the horizontal beam table was left out.
- `examples/segmentation_dataset.py` refuses line numbers of 1000 and more, which shared a seed with another survey.

## 0.9.0-beta

First public version.

- `Simulator` with the modes physics, experimental and legacy_v4, and two engines: `reference` and `fast` (graphics card).
- Instrument profiles that refuse unknown values instead of guessing them. Receiver noise has no default.
- Labels, shadow mask and ground position for every sample; optional shares of each class and of visible ground.
- `World.with_objects(mask)`: boulders, walls and wrecks keep their exact shape and shadow.
- Random relief fixed to the ground for rock and sand, optional sand ripples.
- Vehicle attitude, lever arm and trajectories from CSV. Movement within a ping and a near-field beam as experimental models.
- `presets.calibrated`, `randomized.draw`.
- `xtf.write_xtf`, in local metres or in latitude and longitude.

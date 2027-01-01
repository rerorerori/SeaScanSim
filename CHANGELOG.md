# Changelog

## Unreleased

Changed:
- The depth map is used as it is; random relief is added only where it is finer than the map cells. Before, the map was smoothed by 2.5 m
  under random relief. `Seabed(map_detail="replace")` brings that back. Images of rock and sloping ground differ from 0.9.0-beta.
- With "replace", ground without random relief is no longer smoothed, and the smoothing fades in over 5 m.
- `write_xtf` stores the position of the sonar, not of the vehicle, when the instrument has a lever arm.
- `Recording` takes 2 to 32 whole bits.

Fixed:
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

# Changelog

## 0.9.0-beta (unreleased)

First public version.

- `Simulator` with the modes physics, experimental and legacy_v4, and two engines: `reference` and `fast` (graphics card).
- Instrument profiles that refuse unknown values instead of guessing them. Receiver noise has no default.
- Labels, shadow mask and ground position for every sample; optional shares of each class and of visible ground.
- `World.with_objects(mask)`: boulders, walls and wrecks keep their exact shape and shadow.
- Random relief fixed to the ground for rock and sand, optional sand ripples.
- Vehicle attitude, lever arm and trajectories from CSV. Movement within a ping and a near-field beam as experimental models.
- `presets.calibrated`, `randomized.draw`.
- `xtf.write_xtf`, in local metres or in latitude and longitude.

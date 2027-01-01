"""One entry point for the three ways to run the package."""
from . import physics, profiles
from .instrument import Instrument, from_profile
from .physics import Experimental, Numerics
from .scene import Scene, Trajectory
from .simulate import simulate as simulate_v4

MODES = ("physics", "legacy_v4", "experimental")


class Simulator:
    """Simulator(sensor, mode).simulate(scene, track)

    mode "physics": equations only. "experimental": the same engine, with models that are not validated switched on through
    experimental=Experimental(...). "legacy_v4": the older engine with curves fitted to one sonar; returns its Record.
    sensor: profile name, Profile or Instrument. normalize, soft_labels: see physics.render.
    engine: "reference", or "fast" for the batched engine (fast/__init__.py: same physics, other random numbers per seed).
    Other keywords go to instrument.from_profile.
    """

    def __init__(self, sensor="klein_3000h_445", mode="physics", experimental: Experimental | None = None,
                 numerics: Numerics = Numerics(), normalize=True, soft_labels=False, engine="reference", **settings):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if (experimental is not None and experimental.used()) and mode != "experimental":
            raise ValueError("experimental models need mode='experimental'")
        if engine not in ("reference", "fast"):
            raise ValueError("engine must be 'reference' or 'fast'")
        if engine == "fast" and mode == "legacy_v4":
            raise ValueError("the fast engine has no legacy_v4 mode")
        self.engine = engine
        self.mode, self.experimental, self.numerics = mode, experimental or Experimental(), numerics
        self.normalize, self.soft_labels = normalize, soft_labels
        if mode == "legacy_v4":
            if not normalize or soft_labels:
                raise ValueError("normalize and soft_labels belong to the physics engine")
            if settings:
                raise TypeError("legacy_v4 takes no instrument settings; call seascansim.simulate for full control")
            p = sensor if isinstance(sensor, profiles.Profile) else profiles.load(sensor)
            self.instrument = p.sonar()
        elif isinstance(sensor, Instrument):
            if settings:
                raise TypeError("settings apply to profiles, not to a ready Instrument")
            self.instrument = sensor
        else:
            self.instrument = from_profile(sensor, **settings)

    def simulate(self, scene: Scene, track: Trajectory, seed=0, terrain_seed=0, device="cpu"):
        if self.mode == "legacy_v4":
            import torch
            w = scene.world
            below = w.height(torch.tensor(track.x), torch.tensor(track.y)).numpy()
            return simulate_v4(w, track.x, track.y, track.z - below, track.heading, self.instrument, scene.seabed, scene.water,
                               seed, terrain_seed, device)
        if self.engine == "fast":
            from . import fast
            return fast.render(scene, track, self.instrument, seed, terrain_seed, device, self.experimental, self.numerics,
                               self.normalize, self.soft_labels)
        return physics.render(scene, track, self.instrument, seed, terrain_seed, device, self.experimental,
                              numerics=self.numerics, normalize=self.normalize, soft_labels=self.soft_labels)

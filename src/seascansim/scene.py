"""Scene (seabed, scattering, water) and trajectory of the physics engine, with readers for common files."""
import csv
import warnings
from dataclasses import dataclass, field

import numpy as np

from ._check import number
from .config import MIXED, MUD, ROCK, SEDIMENT, UNKNOWN, Seabed
from .simulate import World, check_classes
from .water import Water


@dataclass(frozen=True)
class Scattering:
    """Power scattered back per unit area: 10^(level/10) * cos(local incidence)^exponent.

    exponent 2 is Lambert's law. The levels are ASSUMED round numbers relative to sand, not measurements: replace them for
    quantitative work. frequency_slope (Seabed) is applied on top.
    """
    level_db: tuple = ((SEDIMENT, 0.0), (MIXED, 3.0), (ROCK, 8.0), (MUD, -7.0), (UNKNOWN, 0.0))
    exponent: float = 2.0

    def __post_init__(self):
        number(self, "exponent", 0)
        levels = dict(self.level_db)
        if len(levels) != len(tuple(self.level_db)):
            raise ValueError("level_db names a class twice")
        if set(levels) != {SEDIMENT, MIXED, ROCK, MUD, UNKNOWN} or not np.isfinite(list(levels.values())).all():
            raise ValueError("level_db needs one finite level for each of the classes 0, 1, 2, 3 and 255")


@dataclass
class Scene:
    """The physics engine takes relief from seabed (rock, sediment, ripples, mixed ground) and levels from scattering.
    It ignores the fitted parts of seabed: rock_gamma_shape, mud_offset_db and texture_db belong to legacy_v4,
    which in turn ignores map_detail.
    """
    world: World
    seabed: Seabed = field(default_factory=Seabed)
    scattering: Scattering = field(default_factory=Scattering)
    water: Water = field(default_factory=Water)
    sound_speed: float | None = None         # measured value; None: from water

    def __post_init__(self):
        if self.sound_speed is not None and not (np.isfinite(self.sound_speed) and self.sound_speed > 0):
            raise ValueError("sound_speed must be positive")
        for name, low, high in (("temperature_c", -5, 50), ("salinity", 0, 100), ("depth_m", 0, 11000), ("ph", 0, 14)):
            number(self.water, name, low, high)                   # here, because water.py is frozen with legacy_v4
        t, s, d = self.water.temperature_c, self.water.salinity, self.water.depth_m
        if not (-2 <= t <= 30 and 30 <= s <= 40 and d <= 8000):
            warnings.warn(f"water of {t:g} degrees, salinity {s:g} and {d:g} m depth lies outside the range of the sound speed formula "
                          "(Mackenzie 1981: -2 to 30 degrees, salinity 30 to 40, down to 8000 m); it is extrapolated", stacklevel=3)

    def speed(self):
        return self.water.sound_speed() if self.sound_speed is None else self.sound_speed

    @classmethod
    def from_bathymetry(cls, path, classes=None, **kw):
        """ESRI ASCII grid (.asc), GeoTIFF (.tif, needs rasterio) or .npz with depth, cell_m, x0, y1 and optional classes.

        Elevation in metres, positive upwards. Gaps are refused: fill them first. classes: raster of class codes or one code.
        """
        z, cell, x0, y1, c = _read_grid(str(path))
        c = classes if classes is not None else SEDIMENT if c is None else c
        c = np.full(z.shape, c) if np.ndim(c) == 0 else np.asarray(c)
        check_classes(c)                                          # before uint8 would turn 258 into 2
        c = c.astype(np.uint8)
        return cls(World(z.astype(np.float32), c, cell, x0, y1), **kw)


def _read_grid(path):
    low = path.lower()
    if low.endswith(".asc"):
        with open(path) as f:
            head = {}
            while True:
                at = f.tell()
                w = f.readline().split()
                if len(w) != 2 or w[0][0] in "-.0123456789":
                    f.seek(at)
                    break
                head[w[0].lower()] = float(w[1])
            z = np.loadtxt(f, ndmin=2)
        z[z == head.get("nodata_value", -9999.0)] = np.nan
        cell = head["cellsize"]
        if z.shape != (int(head["nrows"]), int(head["ncols"])):
            raise ValueError(f"{path}: header and data disagree about the size")
        half = cell / 2 if "xllcenter" in head else 0.0
        x0 = head.get("xllcorner", head.get("xllcenter")) - half
        y0 = head.get("yllcorner", head.get("yllcenter")) - half
        return z, cell, x0, y0 + len(z) * cell, None
    if low.endswith((".tif", ".tiff")):
        try:
            import rasterio
        except ImportError as e:
            raise ImportError("GeoTIFF needs rasterio: pip install rasterio") from e
        with rasterio.open(path) as d:
            t = d.transform
            if t.b or t.d or abs(t.a + t.e) > 1e-6 * t.a:
                raise ValueError(f"{path}: north-up raster with square cells needed")
            if d.crs is not None and d.crs.is_geographic:
                raise ValueError(f"{path}: coordinates are in degrees; reproject to metres first")
            if d.crs is not None and d.crs.is_projected and abs(d.crs.linear_units_factor[1] - 1) > 1e-9:
                raise ValueError(f"{path}: coordinates are in {d.crs.linear_units_factor[0]}; reproject to metres first")
            return d.read(1, masked=True).astype(float).filled(np.nan), t.a, t.c, t.f, None
    if low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as d:
            return d["depth"], float(d["cell_m"]), float(d["x0"]), float(d["y1"]), d["classes"] if "classes" in d else None
    raise ValueError(f"{path}: use .asc, .tif or .npz")


@dataclass
class Trajectory:
    """State at every transmission. z: elevation of the sonar, m, same reference as the seabed. Angles in degrees:
    heading clockwise from north, pitch nose-up, roll starboard-down. x, y, z are those of the navigation point.
    """
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    heading: np.ndarray
    pitch: np.ndarray | float = 0.0
    roll: np.ndarray | float = 0.0

    def __post_init__(self):
        n = np.size(self.t)
        for k in ("t", "x", "y", "z", "heading", "pitch", "roll"):
            v = np.array(np.broadcast_to(np.asarray(getattr(self, k), float), (n,)) if np.size(getattr(self, k)) in (1, n)
                         else np.full(0, 0.0))
            if len(v) != n:
                raise ValueError(f"{k} must have {n} values")
            if not np.isfinite(v).all():
                raise ValueError(f"{k} contains NaN or infinite values")
            setattr(self, k, v)
        if n < 1 or (np.diff(self.t) <= 0).any():
            raise ValueError("ping times must increase")
        if abs(self.pitch).max() > 80:
            raise ValueError("pitch beyond 80 degrees: a sonar that points up or down the water column has no side view")

    def __len__(self):
        return len(self.t)

    @classmethod
    def above_bottom(cls, world, x, y, altitude, heading, ping_s, pitch=0.0, roll=0.0):
        """Constant height above the seabed under the vehicle."""
        import torch
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = world.height(torch.tensor(x), torch.tensor(y)).numpy().astype(float) + altitude
        t = np.arange(len(x)) * ping_s if np.ndim(ping_s) == 0 else np.asarray(ping_s, float)
        return cls(t, x, y, z, heading, pitch, roll)

    @classmethod
    def from_csv(cls, path, ping_times=None):
        """Columns t, x, y, z (or depth, positive down), heading and optional pitch, roll. ping_times: resample to these."""
        with open(path, newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{path}: no rows")
        c = {k.strip().lower(): np.array([float(r[k]) for r in rows]) for k in rows[0]}
        if "z" not in c and "depth" in c:
            c["z"] = -c["depth"]
        lacking = [k for k in ("t", "x", "y", "z", "heading") if k not in c]
        if lacking:
            raise ValueError(f"{path}: missing columns {lacking}")
        track = cls(*(c[k] for k in ("t", "x", "y", "z", "heading")), c.get("pitch", 0.0), c.get("roll", 0.0))
        return track if ping_times is None else track.at(ping_times)

    def at(self, times):
        """Linear interpolation; times outside the record are refused."""
        times = np.asarray(times, float)
        if times.min() < self.t[0] or times.max() > self.t[-1]:
            raise ValueError("ping times lie outside the trajectory")
        q = lambda v: np.interp(times, self.t, v)
        return Trajectory(times, q(self.x), q(self.y), q(self.z), np.degrees(q(np.unwrap(np.radians(self.heading)))),
                          q(self.pitch), q(self.roll))

"""Physics engine: one energy sum over the seabed gives echo level, speckle, shadow map and labels together.

For every ping, side and direction inside the horizontal beam, the ground is walked outwards. Each visible patch returns
    scattering(incidence) * area * two-way beam pattern * spreading^-4 * absorption
into its slant-range cell. The summed power is the variance of a circular complex Gaussian field (many scatterers per
cell), which passes through the pulse response, the envelope detector and the recorder.

The horizontal beam ends at its first nulls (about 0.3 % of the energy is outside).
Without InPing, sonar and vehicle stand still during a ping. No multipath, refraction, volume or surface echo. Levels are relative.
"""
import math
import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch

from . import aperture, surface
from ._check import number, numbers_of
from .config import MIXED, MUD, ROCK, SEDIMENT, UNKNOWN, Seabed
from .instrument import Instrument
from .rock_fine import RockFine
from .scene import Scattering, Scene, Trajectory
from .water import Water

CLASSES = (SEDIMENT, MIXED, ROCK, MUD, UNKNOWN)
OVER = 4                                     # signal samples per output sample


@dataclass(frozen=True)
class Numerics:
    """rays: directions across the main lobe. sub: class samples per patch and direction (sub x sub), used only where a patch
    touches a class boundary. With 15 x 8 the rms energy error of a flat
    target is below 1 % from 0.5 m on, 1.5 % at 0.2 m, 3 % at 0.1 m and 6 % at 0.05 m; the peak stays within 5 %.
    """
    rays: int = 15
    sub: int = 8

    def __post_init__(self):
        if self.rays < 3 or self.rays % 2 == 0 or self.sub < 1:
            raise ValueError("rays must be odd and at least 3, sub at least 1")

    def u(self):
        return (np.arange(self.rays) + 0.5) / self.rays * 2 - 1


def warn_outside(world, gx, gy):
    """Warn when most of the echo comes from beyond the map, where the edge cells are repeated."""
    rows, cols = world.depth.shape
    x1, y0 = world.x0 + cols * world.cell_m, world.y1 - rows * world.cell_m
    back = np.isfinite(gx)
    away = back & ((gx < world.x0) | (gx > x1) | (gy < y0) | (gy > world.y1))
    if away.sum() > 0.5 * max(back.sum(), 1):
        warnings.warn(f"most of the echo comes from outside the map (map: x {world.x0:g} to {x1:g}, y {y0:g} to {world.y1:g} m); "
                      "World.y1 is the northern edge", stacklevel=4)


def warn_flattened(before, after, limit_m=0.5):
    """Warn when the smoothing that makes room for the random relief also lowers objects of the map: their shadows shrink or vanish."""
    lost = float(np.nanmax(np.asarray(before.depth, dtype=np.float64) - after.depth))
    if lost > limit_m:
        warnings.warn(f"smoothing the depth map (about {surface.DTM_SIGMA_M:g} m) lowers objects on it by up to {lost:.1f} m, so narrow objects "
                      "lose their shadow; mark them with World.with_objects(mask) to keep their exact shape", stacklevel=5)


def patch_shares(r_cells, extent, counted):
    """Range cells covered by every patch and the share of its echo in each: (cell, share), one pair per step. Lengths in cells.
    A flat patch touches one or two cells; the face of a step or boulder covers more and is spread evenly over all of them.
    counted: patches whose shares must be complete; the others may be cut short."""
    extent = extent.clamp(min=1e-6)
    lo = (r_cells - extent / 2).clamp(min=0)
    first = torch.floor(lo).long()
    count = torch.where(counted, torch.floor(lo + extent).long() - first, 0)
    for k in range(int(count.max()) + 1):
        cell = first + k
        yield cell, ((torch.minimum(lo + extent, cell + 1.0) - torch.maximum(lo, cell.double())).clamp(min=0) / extent).float()


def signal_samples(sub, waveform=None):
    """Signal samples per output sample: a multiple of the energy cells, so that every cell hands on exactly its own energy.
    Even for a tone burst, see output_grid."""
    ov = sub * math.ceil(OVER / sub)
    return 2 * ov if ov % 2 and waveform is not None and not hasattr(waveform, "f0_hz") else ov


def output_grid(ov, waveform, spec):
    """First signal sample to hand out, and the spectrum of the pulse, so that outputs lie in the middle of their range cell.

    Signal sample i holds the energy of the ground from i to i + 1. Step n of a tone burst covers the delays n to n + 1, so output i is
    the signal at i + 1: with an even number the middle, ov / 2, is met exactly. A compressed chirp is centred on delay 0, so output i
    lies at i + 1/2: exact for an odd number; for an even one the pulse, which is band limited, is delayed by half a sample."""
    if not hasattr(waveform, "f0_hz"):
        return ov // 2 - 1, spec
    return ov // 2, spec if ov % 2 else spec * np.exp(-1j * np.pi * np.fft.fftfreq(len(spec)))


def ray_width(u, reach, st, ct, ahead, z, r, rise, sin_theta):
    """Ground covered along the track per unit of u (half beams). The ray meets the ground at a = (z sin(pitch) + u reach) / cos(pitch),
    with reach = r sin_theta + margin; both z and r change with a where the ground rises (rise: slope along the track)."""
    return reach / (ct + rise * st - u * sin_theta * (ahead - z * rise) / r).clamp(min=0.05)


def rays_needed(range_m, length, lam, broad=1.0):
    """Rays for a moving near-field beam from this range outwards. The beam ripples along the track with a period of about
    lam r / L. The product of the transmit and the receive pattern holds waves up to 2 L / (lam r), whatever the movement is, and
    the rays cover 4 r lam / L + 3 L, so the sum is free of aliasing from 8 + 6 L^2 / (lam r) rays on; 10 % are added. Direct
    integrals: below 0.1 dB in 3000 of 3000 random cases (100-900 kHz, 0.3-1.5 m, 4-120 m, movement up to 4 beam widths, uniform
    antenna, even ground). The rule used before (1.3 rays per period) failed in 1285 of them, by up to 1.4 dB."""
    n = max(21, math.ceil(1.1 * (8 * broad + 6 * length**2 / (lam * range_m))))
    return n + 1 - n % 2


def rays_reach_from(rays, length, lam, broad=1.0):
    """Nearest range (m) at which this number of rays is enough by the same rule."""
    free = rays / 1.1 - 8 * broad
    return 6 * length**2 / (lam * free) if free > 0 else math.inf


@dataclass(frozen=True)
class InPing:
    """Movement between transmission and reception. Every part can be switched off.

    Track positions and angles are interpolated in time; time_s with yaw/pitch/roll (deg) adds fast angles on top, on the
    clock of Trajectory.t. Roll acts only through the vertical beam and the lever arm.
    """
    advance: bool = True
    slow_roll: bool = True
    slow_pitch: bool = True
    time_s: np.ndarray | None = None
    yaw_deg: np.ndarray | float = 0.0
    pitch_deg: np.ndarray | float = 0.0
    roll_deg: np.ndarray | float = 0.0

    def __post_init__(self):
        for k in ("yaw_deg", "pitch_deg", "roll_deg"):
            if not np.isfinite(getattr(self, k)).all():
                raise ValueError(f"{k} contains NaN or infinite values")
        if self.time_s is not None and not (np.ndim(self.time_s) == 1 and np.isfinite(self.time_s).all() and (np.diff(self.time_s) > 0).all()):
            raise ValueError("time_s must be a list of increasing times")

    def fast(self, name, t):
        v = getattr(self, name + "_deg")
        if self.time_s is None:
            if np.any(np.asarray(v) != 0):
                raise ValueError("fast angles need time_s")
            return np.zeros_like(t)
        if t.min() < self.time_s[0] or t.max() > self.time_s[-1]:
            raise ValueError("time_s must cover the whole line, including the last reception")
        return np.radians(np.interp(t, self.time_s, np.broadcast_to(v, np.shape(self.time_s))))


def _at(t, tk, v):
    """Linear interpolation that continues with the last speed after the last ping."""
    if len(tk) < 2:
        return np.full_like(t, v[0])
    dt = tk[-1] - tk[-2]
    return np.interp(t, np.r_[tk, tk[-1] + 10 * dt], np.r_[v, v[-1] + 10 * (v[-1] - v[-2])])


@dataclass(frozen=True)
class Experimental:
    """Models that did not pass, or have not had, an independent test. All off by default."""
    near_field_beam: bool = False            # the near field with antenna_m and taper; without them Beam(near_field=True) does it
    antenna_m: float | None = None           # antenna length for the two items around this line. None: from the beam width
    taper: str = "uniform"
    overlap_speckle: bool = False            # neighbouring pings share scatterers where their antenna positions overlap
    in_ping: InPing | None = None            # movement between transmission and reception
    range_ambiguity: bool = False            # echo of the previous ping from beyond the ambiguity range
    ping_gain_db: tuple | None = None        # (common, opposite) rms level change per ping, independent between pings

    rock_fine: RockFine | None = None        # own strength for rock relief shorter than about 3 m (rock_fine.py)
    residual_gain: bool = False              # ping_gain_db holds only the part that in_ping does not explain

    def __post_init__(self):
        number(self, "antenna_m", above=0, none=True)
        if self.ping_gain_db is not None:
            numbers_of(self, "ping_gain_db", 2)
            if min(self.ping_gain_db) < 0:
                raise ValueError("ping_gain_db holds rms values, which are not negative")
        if self.in_ping is not None and self.ping_gain_db is not None and not self.residual_gain:
            raise ValueError("in_ping and ping_gain_db describe the same fading; use one of them, or fit only the rest")
        if self.taper not in aperture.TAPERS:
            raise ValueError(f"taper must be one of {aperture.TAPERS}")
        if (self.antenna_m is not None or self.taper != "uniform") and not self.near_field_beam:
            raise ValueError("antenna_m and taper need near_field_beam=True, otherwise beam and speckle disagree")

    def used(self):
        return tuple(k for k in ("near_field_beam", "overlap_speckle", "in_ping", "range_ambiguity",
                                 "ping_gain_db", "rock_fine") if getattr(self, k) not in (None, False))


@dataclass
class Image:
    """Arrays are pings x 2 x samples (0 port, 1 starboard; near to far).

    amplitude: recorded number; shadow: True where no visible ground lies in the cell; label: class with the most echo power
    (255: water column, shadow or outside the map); x, y: power-weighted ground position (NaN where nothing returns).
    """
    amplitude: np.ndarray
    label: np.ndarray
    shadow: np.ndarray
    x: np.ndarray
    y: np.ndarray
    slant_range: np.ndarray
    first_return: np.ndarray                 # pings x 2, m: nearest ground that the main lobe sees, not a detection in the echo
    altitude: np.ndarray
    expected_power: np.ndarray               # before speckle, noise and recorder
    meta: dict = field(default_factory=dict)
    class_share: np.ndarray | None = None    # pings x 2 x samples x CLASSES: share of the echo power; zero where nothing returns
    visible_share: np.ndarray | None = None  # share of the ground area in the cell that the sonar sees; NaN without ground

    @property
    def db(self):
        return 20 * np.log10(np.maximum(self.amplitude, 1e-12))


def _two_way_table(lam, nodes, half, u, length, taper, dev):
    """Two-way Fresnel power on (range, ray), averaged over the along-track cell of each ray, so the energy is exact."""
    return torch.tensor(_two_way(lam, tuple(nodes), tuple(half), len(u), length, taper), device=dev, dtype=torch.float32)


@lru_cache(maxsize=8)                         # takes seconds, and every line of a survey needs the same one
def _two_way(lam, nodes, half, n, length, taper):
    fine = (np.arange(n * 40) + 0.5) / (n * 40) * 2 - 1
    out = [(abs(aperture.field(max(r, 0.3), fine * h, lam, length, taper)) ** 4).reshape(n, 40).mean(1) for r, h in zip(nodes, half)]
    return np.array(out)


WIDE_BEAM = "movement within a ping and near_field_beam need a horizontal beam narrower than about 48 degrees"
WIDE, FINE = 2.0, 401                        # one-way table: covers +-WIDE half windows with FINE nodes


def _one_way_table(lam, nodes, half, length, taper, near, dev):
    grid = np.linspace(-WIDE, WIDE, FINE)
    out = [abs(aperture.field(max(r, 0.3), grid * h, lam, length, taper, near)) ** 2 for r, h in zip(nodes, half)]
    return torch.tensor(np.array(out), device=dev, dtype=torch.float32)


def _look_up(table, v, t, x):
    """Bilinear: v, t range node and fraction; x offset in half windows. Zero outside the table."""
    g = ((x + WIDE) / (2 * WIDE) * (FINE - 1)).float()
    j = torch.floor(g).long()
    ok = (g >= 0) & (g <= FINE - 1)
    j = j.clamp(0, FINE - 2)
    w = g - j
    low = table[v, j] * (1 - w) + table[v, j + 1] * w
    high = table[v + 1, j] * (1 - w) + table[v + 1, j + 1] * w
    return (low * (1 - t) + high * t) * ok


EDGE_M = 5.0     # inside ground with random relief, the map goes from unchanged at the edge to smoothed over this distance


def _inside(relief, steps):
    """Cells between a cell with random relief and the ground without: 0 outside, 1 in the outermost cell, at most steps + 1."""
    left = torch.as_tensor(relief, dtype=torch.float32)[None, None]
    depth = left.clone()
    for k in range(steps):                          # cells from the edge; square and cross in turn, close to a round distance
        out = torch.nn.functional.pad(1 - left, (1, 1, 1, 1), mode="replicate")
        pool = lambda kernel: torch.nn.functional.max_pool2d(out, kernel, 1)
        grown = pool(3) if k % 2 else torch.maximum(pool((3, 1))[..., 1:-1], pool((1, 3))[..., 1:-1, :])
        left = 1 - grown
        depth += left
    return depth[0, 0].numpy()


def _smooth(world):
    """The random relief replaces what a smoothing of surface.DTM_SIGMA_M removes, so the map has to be smoothed first;
    otherwise that part of the relief counts twice. Coarse maps hold no such detail and stay as they are.
    """
    s = surface.DTM_SIGMA_M / world.cell_m
    if s < 1:
        return world
    n = int(4 * s + 0.5)
    k = torch.exp(-0.5 * (torch.arange(-n, n + 1) / s) ** 2)[None, None]
    blur = lambda a: torch.nn.functional.conv2d(torch.nn.functional.conv2d(a[None, None], k[..., None], padding=(n, 0)),
                                                k[:, :, None], padding=(0, n))[0, 0]
    z = torch.as_tensor(world.depth, dtype=torch.float32)
    mean = z.mean()
    return replace(world, depth=(blur(z - mean) / blur(torch.ones_like(z)) + mean).numpy())


class _Ground:
    def __init__(self, scene: Scene, terrain_seed, dev, f_khz, fine: RockFine | None = None):
        self.s, self.dev, sb = scene, dev, scene.seabed
        self.relief = surface.Terrain(sb, terrain_seed, dev) if self._rough() else None
        self.law = fine if self.relief is not None else None
        if self.law is not None:
            self.long, self.short = (v.to(dev) for v in fine.tiles(terrain_seed, sb.rock_outer_scale_m, self.relief))
        # share: of the relief the map could show, None = all of it. rim: cells from the edge of the relief, at most 2
        self.world, self.share, self.rim = scene.world, None, None
        if sb.map_detail not in ("replace", "keep"):
            raise ValueError("map_detail must be 'replace' or 'keep'")
        if self.relief is not None and (sb.map_detail == "keep" or surface.DTM_SIGMA_M >= scene.world.cell_m):
            steps = max(1, math.ceil(EDGE_M / scene.world.cell_m))
            inside = _inside(self._relief_cells(), steps)
            t = np.maximum(inside - 1, 0) / steps
            w = np.zeros_like(t) if sb.map_detail == "keep" else t * t * (3 - 2 * t)
            if inside.min() == 0:
                self.rim = replace(scene.world, depth=np.minimum(inside, 2), objects=None)
            if w.any():
                d = scene.world.depth
                z = _smooth(scene.world).depth
                self.world = replace(scene.world, depth=np.where(w == 1, z, np.where(w == 0, d, d + w * (z - d))).astype(np.float32))
            if w.min() < 1:
                self.share = replace(scene.world, depth=np.sqrt(w * (2 - w)), objects=None)        # map detail (1 - w)^2 plus this squared = 1
                self.coarse = {}
        if self.world is not scene.world:
            warn_flattened(scene.world, self.world)
        self.objects = None
        if scene.world.objects is not None:                       # exact geometry: neither smoothed nor covered by random relief
            self.objects = torch.as_tensor(scene.world.objects != 0, device=dev)
            self.world = replace(self.world, depth=(self.world.depth + scene.world.objects).astype(np.float32), objects=None)
        self.rough = None
        if self.relief is not None and sb.rock_strength_from_depth and scene.world.cell_m <= 1.5:
            self.rough = scene.world.rock_roughness().to(dev)
        elif self.relief is not None and sb.rock_strength_from_depth:
            warnings.warn(f"the depth map cell is {scene.world.cell_m:g} m: above 1.5 m the rock roughness cannot be taken from the map "
                          "and the fixed rock_strength_db is used everywhere, so the same ground looks different than on a finer map", stacklevel=2)
        lift = 10 * math.log10(min(max(f_khz, 100.0), 445.0) / 445.0)
        level = np.full(256, np.nan)
        for c, v in scene.scattering.level_db:
            level[c] = v
        for c, v in zip((SEDIMENT, MIXED, ROCK, MUD), sb.frequency_slope):
            level[c] += lift * v
        if np.isnan(level[list(CLASSES)]).any():
            raise ValueError("scattering levels are needed for every class")
        self.power = torch.tensor(10 ** (np.nan_to_num(level) / 10), device=dev, dtype=torch.float32)
        self.border = None

    def mark_borders(self, reach_m):
        """True where another class, or the end of the map, lies within reach_m."""
        k = int(math.ceil(reach_m / self.s.world.cell_m)) * 2 + 1
        a = torch.nn.functional.pad(torch.as_tensor(self.s.world.classes, device=self.dev).float()[None, None], (1, 1, 1, 1), value=-1.0)
        pool = lambda q: torch.nn.functional.max_pool2d(q, k, 1, k // 2)
        self.border = (pool(a) != -pool(-a))[0, 0]

    def mean_power(self, x, y, lab, sub, along, across, sh, ch, sg):
        """Scattering of a patch: mean over sub x sub points where the patch may touch a border."""
        out = self.power[lab.long()]
        if sub == 1:
            return out
        w = self.s.world
        i = (torch.floor((w.y1 - y) / w.cell_m).long() + 1).clamp(0, self.border.shape[0] - 1)
        j = (torch.floor((x - w.x0) / w.cell_m).long() + 1).clamp(0, self.border.shape[1] - 1)
        near = self.border[i, j].nonzero(as_tuple=True)
        if not len(near[0]):
            return out
        full = lambda v: v.expand_as(x)[near] if torch.is_tensor(v) else v
        x0, y0, s_, c_, al = x[near], y[near], full(sh), full(ch), full(along)
        p = torch.zeros_like(out[near])
        o = ((np.arange(sub) + 0.5) / sub - 0.5).tolist()
        for a in o:
            for b in o:
                da, db = al * a, across * b * sg
                p += self.power[w.label(x0 + da * s_ + db * c_, y0 + da * c_ - db * s_).long()]
        out = out.clone()
        out[near] = p / sub**2
        return out

    def _rough(self):
        sb = self.s.seabed
        rock = np.isin(self.s.world.classes, (ROCK, MIXED)).any()
        return sb.sediment_slope_deg > 0 or sb.ripple_wavelength_m > 0 or bool(rock)

    def _relief_cells(self):
        """True where fine() adds relief."""
        sb, c = self.s.seabed, self.s.world.classes
        on = np.isin(c, (ROCK, MIXED))
        if sb.sediment_slope_deg > 0:
            on = np.ones_like(on)
        elif sb.ripple_wavelength_m > 0:
            on = on | (c == SEDIMENT)
        return on if self.s.world.objects is None else on & (self.s.world.objects == 0)

    def _sample(self, name, tile, x, y):
        """Relief at a place, without what the map shows there itself."""
        out = self.relief.sample(tile, x, y)
        if self.share is None:
            return out
        share = self.share.height(x, y)
        part = (share < 1).nonzero(as_tuple=True)
        if len(part[0]):
            if name not in self.coarse:
                self.coarse[name] = surface.resolved_part(tile, self.relief.TILE_CELL, self.s.world.cell_m)
            full = lambda v: v.expand_as(out)[part]
            out[part] -= (1 - share[part]) * self.relief.sample(self.coarse[name], full(x), full(y))
        return out

    def base(self, x, y):
        return self.world.height(x, y)

    def fine(self, x, y, lab):
        """Relief below the resolution of the map."""
        out = torch.zeros_like(x, dtype=torch.float32)
        if self.relief is None:
            return out
        t, sb = self.relief, self.s.seabed
        rock = lab == ROCK
        if bool((lab == MIXED).any()) and sb.mixed_rock_fraction > 0:
            rock = rock | ((lab == MIXED) & t.mixed_rock(x, y))
        if t.sediment is not None:
            out = torch.where(rock & (not sb.sediment_on_rock), out, self._sample("sediment", t.sediment, x, y))
        if t.ripple is not None:
            out = torch.where(lab == SEDIMENT, out + t.ripples(x, y), out)
        if bool(rock.any()):
            amp = 10 ** (sb.rock_strength_db / 20)
            if self.rough is not None:
                amp = torch.nan_to_num(self.s.world.nearest(self.rough, x, y), nan=amp)
            if t.strength is not None:
                amp = amp * 10 ** (sb.rock_strength_spread_db * t.sample(t.strength, x, y).clamp(-2.5, 2.5) / 20)
            if self.law is None:
                relief = self._sample("rock", t.rock, x, y) * amp
            else:
                relief = self._sample("long", self.long, x, y) * amp + self._sample("short", self.short, x, y) * self.law.amplitude(amp)
            out = torch.where(rock, relief + (out if sb.sediment_on_rock else 0), out)
        if self.rim is not None:                                  # starts from zero at the edge, full 1.5 cells further in
            out = out * ((self.rim.height(x, y) - 0.5) / 1.5).clamp(0, 1)
        if self.objects is not None:
            out = torch.where(self.s.world.nearest(self.objects, x, y), torch.zeros_like(out), out)
        return out


def render(scene: Scene, track: Trajectory, ins: Instrument, seed=0, terrain_seed=0, device="cpu",
           experimental: Experimental = Experimental(), chunk=32, sides=(-1, 1), numerics: Numerics = Numerics(),
           normalize=True, soft_labels=False) -> Image:
    """Simulate one line. seed: speckle, noise and ping gain. terrain_seed: relief fixed to the ground.

    normalize=True divides by the rms of this line, so levels compare only within the line. False keeps one scale for all
    scenes and settings of an instrument: amplitude 1 is the echo of flat 0 dB ground at 45 degrees and range
    receiver.snr_range_m, without absorption and without the loss of the scattering law at 45 degrees (3 dB for exponent 2). soft_labels=True adds class_share and visible_share to the image.
    class_share is a share of echo power, not of area, and counts every ray as one class (error up to half a ray at a border).
    """
    c, n, dev = scene.speed(), len(track), torch.device(device)
    f = ins.waveform.center_hz
    lam, dt = c / f, ins.recording.interval(c)
    ns, dr = ins.recording.samples, c * dt / 2
    rmax = ns * dr
    resolution = c * ins.waveform.duration_s / 2 if not hasattr(ins.waveform, "f0_hz") else c / 2 / ins.waveform.bandwidth_hz
    sub = max(1, math.ceil(dr / (resolution / 1.5)))              # energy cells per output sample
    de = dr / sub
    fold = experimental.range_ambiguity
    step = np.r_[np.inf, np.diff(track.t)] * c / 2
    if n > 1 and step[1:].min() < rmax * (1 - 1e-9):             # 0.3 - 0.2 is not exactly 0.1
        raise ValueError("a ping starts before the previous record ends")
    far = rmax + (step[1:].max() if fold and n > 1 else 0.0)
    ne, keep = int(math.ceil(far / de)), ns * sub
    ground = _Ground(scene, terrain_seed, dev, f / 1e3, experimental.rock_fine)
    att = [torch.tensor(np.radians(v), device=dev) for v in (track.heading, track.pitch, track.roll)]
    pos = [torch.tensor(v, device=dev) for v in (track.x, track.y, track.z)]
    lf, ls, ld = ins.lever_m
    w = scene.world
    rows, cols = w.depth.shape
    yy = (torch.arange(int(math.ceil(far / de)), device=dev, dtype=torch.float64) + 0.5) * de
    # main lobe between its first nulls; in the near field at least the antenna itself
    length = experimental.antenna_m or ins.beam.aperture(lam)
    broad = {"uniform": 1.0, "taylor": 1.45, "hann": 2.0, "gauss": 2.0}[experimental.taper]
    theta = math.asin(min(1.0, broad * lam / length))
    rays, move = numerics.rays, experimental.in_ping
    near = experimental.near_field_beam or ins.beam.has_near_field(lam)
    margin = 0.75 * length if near else 0.0
    if near and move is not None:
        good = rays_reach_from(rays, length, lam, broad)
        lowest = float((torch.tensor(track.z, device=dev) - ground.base(*(torch.tensor(q, device=dev, dtype=torch.float64)[:, None]
                                                                          for q in (track.x, track.y)))[:, 0]).min())
        if rays < 21 or good > max(lowest, 0.3):
            warnings.warn(f"{rays} rays may undersample the near-field beam of a moving sonar nearer than {good:.0f} m: too few rays make "
                          f"the fading several times too strong or give it the wrong sign. {rays_needed(max(lowest, 0.3), length, lam, broad)}"
                          f" rays agree with a direct sum to 0.1 dB from the lowest altitude ({lowest:.0f} m) on", stacklevel=2)
    if (near or move is not None) and theta > 1.3:
        raise ValueError(WIDE_BEAM)
    u = torch.tensor(numerics.u(), device=dev)
    if numerics.sub > 1:
        ground.mark_borders(de + 2 / rays * (far * math.sin(theta) + margin))
    alpha = scene.water.absorption(f / 1e3)
    table = one = None
    if near or move is not None:
        nodes = np.geomspace(0.3, 2 * far, 400)
        half = nodes * math.sin(theta) + margin
        if move is None:
            table = _two_way_table(lam, nodes, half, numerics.u(), length, experimental.taper, dev)
        else:
            one = _one_way_table(lam, nodes, half, length, experimental.taper, near, dev)
        nodes_t = torch.tensor(np.log(nodes), device=dev)
    wide = table is not None or one is not None
    edges = np.r_[0.0, np.geomspace(4.0, max(rmax, 5.0), 25)]     # range bins of the speckle kernel
    shift_b, turn_b = np.zeros((n, len(sides), len(edges) - 1)), np.zeros((n, len(sides), len(edges) - 1))
    power = np.zeros((n, len(sides), keep), np.float32)
    label = np.full((n, len(sides), ns), UNKNOWN, np.uint8)
    shadow = np.zeros((n, len(sides), ns), bool)
    share = np.zeros((n, len(sides), ns, len(CLASSES)), np.float32) if soft_labels else None
    sight = np.full((n, len(sides), ns), np.nan, np.float32) if soft_labels else None
    gx, gy = np.full((n, len(sides), ns), np.nan), np.full((n, len(sides), ns), np.nan)
    first, alt = np.full((n, len(sides)), np.nan), np.empty(n)
    head = np.unwrap(np.radians(track.heading))
    poses, lost = np.empty((6, n)) if move is not None else None, 0
    for k, sg in enumerate(sides):
        carry = torch.zeros(1, ne, device=dev)
        for i in range(0, n, chunk):
            s = slice(i, min(i + chunk, n))
            h, th, ro = (a[s][:, None] for a in att)
            xyz = [v[s][:, None] for v in pos]
            shift = None
            if move is not None:
                h, th, ro, xyz, shift, shift_b[s, k], turn_b[s, k] = _poses(move, track, s, sg, yy, edges, c, dev, ground, xyz, ls)
            elif experimental.overlap_speckle:
                rb, high = _bin_range(edges), (xyz[2] - ground.base(xyz[0], xyz[1]).double()).cpu().numpy()
                turn_b[s, k] = _turn(sg, head[s][:, None], np.radians(track.pitch[s])[:, None], high, rb)
            sh, ch, st, ct, sr, cr = (g(a) for a in (h, th, ro) for g in (torch.sin, torch.cos))
            # lever arm: roll, then pitch, then heading
            right, down = ls * cr - ld * sr, ls * sr + ld * cr
            fwd, down = lf * ct + down * st, -lf * st + down * ct
            px, py = xyz[0] + fwd * sh + right * ch, xyz[1] + fwd * ch - right * sh
            pz = xyz[2] - down
            under = ground.base(px, py).double()
            if bool((pz - under <= 0).any()):
                raise ValueError("the sonar is below the seabed")
            alt[s] = (pz - under)[:, 0].cpu().numpy()
            if move is not None:
                poses[:, s] = pose_row(px, py, pz, h, th, ro)
            m, px0, py0 = len(px), px[:, :1], py[:, :1]
            e_all = torch.zeros(m, ne, device=dev)
            by_class = torch.zeros(len(CLASSES), m, ns, device=dev, dtype=torch.float64)    # far echoes underflow in float32
            sx, sy = torch.zeros(m, ns, device=dev, dtype=torch.float64), torch.zeros(m, ns, device=dev, dtype=torch.float64)
            seen = torch.zeros(m, ns, device=dev)
            nearest = torch.full((m,), float("inf"), device=dev, dtype=torch.float64)
            area = torch.zeros(2, m, ns, device=dev) if soft_labels else None
            for q in range(rays):
                a, z, x_, y_, left = on_ground(ground.base, (pz - under).expand(m, len(yy)), px, py, pz, yy, sg, sh, ch, st, ct,
                                               u[q], math.sin(theta), margin)
                lost += int(left.sum())
                lab = w.label(x_, y_)
                d = 0.1                                           # along-track slope from a second line of ground points
                x2, y2 = x_ + d * sh, y_ + d * ch
                z2 = pz - ground.base(x2, y2).double()
                rise = -(z2 - z) / d                              # of the ground that placed the ray; zu: with the fine relief
                z = z - ground.fine(x_, y_, lab)
                zu = -(z2 - ground.fine(x2, y2, w.label(x2, y2)) - z) / d
                zr, ar = -_along(z, de), _along(a, de)            # on the ray: ground slope outwards, and how far the ray runs ahead
                zy = zr - zu * ar                                 # straight outwards
                r = torch.sqrt(yy**2 + z**2 + a**2)
                stretch = torch.sqrt(1 + zy**2 + zu**2)
                cosi = ((z + yy * zy + a * zu) / r / stretch).clamp(0, 1)
                look = torch.atan2(yy.expand_as(z), z)
                visible = (look >= torch.cummax(look, 1).values - 1e-9) & (z > 0)
                down_deg = torch.rad2deg(torch.atan2(z * ct + a * st, yy.expand_as(z)) - sg * ro)
                if not wide:
                    pattern = torch.tensor(ins.beam.horizontal_power(float(u[q]) * math.sin(theta), lam), device=dev)
                    width = 2 / rays * ray_width(u[q], r * math.sin(theta), st, ct, a, z, r, rise, math.sin(theta))
                else:
                    v = (torch.searchsorted(nodes_t, torch.log(r).contiguous()) - 1).clamp(0, len(nodes_t) - 2)
                    t = ((torch.log(r) - nodes_t[v]) / (nodes_t[v + 1] - nodes_t[v])).clamp(0, 1)
                    span = r * math.sin(theta) + margin
                    if one is None:
                        pattern = table[v, q] * (1 - t) + table[v + 1, q] * t
                    else:                                         # transmitted and received with different poses
                        o = shift / 2 / span
                        pattern = _look_up(one, v, t, u[q] + o) * _look_up(one, v, t, u[q] - o)
                    width = 2 / rays * ray_width(u[q], span, st, ct, a, z, r, rise, math.sin(theta))
                loss = -40 * torch.log10(r) - 2 * alpha * r + ins.beam.vertical_db(down_deg)
                level = ground.mean_power(x_, y_, lab, numerics.sub, width, de, sh, ch, sg)
                e = (level * cosi**scene.scattering.exponent * stretch * de * width * pattern
                     * 10 ** (loss / 10) * visible)
                for cell, part in patch_shares(r / de, (yy - z * zr + a * ar).abs() / r, visible | (z > 0) if soft_labels else visible):
                    ok = (cell < ne) & (part > 0)
                    e_all.scatter_add_(1, cell.clamp(max=ne - 1), (e * part * ok).float())
                    out = cell // sub
                    ok = ok & (out < ns)
                    out, ep = out.clamp(max=ns - 1), e * part * ok
                    for ci, cv in enumerate(CLASSES):
                        by_class[ci].scatter_add_(1, out, ep * (lab == cv))
                    sx.scatter_add_(1, out, ep * (x_ - px0))
                    sy.scatter_add_(1, out, ep * (y_ - py0))
                    seen.scatter_add_(1, out, (visible & ok).float())
                    if soft_labels:
                        g = (stretch * width).float() * part * ok * (z > 0)
                        area[0].scatter_add_(1, out, g)
                        area[1].scatter_add_(1, out, g * (visible & (cosi > 0)))
                nearest = torch.minimum(nearest, torch.where(visible, r, torch.full_like(r, float("inf"))).min(1).values)
            first[s, k] = nearest.cpu().numpy()
            tot = by_class.sum(0)
            lit = (seen > 0) & (tot > 0)
            cells = (torch.arange(ns, device=dev) + 0.5) * dr
            water = ~lit & (cells[None] < nearest[:, None])      # before the first return
            best = torch.tensor(CLASSES, device=dev, dtype=torch.uint8)[by_class.argmax(0)]
            label[s, k] = torch.where(lit, best, torch.full_like(best, UNKNOWN)).cpu().numpy()
            shadow[s, k] = (~lit & ~water).cpu().numpy()
            if soft_labels:
                share[s, k] = torch.where(lit, by_class / tot.clamp(min=1e-300), torch.zeros_like(tot)).permute(1, 2, 0).cpu().numpy()
                sight[s, k] = torch.where(area[0] > 0, area[1] / area[0], torch.full_like(tot, float("nan"))).cpu().numpy()
            nan = torch.full_like(sx, float("nan"))
            gx[s, k] = torch.where(lit, sx / tot + px0, nan).cpu().numpy()
            gy[s, k] = torch.where(lit, sy / tot + py0, nan).cpu().numpy()
            if fold:
                before = torch.cat([carry, e_all[:-1]])
                carry = e_all[-1:].clone()
                for j in range(m):
                    if np.isfinite(step[i + j]):
                        o = int(round(step[i + j] / de))
                        tail = before[j, o:o + keep]
                        e_all[j, :len(tail)] += tail
            power[s, k] = e_all[:, :keep].cpu().numpy()
    parts = dict(label=label, shadow=shadow, x=gx, y=gy, first_return=first, altitude=alt, class_share=share, visible_share=sight)
    warn_outside(w, gx, gy)
    warn_lost(lost, n * len(sides) * rays * len(yy))
    speckle = None
    if experimental.overlap_speckle:
        along = phase_centres(track, move, edges, c)
        step_m = aperture.Speckle.step_for(length, lam, turn_range(track, move, edges, c, length))
        speckle = lambda k, look: aperture.Speckle(along, edges, shift_b[:, k], turn_b[:, k], lam, length, experimental.taper,
                                                   [seed, 7, k, look], step_m)
    im = _receive(scene, ins, track, seed, power, parts, experimental, c, dt, sub, alpha, lam, sides,
                  float(ground.power[SEDIMENT]), numerics, speckle, edges, normalize)
    im.meta["numerics"] = (numerics.rays, numerics.sub)
    im.meta["sonar_pose"] = poses
    return im


RAY_M, RAY_STEPS = 2e-4, 16


def on_ground(height, start, px, py, pz, yy, sg, sh, ch, st, ct, u, slope, margin):
    """Where the cone of one ray direction meets the ground at every distance yy to the side: a, the distance ahead, z, the depth below
    the sonar, and the position. Solves a = (z(a) sin pitch + offset(a)) / cos pitch by secant steps, every patch by itself until it
    is right to RAY_M, so the result does not depend on what else is computed with it. left: patches where that did not work, as
    at cliffs; they stay on the ground, a little off their direction."""
    a, z, busy, old = torch.zeros_like(start), start, None, None
    goal = lambda: (z * st + u * (torch.sqrt(yy**2 + z**2 + a**2) * slope + margin)) / ct
    place = lambda: (px + a * sh + sg * yy * ch, py + a * ch - sg * yy * sh)
    a = goal()
    x, y = place()
    z = pz - height(x, y).double()
    for _ in range(RAY_STEPS):
        g = goal()
        gap = g - a
        busy = gap.abs() > RAY_M
        if not bool(busy.any()):
            break
        q = torch.zeros_like(a)
        if old is not None:
            da = a - old[0]
            q = torch.where(da.abs() > 1e-9, (g - old[1]) / torch.where(da.abs() > 1e-9, da, torch.ones_like(da)), q).clamp(-4.0, 0.75)
        old = a, g
        a = torch.where(busy, a + gap / (1 - q), a)
        x, y = place()
        z = pz - height(x, y).double()
    return a, z, x, y, busy


def pose_row(px, py, pz, h, th, ro):
    """x, y, z and heading, pitch, roll (degrees) of the sonar when the echo from straight below is half way."""
    return np.stack([v[:, 0].cpu().numpy() for v in (px, py, pz, *(torch.rad2deg(q) for q in (h, th, ro)))])


def warn_lost(lost, total):
    if lost > 0.01 * total:
        warnings.warn(f"{100 * lost / total:.0f} % of the ray directions found no single point on the ground: the sonar is pitched so far, or "
                      "the ground so steep, that levels there are not reliable", stacklevel=3)


def _poses(move, track, s, sg, yy, edges, c, dev, ground, xyz, starboard=0.0):
    """Pose halfway between transmission and reception for every ground distance, and how far the footprint moves meanwhile."""
    under = ground.base(xyz[0], xyz[1]).double()
    high = (xyz[2] - under)[:, 0].cpu().numpy()[:, None]
    t0, dist = track.t[s][:, None], yy.cpu().numpy()[None]
    head = np.unwrap(np.radians(track.heading))
    slow = dict(yaw=head, pitch=np.radians(track.pitch), roll=np.radians(track.roll))
    use = dict(yaw=True, pitch=move.slow_pitch, roll=move.slow_roll)

    def angle(name, t):
        v = slow[name][s][:, None] + 0 * t if not use[name] else _at(t, track.t, slow[name])
        return v + move.fast(name, t)

    def place(t):
        return [_at(t, track.t, v) if move.advance else v[s][:, None] + 0 * t for v in (track.x, track.y, track.z)]

    def moved(d):                                                 # footprint after reception minus at transmission, forward
        r = np.hypot(d, high)
        t = t0 + 2 * r / c
        h0, h1 = angle("yaw", t0 + 0 * t), angle("yaw", t)
        (x0, y0, _), (x1, y1, _) = place(t0 + 0 * t), place(t)
        return (x1 - x0) * np.sin(h0) + (y1 - y0) * np.cos(h0) - (sg * d + starboard) * (h1 - h0) \
            + high * (angle("pitch", t) - angle("pitch", t0 + 0 * t))

    mid = t0 + np.hypot(dist, high) / c
    put = lambda v: torch.tensor(v, device=dev, dtype=torch.float64)
    pose = [put(angle(a, mid)) for a in ("yaw", "pitch", "roll")]
    rb = _bin_range(edges)
    db = np.sqrt(np.maximum(rb**2 - high**2, 0))
    tb = t0 + rb / c
    turn = _turn(sg, angle("yaw", tb), angle("pitch", tb), high, rb)
    return *pose, [put(v) for v in place(mid)], put(moved(dist)), moved(db), turn


def _bin_range(edges):
    """Middle of the range bins of the speckle kernel, as a row."""
    return np.sqrt(np.maximum(edges[:-1], 0.3) * edges[1:])[None]


def _turn(sg, yaw, pitch, high, rb):
    """Direction of the beam along the track at range rb on even ground. Only differences between pings matter for the speckle."""
    return -sg * yaw * np.sqrt(np.maximum(rb**2 - high**2, 0)) / rb + pitch * np.minimum(high / rb, 1)


def phase_centres(track, move, edges, c, first=0.0):
    """Distance along the track, pings x range bins, of the point half way between transmission and reception. first: of ping 0."""
    along = first + np.r_[0.0, np.cumsum(np.hypot(np.diff(track.x), np.diff(track.y)))]
    rb = _bin_range(edges)
    if move is None or not move.advance:
        return along[:, None] + 0 * rb
    return _at(track.t[:, None] + rb / c, track.t, along)


def turn_range(track, move, edges, c, length):
    """Largest turn (rad) between two pings that can share scatterers, an upper limit: heading and pitch changes are added up."""
    along = np.r_[0.0, np.cumsum(np.hypot(np.diff(track.x), np.diff(track.y)))]
    start = np.r_[0, np.flatnonzero(np.diff(np.floor(along / length))) + 1]
    t = track.t[:, None] + (0 if move is None else _bin_range(edges) / c)
    total = 0.0
    for name, v in (("yaw", np.unwrap(np.radians(track.heading))), ("pitch", np.radians(track.pitch))):
        v = v[:, None] + 0 * t if move is None else _at(t, track.t, v) + move.fast(name, t)
        low, high = np.minimum.reduceat(v.min(1), start), np.maximum.reduceat(v.max(1), start)
        if len(start) > 1:                                        # pings nearer than the antenna length: same or next stretch
            low, high = np.minimum(low[:-1], low[1:]), np.maximum(high[:-1], high[1:])
        total = total + float((high - low).max())
    return total


def _along(v, de):
    """Derivative along the last axis, steps of de."""
    g = torch.empty_like(v)
    g[..., 1:-1] = (v[..., 2:] - v[..., :-2]) / (2 * de)
    g[..., 0], g[..., -1] = g[..., 1], g[..., -2]
    return g


def _reference_power(ins, scene, c, lam, r, cell_m, sand, u, ideal=False):
    """Echo power per range cell of a flat sand bottom seen at 45 degrees from range r, beam axis on the bottom.
    ideal: ground without angle dependence and water without absorption."""
    sin_t = min(1.0, lam / ins.beam.aperture(lam))
    width = np.mean(ins.beam.horizontal_power(u * sin_t, lam)) * 2 * sin_t * r
    if ins.beam.has_near_field(lam):
        length = ins.beam.aperture(lam)
        half = r * sin_t + 0.75 * length
        width = np.mean(_two_way(lam, (r,), (half,), len(u), length, "uniform")) * 2 * half
    a = 0.0 if ideal else scene.water.absorption(ins.waveform.center_hz / 1e3)
    return sand * 0.5 ** (0.0 if ideal else scene.scattering.exponent / 2) * width * cell_m * 2**0.5 * r**-4.0 * 10 ** (-2 * a * r / 10)


def _noise_power(ins, scene, c, lam, cell_m, sand, u):
    """Noise power in one signal sample. Reference "fixed": default sand level, sand slope, Lambert exponent and water."""
    q = ins.receiver
    if q.snr_db is None:
        return 0.0
    if q.snr_reference == "fixed":
        scene = SimpleNamespace(water=Water(), scattering=Scattering())
        lift = 10 * math.log10(min(max(ins.waveform.center_hz / 1e3, 100.0), 445.0) / 445.0) * Seabed().frequency_slope[0]
        sand = 10 ** ((dict(scene.scattering.level_db)[SEDIMENT] + lift) / 10)
    return _reference_power(ins, scene, c, lam, q.snr_range_m, cell_m, sand, u) * 10 ** (-q.snr_db / 10)


def _receive(scene, ins, track, seed, power, parts, exp, c, dt, sub, alpha, lam, sides, sand=1.0, numerics=Numerics(),
             speckle=None, edges=None, normalize=True):
    n, ns = power.shape[0], power.shape[2] // sub
    ov, rng = signal_samples(sub, ins.waveform), np.random.default_rng(seed)
    fs = ov / dt
    delay, p = ins.waveform.response(fs)
    h = ins.waveform.receive_filter(fs)
    h = h / np.sqrt((abs(h) ** 2).sum())
    pad = len(p)
    m = 1 << int(math.ceil(math.log2(ns * ov + 2 * pad)))
    spec, noise_spec = np.fft.fft(p, m), np.fft.fft(h, m)
    lead = int(round(-delay[0] * fs))
    first, spec = output_grid(ov, ins.waveform, spec)             # output samples sit in the middle of their cell
    fine = np.arange(ns * ov) * sub // ov                         # energy cell of each signal sample
    share = sub / ov
    sigma2 = _noise_power(ins, scene, c, lam, c * dt / 2 / ov, sand, numerics.u())
    r = (np.arange(ns) + 0.5) * c * dt / 2
    tvg = {"none": 0 * r, "spreading": 40 * np.log10(r), "full": 40 * np.log10(r) + 2 * alpha * r}[ins.receiver.tvg] + ins.receiver.gain_slope_db_m * r
    amp = np.empty((n, len(sides), ns), np.float64)
    normal = lambda shape: (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / 2**0.5
    gain = np.zeros((n, len(sides)))
    if exp.ping_gain_db is not None:
        both, opposite = exp.ping_gain_db
        gain = both * rng.standard_normal((n, 1)) + opposite * rng.standard_normal((n, 1)) * np.array(sides)[None]
    noise_rng = np.random.default_rng([seed, 11])                 # own stream: the noise level does not change the speckle
    white = lambda shape: (noise_rng.standard_normal(shape) + 1j * noise_rng.standard_normal(shape)) / 2**0.5
    clean = np.empty(amp.shape, np.float32)                       # power before noise and gain
    if speckle is not None:
        bins = np.searchsorted(edges, (np.arange(ns * ov) + 0.5) * c * dt / 2 / ov, side="right") - 1
        bins = np.minimum(bins, len(edges) - 2)
        shared = [[speckle(k, a).draw(bins) for a in range(ins.receiver.looks)] for k in range(len(sides))]
    for i in range(0, n, 64):
        s = slice(i, min(i + 64, n))
        for k in range(len(sides)):
            v = np.sqrt(np.maximum(power[s, k][:, fine], 0) * share)
            total, quiet = 0.0, 0.0
            for look in range(ins.receiver.looks):
                grain = normal(v.shape) if speckle is None else next(shared[k][look])[1]
                x = np.fft.ifft(np.fft.fft(v * grain, m, axis=1) * spec, axis=1)
                x = np.roll(x, -lead, axis=1)[:, first:first + ns * ov:ov]
                quiet = quiet + abs(x) ** 2
                if sigma2:
                    q = np.fft.ifft(np.fft.fft(white((len(v), ns * ov + pad)), m, axis=1) * noise_spec, axis=1)
                    x = x + math.sqrt(sigma2) * q[:, pad:pad + ns * ov:ov]
                total = total + abs(x) ** 2
            clean[s, k] = quiet / ins.receiver.looks
            amp[s, k] = np.sqrt(total / ins.receiver.looks) * 10 ** ((tvg + gain[s, k][:, None]) / 20)
    if normalize:
        scale = np.sqrt(np.mean(amp**2)) or 1.0                   # arbitrary reference; relative levels are kept
    else:
        r0 = ins.receiver.snr_range_m
        scale = math.sqrt(_reference_power(ins, scene, c, lam, r0, c * dt / 2 / ov, 1.0, numerics.u(), ideal=True))
        scale *= 1.0 if ins.receiver.tvg == "none" else r0**2
    amp = amp / scale
    mean = power.reshape(n, len(sides), ns, sub).sum(-1)
    meta = dict(instrument=ins.name, lever_m=tuple(ins.lever_m), assumptions=ins.assumptions, experimental=exp.used(), sound_speed=c,
                noise_power=sigma2, signal_samples=ov, clean_power=clean, tvg_db=tvg,
                sample_m=c * dt / 2, frequency_khz=ins.waveform.center_hz / 1e3, seed=seed, normalized=bool(normalize), scale=float(scale))
    return Image(ins.recording.store(amp, fixed=not normalize), slant_range=r, expected_power=mean, meta=meta, **parts)

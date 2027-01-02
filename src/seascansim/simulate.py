"""World, trajectory and the public simulate() call."""
import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from . import surface
from .config import MIXED, MUD, ROCK, SEDIMENT, UNKNOWN, Seabed, Sonar
from .motion import LineMotion, Motion
from .render import NX, M, echo_ratio, receive, snr_curve
from .water import Water

CHUNK, MARGIN = 512, 8  # pings rendered together; extra pings on each side so that chunks join smoothly


def check_classes(classes):
    odd = set(np.unique(classes).tolist()) - {SEDIMENT, MIXED, ROCK, MUD, UNKNOWN}
    if odd:
        raise ValueError(f"unknown class codes: {sorted(odd)[:10]}")


@dataclass
class World:
    """North-up rasters. depth: seabed elevation in m, positive upwards; classes: see config; (x0, y1): top-left corner.

    objects: height (m) of rocks, wrecks or walls on top of depth, 0 elsewhere. The physics and fast engines smooth depth to make
    room for random relief; objects keep their exact shape. with_objects() splits a map that already contains them.
    """
    depth: np.ndarray
    classes: np.ndarray
    cell_m: float = 1.0
    x0: float = 0.0
    y1: float = 0.0
    objects: np.ndarray | None = None

    def __post_init__(self):
        self.depth, self.classes = np.asarray(self.depth), np.asarray(self.classes)
        self.objects = None if self.objects is None else np.asarray(self.objects)
        if self.objects is not None and (self.objects.shape != self.depth.shape or not np.isfinite(self.objects).all()):
            raise ValueError("objects must have the shape of depth and finite heights")
        if self.depth.shape != self.classes.shape:
            raise ValueError("depth and classes must have the same shape")
        if not (np.isfinite(self.cell_m) and self.cell_m > 0):
            raise ValueError("cell_m must be positive")
        if not (np.isfinite(self.x0) and np.isfinite(self.y1)):
            raise ValueError("x0 and y1 must be finite")
        if self.depth.ndim != 2 or min(self.depth.shape) < 2:
            raise ValueError("world must be at least 2 x 2 cells")
        if not np.isfinite(self.depth).all():
            raise ValueError("depth contains NaN or infinite cells; fill gaps before simulating")
        check_classes(self.classes)

    def with_objects(self, mask):
        """Split the map: the ground under mask is filled in from its surroundings, the rest of the height goes to objects.
        mask: True where the map shows an object. Include its whole foot, otherwise the remainder is smoothed."""
        mask = np.asarray(mask, bool)
        if mask.shape != self.depth.shape or mask.all():
            raise ValueError("mask must have the shape of depth and leave some ground")
        if self.objects is not None:
            raise ValueError("this world already has objects")
        z = np.where(mask, 0.0, self.depth).astype(np.float64)
        near = lambda a: sum(np.pad(a, 1)[1 + i:1 + i + a.shape[0], 1 + j:1 + j + a.shape[1]] for i, j in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        known = ~mask
        while not known.all():                                    # inwards, one ring of cells at a time
            n = near(known.astype(float))
            ring = ~known & (n > 0)
            z[ring] = near(np.where(known, z, 0.0))[ring] / n[ring]
            known |= ring
        n = near(np.ones_like(z))
        for _ in range(300):                                      # towards the smoothest surface through the edge
            z = np.where(mask, near(z) / n, z)
        ground = np.where(mask, z, self.depth).astype(np.float32)
        return replace(self, depth=ground, objects=np.where(mask, self.depth - ground, 0).astype(np.float32))

    def height(self, x, y):
        z = torch.as_tensor(self.depth, dtype=torch.float32, device=x.device)
        c, r = (x - self.x0) / self.cell_m - 0.5, (self.y1 - y) / self.cell_m - 0.5
        i = torch.floor(r).long().clamp(0, z.shape[0] - 2)
        j = torch.floor(c).long().clamp(0, z.shape[1] - 2)
        u, t = (r - i).clamp(0, 1).float(), (c - j).clamp(0, 1).float()
        return (z[i, j] * (1 - t) + z[i, j + 1] * t) * (1 - u) + (z[i + 1, j] * (1 - t) + z[i + 1, j + 1] * t) * u

    def rock_roughness(self):
        """Local roughness amplitude (1 = 0 dB reference spectrum) from the 13-33 m waves of the depth map (difference of Gaussians, widths 3 and 6 m)."""
        z = torch.as_tensor(self.depth, dtype=torch.float32)
        z = z - z.mean()
        one = torch.ones_like(z)

        def smooth(a, sigma):
            s = sigma / self.cell_m
            n = int(4 * s + 0.5)
            k = torch.exp(-0.5 * (torch.arange(-n, n + 1) / s) ** 2)
            k = (k / k.sum())[None, None]
            a = torch.nn.functional.conv2d(a[None, None], k[..., None], padding=(n, 0))
            return torch.nn.functional.conv2d(a, k[:, :, None], padding=(0, n))[0, 0]

        band = smooth(z, 3.0) / smooth(one, 3.0) - smooth(z, 6.0) / smooth(one, 6.0)
        w = max(3, int(round(13 / self.cell_m)) // 2 * 2 + 1)
        ms = torch.nn.functional.avg_pool2d((band**2)[None, None], w, 1, w // 2, count_include_pad=False)[0, 0]
        amp = torch.sqrt(ms) / 1.047
        return torch.where(smooth(one, 6.0) > 0.95, amp, torch.full_like(amp, float("nan")))   # edges are biased

    def nearest(self, a, x, y):
        r = torch.floor((self.y1 - y) / self.cell_m).long().clamp(0, a.shape[0] - 1)
        return a[r, torch.floor((x - self.x0) / self.cell_m).long().clamp(0, a.shape[1] - 1)]

    def label(self, x, y):
        a = torch.as_tensor(self.classes, dtype=torch.uint8, device=x.device)
        r, c = torch.floor((self.y1 - y) / self.cell_m).long(), torch.floor((x - self.x0) / self.cell_m).long()
        ok = (r >= 0) & (c >= 0) & (r < a.shape[0]) & (c < a.shape[1])
        lab = a[r.clamp(0, a.shape[0] - 1), c.clamp(0, a.shape[1] - 1)]
        return torch.where(ok, lab, torch.full_like(lab, UNKNOWN))


@dataclass
class Record:
    """db, x, y, label: pings x 2 x samples (side 0 = port, 1 = starboard; near to far)."""
    db: np.ndarray
    label: np.ndarray
    x: np.ndarray
    y: np.ndarray
    slant_range: np.ndarray
    altitude: np.ndarray


def _ping_gain(rng, n, sonar):
    """Ping-to-ping level changes in dB, pings x 2 x samples."""
    frac = (np.arange(sonar.samples) + 0.5) / sonar.samples
    out = np.zeros((n, 2, sonar.samples), np.float32)
    for size, (slow, length), sign in ((sonar.gain_common_db, sonar.gain_common_memory, (1, 1)),
                                       (sonar.gain_opposite_db, sonar.gain_opposite_memory, (1, -1))):
        size = np.atleast_1d(np.asarray(size, float))
        a, e = math.exp(-1 / length), rng.standard_normal(n + 500)
        drift = np.empty(n + 500)
        drift[0] = e[0]
        for i in range(1, n + 500):
            drift[i] = a * drift[i - 1] + math.sqrt(1 - a * a) * e[i]
        g = math.sqrt(slow) * drift[500:] + math.sqrt(1 - slow) * rng.standard_normal(n)
        prof = np.interp(frac, (np.arange(len(size)) + 0.5) / len(size), size)
        out += (g[:, None, None] * np.array(sign)[None, :, None] * prof[None, None]).astype(np.float32)
    return out


def simulate(world: World, x, y, altitude, heading_deg, sonar: Sonar = Sonar(), seabed: Seabed = Seabed(),
             water: Water = Water(), seed: int = 0, terrain_seed: int = 0, device: str | None = None,
             motion: Motion | None = None) -> Record:
    """Simulate one survey line. heading_deg: clockwise from north. altitude: above the bottom, m.

    Ground outside the world is a flat extension of its edge and is labelled UNKNOWN.

    terrain_seed fixes the fine relief of the seabed: keep it to revisit the same place. seed changes speckle,
    noise and ping gain, which differ between passes.

    motion: vehicle motion inside and between pings, see Motion. None: every ping is sent and received at one place,
    with the fixed beam width of Sonar. With motion, x and y are positions of the sonar at transmission.
    """
    x, y, altitude, heading = (np.array(v, float) for v in (x, y, altitude, heading_deg))
    n = len(x)
    if not (n == len(y) == len(altitude) == len(heading)):
        raise ValueError("x, y, altitude and heading_deg must have the same length")
    if n < 4:
        raise ValueError("at least 4 pings are needed")
    if not all(np.isfinite(v).all() for v in (x, y, altitude, heading)):
        raise ValueError("trajectory contains NaN or infinite values")
    if altitude.min() <= 0 or altitude.max() >= sonar.max_range_m:
        raise ValueError("altitude must be positive and below the maximum range")
    if world.objects is not None:
        raise ValueError("objects need the physics or the fast engine")
    rows, cols = world.depth.shape
    if (x.min() < world.x0 or x.max() > world.x0 + cols * world.cell_m
            or y.max() > world.y1 or y.min() < world.y1 - rows * world.cell_m):
        raise ValueError("the track leaves the world")
    if seabed.rock_strength_spread_db:
        raise ValueError("rock_strength_spread_db is not available in legacy_v4: use the physics or the fast engine")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gen, rng = torch.Generator(dev).manual_seed(seed), np.random.default_rng(seed)
    terrain = surface.Terrain(seabed, terrain_seed, dev)
    spacing = float(np.clip(np.median(np.hypot(np.diff(x), np.diff(y))), 0.1, 1.0))
    snr = snr_curve(sonar, water, dev)
    rough = None
    if seabed.rock_strength_from_depth and world.cell_m <= 1.5:
        rough = world.rock_roughness().to(dev)
    scale = (sonar.reference_khz / sonar.frequency_khz) * (water.sound_speed() / sonar.reference_water.sound_speed())
    lift = 10 * math.log10(min(max(sonar.frequency_khz, 100.0), 445.0) / min(max(sonar.reference_khz, 100.0), 445.0))
    class_db = tuple(lift * v for v in seabed.frequency_slope)
    beam = (sonar.beam_deg * scale, sonar.beam_floor_m)
    ground = (torch.arange(int(sonar.max_range_m / 0.5), device=dev) + 0.5) * 0.5
    lm, margin, speckle = None, MARGIN, {}
    if motion is not None:
        lm = LineMotion(motion, altitude, spacing, sonar, water.sound_speed(), NX)
        margin = max(MARGIN, lm.margin)
        if not motion.keep_fitted_opposite_gain:
            sonar = replace(sonar, gain_opposite_db=0.0)
    out = np.empty((n, 2, sonar.samples), np.float32)
    starts = list(range(0, n, CHUNK))
    if len(starts) > 1 and n - starts[-1] < 4:
        starts.pop()
    for k, i in enumerate(starts):
        j = starts[k + 1] if k + 1 < len(starts) else n
        lo, hi = max(0, i - margin), min(n, j + margin)
        t = lambda v: torch.tensor(v[lo:hi], device=dev, dtype=torch.float64)
        px, py, al = t(x), t(y), t(altitude).float()
        ux, uy = torch.sin(torch.deg2rad(t(heading))), torch.cos(torch.deg2rad(t(heading)))
        nadir = world.height(px, py)
        for side, sg in ((0, -1.0), (1, 1.0)):              # port is to the left of the heading
            gx = px[:, None] + sg * uy[:, None] * ground
            gy = py[:, None] - sg * ux[:, None] * ground
            q, rock = echo_ratio(gen, world.label(gx, gy), al, sonar.max_range_m, spacing, seabed, beam,
                                 depth=world.height(gx, gy), nadir=nadir, terrain=terrain,
                                 strength_map=None if rough is None else world.nearest(rough, gx, gy),
                                 track=(px, py, sg * uy, -sg * ux),
                                 class_db=class_db,
                                 combine=None if lm is None else lm.combiner(int(sg), lo, hi, dev))
            if rock is not None and seabed.rock_gamma_shape:
                shape = torch.full_like(q, float(seabed.rock_gamma_shape))
                heavy = torch._standard_gamma(shape, generator=gen) / shape
                q = q * (1 - rock + rock * heavy)
            q = q[i - lo:j - lo]
            memory = None
            if lm is not None and motion.correlated_speckle:
                if side not in speckle:
                    speckle[side] = [lm.speckle_memory(int(sg), sonar.samples * M), None]
                memory = torch.tensor(speckle[side][0][i:j], device=dev)
            db, last = receive(gen, q, snr, sonar, seabed, spacing, memory, speckle[side][1] if side in speckle else None)
            if side in speckle:
                speckle[side][1] = last
            out[i:j, side] = db.cpu().numpy()
    out += _ping_gain(rng, n, sonar)
    r = (np.arange(sonar.samples) + 0.5) * sonar.max_range_m / sonar.samples
    g = np.sqrt(np.maximum(r[None] ** 2 - altitude[:, None] ** 2, 0))
    hd = np.radians(heading)
    gx = np.stack([x[:, None] + s * np.cos(hd)[:, None] * g for s in (-1, 1)], 1)
    gy = np.stack([y[:, None] - s * np.sin(hd)[:, None] * g for s in (-1, 1)], 1)
    if lm is not None:                                       # echo centre between transmission and reception
        shift = np.stack([lm.centre(s, r) for s in (-1, 1)], 1)
        gx, gy = gx + shift * np.sin(hd)[:, None, None], gy + shift * np.cos(hd)[:, None, None]
    lab = world.label(torch.tensor(gx), torch.tensor(gy)).numpy().copy()
    lab[np.broadcast_to((r[None] <= altitude[:, None])[:, None], lab.shape)] = UNKNOWN   # water column
    return Record(out, lab, gx, gy, r, altitude)


def normalise(db, slant_range, altitude=None):
    """Remove the median of every 1 m range slice, per side. Water-column samples become NaN."""
    v = np.array(db, np.float32)
    if altitude is not None:
        v[np.broadcast_to((slant_range[None] < np.asarray(altitude)[:, None])[:, None], v.shape)] = np.nan
    for side in range(v.shape[1]):
        for k in range(int(math.ceil(slant_range[-1]))):
            c = (slant_range >= k) & (slant_range < k + 1)
            s = v[:, side][:, c]
            if np.isfinite(s).any():
                v[:, side][:, c] = s - np.nanmedian(s)
    return v

"""Synthetic seabed for examples and tests. No survey data."""
import numpy as np

from .config import MIXED, MUD, ROCK, SEDIMENT
from .simulate import World


def _smooth_noise(rng, n, scale):
    f = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]
    k2 = f[0] ** 2 + f[1] ** 2
    z = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * np.exp(-2 * (np.pi * scale) ** 2 * k2), s=(n, n))
    return z / z.std()


def demo_world(size=300, seed=0):
    """size x size m, 1 m cells: gentle sand slope, a mud basin, a rock outcrop and a mixed fringe."""
    rng = np.random.default_rng(seed)
    a, b = _smooth_noise(rng, size, 25), _smooth_noise(rng, size, 30)
    relief = np.clip(a - 0.8, 0, None)
    depth = -30 + 0.5 * _smooth_noise(rng, size, 40) + 1.5 * relief
    depth += 0.25 * _smooth_noise(rng, size, 2.0) * np.clip((a - 0.7) / 0.2, 0, 1)      # broken rock
    cls = np.full((size, size), SEDIMENT, np.uint8)
    cls[b < -1.0] = MUD
    cls[a > 0.6] = MIXED
    cls[a > 0.8] = ROCK
    return World(depth.astype(np.float32), cls, 1.0, 0.0, float(size))


def demo_track(world, pings=400, spacing=0.3, altitude=10.0):
    """Straight northbound line through the middle of the world."""
    h, w = np.array(world.depth.shape) * world.cell_m
    y = world.y1 - h / 2 + (np.arange(pings) - pings / 2) * spacing
    return np.full(pings, world.x0 + w / 2), y, np.full(pings, altitude), np.zeros(pings)

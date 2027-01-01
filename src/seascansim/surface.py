"""Random seabed relief as band-limited Gaussian height fields."""
import math

import torch

DTM_SIGMA_M = 2.5       # smoothing of the input depth map; random relief fills in what it removes
SEDIMENT_CUTOFF = 5.0   # cycles/m, fixed physical band so that slopes do not depend on the grid
_NORM = {}


def _field(gen, spectrum, nx, ny, dx, dy, dev):
    u = torch.fft.fftfreq(nx, dx, device=dev)[:, None]
    w = torch.fft.rfftfreq(ny, dy, device=dev)[None]
    s = spectrum(u * u + w * w)
    s[0, 0] = 0
    noise = torch.randn(nx, ny, device=dev, generator=gen)
    return torch.fft.irfft2(torch.fft.rfft2(noise) * torch.sqrt(s / (dx * dy)), s=(nx, ny))


def _complement(k2):
    return (1 - torch.exp(-4 * math.pi**2 * DTM_SIGMA_M**2 * k2)).clamp(min=0)


def resolved_part(tile, tile_cell_m, map_cell_m):
    """The part of a relief tile that a depth map with this cell already shows; tile minus this part is what the map cannot show.

    A map read by linear interpolation passes T = sinc^2(u c) sinc^2(v c) of a wave. What is left over has the power 1 - T^2."""
    u = torch.fft.fftfreq(tile.shape[0], tile_cell_m, device=tile.device)[:, None]
    v = torch.fft.rfftfreq(tile.shape[1], tile_cell_m, device=tile.device)[None]
    t2 = (torch.sinc(u * map_cell_m) * torch.sinc(v * map_cell_m)) ** 4
    return torch.fft.irfft2(torch.fft.rfft2(tile) * (1 - torch.sqrt((1 - t2).clamp(min=0))), s=tile.shape)


def rock_relief(gen, strength_db, outer_m, use_dtm, nx, ny, dx, dy, dev):
    def spec(k2):
        s = 6.083e-3 * 10 ** (strength_db / 10) * (k2 + 1 / outer_m**2) ** (-4.36 / 2)
        return s * _complement(k2) if use_dtm else s
    return _field(gen, spec, nx, ny, dx, dy, dev)


def _sediment_spectrum(k2):
    return (k2 + 1 / 16.0**2) ** (-3.25 / 2) * torch.exp(-((k2 / SEDIMENT_CUTOFF**2) ** 4)) * _complement(k2)


def sediment_relief(gen, slope_deg, nx, ny, dx, dy, dev):
    """Relief whose rms slope along one axis equals slope_deg inside the fixed band."""
    if dev not in _NORM:
        u = torch.linspace(-8, 8, 3201, device=dev, dtype=torch.float64)
        k2 = u[:, None] ** 2 + u[None] ** 2
        _NORM[dev] = float(((2 * math.pi * u[None]) ** 2 * _sediment_spectrum(k2)).sum() * (u[1] - u[0]) ** 2)
    amp = math.tan(math.radians(slope_deg)) ** 2 / _NORM[dev]
    return _field(gen, lambda k2: _sediment_spectrum(k2) * amp, nx, ny, dx, dy, dev)


def patch_field(gen, size_m, nx, ny, dx, dy, dev):
    return _field(gen, lambda k2: torch.sqrt(k2 + 1 / (4 * size_m) ** 2) ** -3.0, nx, ny, dx, dy, dev)


def strength_field(gen, patch_m, nx, ny, dx, dy, dev):
    """Unit-variance field with correlation exp(-(distance / patch_m)^2): no fine detail, so it adds no slopes of its own."""
    f = _field(gen, lambda k2: torch.exp(-k2 * (math.pi * patch_m) ** 2), nx, ny, dx, dy, dev)
    return f / f.std()


def texture(gen, sigma_db, range_m, along_m, max_range_m, pings, spacing_m, dev, ny=2048):
    """Correlated dB texture (exponential covariance), zero mean in dB."""
    a = torch.arange(pings, device=dev)
    b = torch.arange(ny, device=dev)
    a = torch.minimum(a, pings - a) * spacing_m
    b = torch.minimum(b, ny - b) * (max_range_m / ny)
    cov = torch.exp(-torch.sqrt((a[:, None] / along_m) ** 2 + (b[None] / range_m) ** 2))
    s = torch.fft.rfft2(cov).real.clamp(min=0)
    noise = torch.randn(pings, ny, device=dev, generator=gen)
    t = torch.fft.irfft2(torch.fft.rfft2(noise) * torch.sqrt(s), s=(pings, ny))
    return t / t.std() * sigma_db


class Terrain:
    """Fine relief fixed to the ground: height looked up by world position.

    Two passes over one place see the same bumps. Heights come from one periodic tile per field, but every 150 m
    block of ground reads it at its own random offset and neighbouring blocks are blended with weights whose
    squares add to one. The variance stays constant and the tile period does not appear on the ground.
    Tiles are built on the CPU: a seed gives the same terrain on every device.
    """
    TILE_N, TILE_CELL, BLOCK_M = 4096, 0.05, 150.0

    def __init__(self, seabed, seed, dev, use_dtm=True):
        n, c, cpu = self.TILE_N, self.TILE_CELL, torch.device("cpu")
        seeds = torch.randint(2**31, (4,), generator=torch.Generator().manual_seed(seed)).tolist()
        g = lambda k: torch.Generator().manual_seed(seeds[k])
        self.salt = seeds[3]
        self.rock = rock_relief(g(0), 0.0, seabed.rock_outer_scale_m, use_dtm, n, n, c, c, cpu).to(dev)
        self.sediment = None
        if seabed.sediment_slope_deg > 0:
            self.sediment = sediment_relief(g(1), seabed.sediment_slope_deg, n, n, c, c, cpu).to(dev)
        self.ripple = None
        if seabed.ripple_wavelength_m > 0:
            lam, a = seabed.ripple_wavelength_m, math.radians(seabed.ripple_heading_deg)
            if not 0.3 <= lam <= 10 or not 0 < seabed.ripple_steepness <= 0.3:
                raise ValueError("ripple_wavelength_m must be 0 or 0.3-10, ripple_steepness 0-0.3")
            g4 = torch.Generator().manual_seed(seeds[3])
            bend = _field(g4, lambda k2: torch.exp(-k2 * (2 * math.pi * 3 * lam) ** 2), n, n, c, c, cpu)
            self.bend = (bend / bend.std() * 1.5).to(dev)             # phase noise, rad, about 3 wavelengths long
            self.ripple = (2 * math.pi / lam * math.sin(a), 2 * math.pi / lam * math.cos(a),
                           seabed.ripple_steepness * lam / 2)
        self.strength = None
        if seabed.rock_strength_spread_db > 0:
            if not 3.0 <= seabed.rock_strength_patch_m <= 40.0:
                raise ValueError("rock_strength_patch_m must be 3-40: the tile is 205 m wide and relief is meant for shorter waves")
            g5 = torch.Generator().manual_seed(seeds[3] ^ 0x5A5A5A5)          # own stream: the other fields stay the same
            if seabed.rock_strength_shape not in ("normal", "uniform"):
                raise ValueError("rock_strength_shape must be 'normal' or 'uniform'")
            f = strength_field(g5, seabed.rock_strength_patch_m, n, n, c, c, cpu)
            if seabed.rock_strength_shape == "uniform":           # same map of rough and smooth places, flat distribution
                f = math.sqrt(12) * (torch.special.ndtr(f) - 0.5)
            self.strength = f.to(dev)
        elif seabed.rock_strength_spread_db < 0:
            raise ValueError("rock_strength_spread_db must not be negative")
        self.patch = patch_field(g(2), seabed.mixed_patch_m, n, n, c, c, cpu).to(dev)
        q = 1 - seabed.mixed_rock_fraction
        self.patch_level = float(self.patch.std() * math.sqrt(2) * torch.erfinv(torch.tensor(2 * q - 1)))

    def _tile(self, tile, i, j, u, t):
        n = self.TILE_N
        i, j = i % n, j % n
        i1, j1 = (i + 1) % n, (j + 1) % n
        return (tile[i, j] * (1 - t) + tile[i, j1] * t) * (1 - u) + (tile[i1, j] * (1 - t) + tile[i1, j1] * t) * u

    def _offset(self, a, b):
        h = (a * 73856093) ^ (b * 19349663) ^ self.salt
        h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
        return h % self.TILE_N, (h // self.TILE_N) % self.TILE_N

    def sample(self, tile, x, y):
        c, r = x / self.TILE_CELL, y / self.TILE_CELL
        j, i = torch.floor(c), torch.floor(r)
        t, u = (c - j).float(), (r - i).float()
        i, j = i.long(), j.long()
        bx, by = x / self.BLOCK_M, y / self.BLOCK_M
        a, b = torch.floor(bx), torch.floor(by)
        # weights change only in the last fifth of a block
        px = ((bx - a - 0.8) / 0.2).clamp(0, 1).float() * math.pi / 2
        py = ((by - b - 0.8) / 0.2).clamp(0, 1).float() * math.pi / 2
        a, b = a.long(), b.long()
        out = torch.zeros_like(t)
        for da, wx in ((0, torch.cos(px)), (1, torch.sin(px))):
            for db, wy in ((0, torch.cos(py)), (1, torch.sin(py))):
                w = wx * wy
                if not bool((w > 1e-6).any()):
                    continue
                oi, oj = self._offset(a + da, b + db)
                out += w * self._tile(tile, i + oi, j + oj, u, t)
        return out

    def ripples(self, x, y):
        kx, ky, amp = self.ripple
        return amp * torch.cos(torch.remainder(kx * x + ky * y, 2 * math.pi).float() + self.sample(self.bend, x, y))

    def mixed_rock(self, x, y):
        return self.sample(self.patch, x, y) > self.patch_level

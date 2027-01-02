"""One antenna, two consequences: how bright the beam makes a patch and how alike the speckle of nearby pings is.

A line antenna of length L transmits and receives. For scatterers at along-track distance x and range r the two-way field is
h(x) = b(x) b'(x), with b the Fresnel field of the antenna and b' the same field shifted by s, the distance the footprint
moves between transmission and reception. Up to an all-pass chirp, h is the transform of
    w(m) = integral a(m + d/2) a(m - d/2) exp(i pi (d + s)^2 / (2 lambda r)) dd,
which is zero outside |m| < L/2. So the field correlation of two pings a distance D apart is the autocorrelation of w at D,
whatever the range, and it is exactly zero for D > L. The energy of w is the energy of the beam.
"""
import math

import numpy as np

TAPERS = ("uniform", "taylor", "hann", "gauss")


def weights(length, taper="uniform", n=400):
    """Element positions (m) and amplitude weights."""
    u = (np.arange(n) + 0.5) / n * length - length / 2
    x = u / length
    if taper == "uniform":
        a = np.ones(n)
    elif taper == "hann":
        a = np.cos(np.pi * x) ** 2
    elif taper == "gauss":                    # cut at 2.5 standard deviations
        a = np.exp(-0.5 * (x / 0.2) ** 2)
    elif taper == "taylor":                   # nbar 4, side lobes 25 dB down
        nb = 4
        c = math.acosh(10 ** (25 / 20)) / math.pi
        s2 = nb**2 / (c**2 + (nb - 0.5) ** 2)
        a = np.ones(n)
        for m in range(1, nb):
            p = np.prod([1 - m**2 / s2 / (c**2 + (q - 0.5) ** 2) for q in range(1, nb)])
            p /= np.prod([1 - m**2 / q**2 for q in range(1, nb) if q != m])
            a += (-1) ** (m + 1) * p * np.cos(2 * np.pi * m * x)
    else:
        raise ValueError(f"taper must be one of {TAPERS}")
    return u, a


def field(r, x, wavelength, length, taper="uniform", near=True):
    """Complex one-way field on x (m, along-track) at range r; 1 on the axis in the far field."""
    u, a = weights(length, taper)
    x = np.asarray(x, float)[:, None]
    phase = (x - u) ** 2 if near else -2 * x * u
    return (a * np.exp(1j * np.pi / (wavelength * r) * phase)).sum(1) / a.sum()


def kernel(r, shift, wavelength, length, taper="uniform", n=160):
    """m grid (m) and w(m) for one range and one footprint shift (m)."""
    u, a = weights(length, taper, n)
    du = u[1] - u[0]
    ph = np.exp(1j * np.pi * (np.arange(-n + 1, n) * du + shift) ** 2 / (2 * wavelength * r))
    w = np.zeros(2 * n - 1, complex)
    i = np.arange(n)
    for j in range(n):
        w[i + j] += a * a[j] * ph[i - j + n - 1]
    return np.arange(2 * n - 1) * du / 2 - length / 2 + du / 2, w


class Speckle:
    """Circular complex Gaussian speckle, unit power, shared between pings that see the same ground.

    position: along-track position of every ping (m); shift(ping, range bin): footprint movement during the ping (m);
    turn(ping, range bin): direction of the beam against its slow mean (rad). Points on the ground are assumed to stay in
    their range cell from ping to ping (no sway, no heave), so the correlation is an upper limit.
    """
    STEP = 0.02                               # of the scatterers, m; a tenth of a short antenna

    @classmethod
    def step_for(cls, length):
        if length < 0.02:
            raise ValueError(f"overlap_speckle needs an antenna of 2 cm or more, this beam has {1000 * length:.1f} mm; pings further apart "
                             "than the antenna have independent speckle anyway")
        return min(cls.STEP, length / 10)

    def __init__(self, position, edges, shift, turn, wavelength, length, taper, seed):
        self.x, self.edges, self.k, self.seed = np.asarray(position, float), edges, 4 * np.pi / wavelength, seed
        self.length, self.turn, self.shift, self.STEP = length, turn, shift, self.step_for(length)
        self.j = np.arange(-int(length / 2 / self.STEP) - 1, int(length / 2 / self.STEP) + 2)
        mid = np.sqrt(np.maximum(edges[:-1], 0.3) * edges[1:])
        self.grid = []
        for b, r in enumerate(mid):
            lo, hi = shift[:, b].min(), shift[:, b].max()
            s = np.linspace(lo, hi, max(1, min(81, int(math.ceil((hi - lo) / 0.01)) + 1)))
            self.grid.append((s, [kernel(r, v, wavelength, length, taper) for v in s]))

    def draw(self, cells):
        """Generator of (slice of pings, array pings x cells): cells = range bin of every range cell (sorted)."""
        rng = np.random.default_rng(self.seed)
        origin = np.round(self.x / self.STEP).astype(int)
        base = origin.min() + self.j[0]
        lo = base
        rows = np.zeros((0, len(cells)), np.complex64)
        starts = np.searchsorted(cells, np.arange(len(self.edges)))
        order = np.all(np.diff(self.x) >= 0)
        if not order:
            raise ValueError("pings must advance along the track")
        for i in range(0, len(self.x), 64):
            s = slice(i, min(i + 64, len(self.x)))
            need0, need1 = origin[s].min() + self.j[0], origin[s].max() + self.j[-1] + 1
            rows = rows[max(0, need0 - lo):]
            lo = max(lo, need0)
            extra = need1 - (lo + len(rows))
            if extra > 0:
                g = rng.standard_normal((extra, len(cells), 2), dtype=np.float32) / np.float32(2**0.5)
                rows = np.concatenate([rows, g[..., 0] + 1j * g[..., 1]])
            m = self.j[None] * self.STEP + (origin[s] * self.STEP - self.x[s])[:, None]
            out = np.empty((s.stop - s.start, len(cells)), np.complex64)
            for b, (grid, tab) in enumerate(self.grid):
                c = slice(starts[b], starts[b + 1])
                if c.start == c.stop:
                    continue
                near = np.abs(self.shift[s, b][:, None] - grid[None]).argmin(1)
                for q, p in enumerate(range(s.start, s.stop)):
                    mg, w = tab[near[q]]
                    k = np.interp(m[q], mg, w.real, 0, 0) + 1j * np.interp(m[q], mg, w.imag, 0, 0)
                    k = k * np.exp(1j * self.k * self.turn[p, b] * m[q])
                    k = (k / np.sqrt((abs(k) ** 2).sum())).astype(np.complex64)
                    a = origin[p] + self.j[0] - lo
                    out[q, c] = k @ rows[a:a + len(k), c]
            yield s, out

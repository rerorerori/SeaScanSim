"""Echo formation for one side of a sidescan sonar over a height field."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import surface
from .config import MIXED, MUD, ROCK, Seabed, Sonar
from .water import Water

NX, NY, M = 3, 4096, 4                       # sub-pings, ground samples, sub-samples per output sample
ALTITUDES = (3.5, 6.0, 12.0, 25.0, 40.0)     # nodes of the mean-gain tables
STRENGTHS = (-44., -34., -27., -22., -18., -14., -10., -6.)
_GAIN = {}


def _lerp_columns(a, y, step=0.5):
    x = y / step - 0.5
    i = torch.floor(x).long().clamp(0, a.shape[1] - 2)
    t = (x - i)[None]
    return a[:, i] * (1 - t) + a[:, i + 1] * t


def _to_subpings(a, n):
    return F.interpolate(a.T[None], size=n, mode="linear")[0].T


def snr_curve(sonar: Sonar, water: Water, dev):
    """Echo-to-noise power ratio against range. The absorption transfer changes only 2*r*alpha."""
    ref, n = sonar.reference, sonar.samples * M
    frac = (np.arange(n) + 0.5) / n
    r = frac * sonar.max_range_m
    q = np.clip(r / ref.max_range_m, 0, 1)
    level = np.interp(q, ref.fraction, ref.level_db)
    noise = 10 ** ((np.interp(q * ref.max_range_m, ref.noise_range_m,
                              np.maximum.accumulate(ref.noise_db)) - sonar.noise_margin_db) / 10)
    snr = np.maximum(10 ** (level / 10) - noise, 0.02 * noise) / noise
    da = water.absorption(sonar.frequency_khz) - sonar.reference_water.absorption(sonar.reference_khz)
    beyond = np.maximum(r / ref.max_range_m, 1.0)
    snr = snr * 10 ** (-2 * r * da / 10) * beyond**-3 * 10 ** (
        -2 * np.maximum(r - ref.max_range_m, 0) * sonar.reference_water.absorption(sonar.reference_khz) / 10)
    return torch.tensor(snr, device=dev, dtype=torch.float32)


def _gain_table(kind, seabed, strength, max_range, dev, use_dtm, fine_on_rock, terrain=None):
    """Mean power gain of the random relief over a flat bottom, so that relief adds variance, not level."""
    key = (kind, strength, seabed.rock_outer_scale_m, seabed.sediment_slope_deg, max_range, use_dtm, str(dev),
           terrain is not None)
    if key in _GAIN:
        return _GAIN[key]
    rows, axis = [], (np.arange(101) + 0.5 - 100) / 100 * 4
    for alt in ALTITUDES:
        if alt + 1 >= max_range:                 # higher than the sonar can see: reuse the last row
            rows.append(rows[-1] if rows else np.ones(101))
            continue
        s, k = torch.zeros(101, device=dev), torch.zeros(101, device=dev)
        for t in range(8):
            gen = torch.Generator(dev).manual_seed((900 if kind == "rock" else 1900) + t)
            cls = torch.full((256, int(max_range / 0.5)), ROCK if kind == "rock" else 0,
                             device=dev, dtype=torch.uint8)
            q = echo_ratio(gen, cls, torch.full((256,), alt, device=dev), max_range, 0.31, seabed, None,
                           strength=strength, normalise=False, use_dtm=use_dtm, fine_on_rock=fine_on_rock,
                           terrain=terrain, track=None if terrain is None else _test_track(t, dev))[0]
            r = (torch.arange(q.shape[1], device=dev) + 0.5) * max_range / q.shape[1]
            o = r > alt + 0.5
            i = (torch.log(alt / r[o]).clamp(min=-4) / 4 * 100 + 100).long()
            s.index_add_(0, i, q[:, o].mean(0))
            k.index_add_(0, i, torch.ones_like(r[o]))
        ok = (k > 0).cpu().numpy()
        val = (s / k.clamp(min=1)).cpu().numpy()
        val = np.convolve(np.pad(val[ok], 2, mode="edge"), np.ones(5) / 5, "valid")
        rows.append(np.interp(axis, axis[ok], val))
    _GAIN[key] = torch.tensor(np.array(rows), device=dev, dtype=torch.float32)
    return _GAIN[key]


def _test_track(t, dev, pings=256):
    """Parallel, slightly rotated lines spread over the terrain tile."""
    a, i = 0.3 + 0.7 * t, torch.arange(pings, device=dev, dtype=torch.float64) * 0.31
    c, s = math.cos(a), math.sin(a)
    x, y = 23.7 * t + i * c, 41.3 * t + i * s
    return x, y, torch.full_like(x, s), torch.full_like(x, -c)


def _gain(table, alt):
    la = torch.log(torch.tensor(ALTITUDES, device=alt.device))
    x = torch.log(alt.clamp(ALTITUDES[0], ALTITUDES[-1]))
    j = (torch.searchsorted(la, x.contiguous()) - 1).clamp(0, len(ALTITUDES) - 2)
    u = (x - la[j]) / (la[j + 1] - la[j])
    return table[j[:, 0]] * (1 - u) + table[j[:, 0] + 1] * u


def echo_ratio(gen, cls, alt, max_range, spacing, seabed: Seabed, beam, depth=None, nadir=None,
               strength=None, strength_map=None, normalise=True, use_dtm=None, fine_on_rock=None,
               terrain=None, track=None, combine=None, class_db=None):
    """Received power relative to a flat sand bottom at the same slant range (pings x range cells).

    cls: class on a 0.5 m ground grid; depth: absolute bottom height on the same grid (up positive);
    nadir: bottom height below the sonar; strength_map: local rock roughness (linear amplitude, 1 = 0 dB).
    terrain and track = (x, y, ux, uy): relief fixed to the ground; (ux, uy) points across track, per ping.
    Without them the relief is drawn from gen for this call only.
    class_db: level change of sand, mixed, rock and mud, dB (frequency dependence).
    combine: turns sub-ping rows into pings (vehicle motion); replaces the fixed beam blur.
    Also returns the share of power that comes from rock.
    """
    dev, pings = alt.device, len(alt)
    nx, dy, dx = pings * NX, max_range / NY, spacing / NX
    use_dtm = depth is not None if use_dtm is None else use_dtm
    fine = seabed.sediment_on_rock if fine_on_rock is None else fine_on_rock
    y = (torch.arange(NY, device=dev) + 0.5) * dy
    h0 = alt.repeat_interleave(NX)[:, None]
    lab = cls.repeat_interleave(NX, 0)[:, (y / 0.5).long().clamp(max=cls.shape[1] - 1)]
    rock = (lab == ROCK).float()
    mixed = bool((lab == MIXED).any())
    any_rock = bool(rock.any()) or mixed
    h, w, amp = torch.zeros(nx, NY, device=dev), torch.zeros(nx, NY, device=dev), None
    strength = seabed.rock_strength_db if strength is None else strength
    if terrain is not None:
        tx, ty, ux, uy = (_to_subpings(v.double()[:, None], nx) for v in track)
        wx, wy = tx + ux * y, ty + uy * y
    if any_rock:
        m = rock
        if mixed and seabed.mixed_rock_fraction > 0 and terrain is not None:
            m = torch.maximum(rock, ((lab == MIXED) & terrain.mixed_rock(wx, wy)).float())
        elif mixed and seabed.mixed_rock_fraction > 0:
            t = surface.patch_field(gen, seabed.mixed_patch_m, nx, NY, dx, dy, dev)
            q = torch.quantile(t[::7, ::11].flatten(), 1 - seabed.mixed_rock_fraction)
            m = torch.maximum(rock, ((lab == MIXED) & (t > q)).float())
        k = int(0.6 / dy)
        w = F.avg_pool2d(m[None, None], (5, 2 * k + 1), 1, (2, k), count_include_pad=False)[0, 0]
        if strength_map is not None:
            a = torch.nan_to_num(strength_map, nan=10 ** (strength / 20))
            amp = _to_subpings(_lerp_columns(a, y), nx).clamp(10 ** (STRENGTHS[0] / 20), 10 ** (STRENGTHS[-1] / 20))
        if terrain is not None:
            relief = terrain.sample(terrain.rock, wx, wy) * (10 ** (strength / 20) if amp is None else 1.0)
        else:
            relief = surface.rock_relief(gen, strength if amp is None else 0.0, seabed.rock_outer_scale_m,
                                         use_dtm, nx, NY, dx, dy, dev)
        h = relief * w * (1.0 if amp is None else amp)
    if seabed.sediment_slope_deg > 0:
        if terrain is not None:
            bumps = terrain.sample(terrain.sediment, wx, wy)
        else:
            bumps = surface.sediment_relief(gen, seabed.sediment_slope_deg, nx, NY, dx, dy, dev)
        h = h + bumps * (1.0 if fine else 1 - w)
    if normalise and terrain is not None and terrain.ripple is not None:   # not in the gain tables: ripples raise the mean
        sand = F.avg_pool2d((lab == 0).float()[None, None], (5, 41), 1, (2, 20), count_include_pad=False)[0, 0]
        h = h + terrain.ripples(wx, wy) * sand * (1 - w)
    ground = h
    if depth is not None:
        b = _to_subpings(_lerp_columns(depth, y), nx)
        ground = h + b
        h = ground - F.interpolate(nadir[None, None], size=nx, mode="linear")[0, 0][:, None]
    z = (h0 - h).clamp(min=0.3)
    r = torch.sqrt(y**2 + z**2)
    hy, hx = torch.zeros_like(h), torch.zeros_like(h)
    hy[:, 1:-1] = (ground[:, 2:] - ground[:, :-2]) / (2 * dy)
    hx[1:-1] = (ground[2:] - ground[:-2]) / (2 * dx)
    hy[:, 0], hy[:, -1], hx[0], hx[-1] = hy[:, 1], hy[:, -2], hx[1], hx[-2]
    area = torch.sqrt(1 + hx**2 + hy**2)
    s = ((z + hy * y) / r / area).clamp(min=0)                       # cosine of local incidence
    if any_rock or depth is not None or seabed.sediment_slope_deg > 0 or (terrain is not None and terrain.ripple):  # shadows
        ang = torch.atan2(y.expand_as(z), z)
        s = torch.where(ang >= torch.cummax(ang, 1).values - 1e-6, s, torch.zeros_like(s))
    e = s * s * area / r**3 * dy
    if seabed.mud_offset_db:
        e = e * torch.where(lab == MUD, 10 ** (seabed.mud_offset_db / 10), 1.0)
    if class_db is not None and any(class_db):
        for c, v in zip((0, MIXED, ROCK, MUD), class_db):
            e = e * torch.where(lab == c, 10 ** (v / 10), 1.0)
    if normalise:
        ig = (torch.log(h0 / torch.sqrt(h0 * h0 + y * y)).clamp(min=-4) / 4 * 100 + 100).long().clamp(0, 100)
        if seabed.sediment_slope_deg > 0:
            t = _gain(_gain_table("sediment", seabed, 0.0, max_range, dev, use_dtm, False, terrain), h0).gather(1, ig)
            e = e * (w + (1 - w) / t.clamp(min=1e-5))
        if any_rock:
            tab = lambda st: _gain(_gain_table("rock", seabed, st, max_range, dev, use_dtm, False, terrain), h0).gather(1, ig)
            if amp is None:
                f = tab(strength)
            else:
                x, o = 20 * torch.log10(amp), torch.tensor(STRENGTHS, device=dev)
                j = (torch.searchsorted(o, x.contiguous()) - 1).clamp(0, len(STRENGTHS) - 2)
                u = ((x - o[j]) / (o[j + 1] - o[j])).clamp(0, 1)
                f = torch.zeros_like(x)
                for q, st in enumerate(STRENGTHS):
                    f += tab(st) * ((j == q) * (1 - u) + (j == q - 1) * u)
            e = e * (1 - w + w / f.clamp(min=0.05))
    # spread each ground sample over the slant-range cells it covers
    ne = 2048
    dr = max_range / ne
    d = (((y - z * hy) / r).abs() * dy).clamp(1e-4, dr)
    lo = (r - d / 2) / dr
    b0 = torch.floor(lo).long().clamp(min=0)
    f1 = (((r + d / 2) / dr - (b0 + 1)).clamp(min=0) / (d / dr)).clamp(max=1)

    def to_range(x):
        out = torch.zeros(nx, ne + 1, device=dev)
        out.scatter_add_(1, b0.clamp(max=ne), x * (1 - f1))
        out.scatter_add_(1, (b0 + 1).clamp(max=ne), x * f1)
        return out[:, :ne]

    parts = [to_range(e)] + ([to_range(e * w)] if any_rock else [])
    rb = (torch.arange(ne, device=dev) + 0.5) * dr
    if combine is not None:
        parts = [combine(p) for p in parts]
    elif beam is not None:
        width = torch.clamp(rb * math.radians(beam[0]), min=beam[1]) / 2.355 / dx
        parts = [_along_track_blur(p, width) for p in parts]
    if combine is None:
        parts = [p.reshape(pings, NX, ne).mean(1) for p in parts]
    # flat-bottom reference: exact integral of H^2 / r^5 over each slant-range cell
    a = alt[:, None].double()
    edge = torch.arange(ne + 1, device=dev, dtype=torch.float64) * dr
    gy = torch.sqrt((edge[None] ** 2 - a**2).clamp(min=0))
    c = gy / torch.sqrt(gy * gy + a * a)
    integral = (c - c**3 / 3) / a**2
    flat = (integral[:, 1:] - integral[:, :-1]).float()
    q = torch.where((flat > 0) & (rb > a.float()), parts[0] / flat.clamp(min=1e-20), torch.zeros_like(parts[0]))
    share = (parts[1] / parts[0].clamp(min=1e-20)).clamp(0, 1) if any_rock else None
    return q.clamp(max=1e4), share


def _along_track_blur(x, width):
    out, ne = torch.zeros_like(x), x.shape[1]
    for j in range(8):
        sl = slice(j * ne // 8, (j + 1) * ne // 8)
        sg = float(width[sl].mean())
        n = max(1, int(3 * sg))
        k = torch.exp(-0.5 * (torch.arange(-n, n + 1, device=x.device) / sg) ** 2)
        k /= k.sum()
        q = F.pad(x[:, sl].T[:, None], (n, n), mode="replicate")
        out[:, sl] = F.conv1d(q, k[None, None])[:, 0].T
    return out


def receive(gen, q, snr, sonar: Sonar, seabed: Seabed, spacing, memory=None, state=None):
    """Speckle, additive noise and receiver filter. Returns dB relative to the noise floor, and the last speckle row.

    memory: correlation of the speckle with the previous ping (pings x sub-samples); state: last row of the call before.
    """
    dev, pings, n = q.device, len(q), sonar.samples * M
    tex = np.atleast_1d(np.asarray(seabed.texture_db, float))
    t = 0.0
    if tex.any():
        t = surface.texture(gen, 1.0, seabed.texture_range_m, seabed.texture_along_m, sonar.max_range_m,
                            pings, spacing, dev)
        x = (np.arange(n) + 0.5) / n
        sd = np.interp(x, (np.arange(len(tex)) + 0.5) / len(tex), tex)
        idx = (torch.arange(n, device=dev) * t.shape[1] // n)
        t = t[:, idx] * torch.tensor(sd, device=dev, dtype=torch.float32)
    idx = torch.arange(n, device=dev) * q.shape[1] // n
    e = q[:, idx] * snr * 10 ** (t / 10)
    noise = lambda: torch.view_as_complex(torch.randn(pings, n, 2, device=dev, generator=gen)) / 2**0.5
    z = noise()
    if memory is not None:
        fresh = torch.sqrt(1 - memory**2)
        for i in range(pings):
            old = z[i - 1] if i else state
            if old is not None:
                z[i] = memory[i] * old + fresh[i] * z[i]
    s = torch.sqrt(e) * z + noise()
    sg = sonar.receiver_sigma * M
    w = max(1, math.ceil(3 * sg))
    k = torch.exp(-0.5 * (torch.arange(-w, w + 1, device=dev) / sg) ** 2)
    k /= torch.sqrt((k * k).sum())
    f = lambda x: F.conv1d(F.pad(x[:, None], (w, w), mode="replicate"), k[None, None])[:, 0]
    p = (f(s.real) ** 2 + f(s.imag) ** 2).reshape(pings, sonar.samples, M).mean(-1)
    return 10 * torch.log10(p), z[-1].clone()

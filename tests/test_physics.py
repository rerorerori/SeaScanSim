"""Checks against answers that can be worked out by hand. No recordings are used."""
import math

import numpy as np
import pytest
import torch

from seascansim import Seabed, Sonar, World, render, simulate

CPU = "cpu"
BARE = Seabed(sediment_slope_deg=0.0)


def ratio(alt, max_range=100.0, spacing=0.3, height=None, beam=None, pings=6):
    """Echo of a smooth bottom relative to a flat one. height: function of ground distance, m."""
    g = (torch.arange(int(max_range / 0.5)) + 0.5) * 0.5
    al = torch.full((pings,), float(alt))
    kw = {} if height is None else dict(depth=height(g)[None].repeat(pings, 1), nadir=torch.zeros(pings))
    q, _ = render.echo_ratio(torch.Generator().manual_seed(0), torch.zeros((pings, len(g)), dtype=torch.uint8), al, max_range,
                             spacing, BARE, beam, **kw)
    return (np.arange(q.shape[1]) + 0.5) * max_range / q.shape[1], q[pings // 2].numpy()


@pytest.mark.parametrize("slope", [-3.0, 3.0, 8.0])
def test_tilted_plane_matches_closed_form(slope):
    """A tilted plane is a flat one seen from the perpendicular distance H cos(slope)."""
    a, p = 10.0, a_cos(10.0, slope)
    r, q = ratio(a, height=lambda g: g * math.tan(math.radians(slope)))
    use = (r > 20) & (r < 60)
    expect = (p / a) ** 2 * np.sqrt(r**2 - a**2) / np.sqrt(r**2 - p**2)
    # one cell scatters because the ground grid is finite: compare means over 2 m
    k = np.ones(41) / 41
    err = 10 * np.log10(np.convolve(q, k, "same") / np.convolve(np.nan_to_num(expect), k, "same"))
    assert np.abs(err[use]).max() < 0.1


def a_cos(a, slope):
    return a * math.cos(math.radians(slope))


def test_finer_ground_grid_does_not_change_the_echo(monkeypatch):
    hill = lambda g: 2.0 * torch.exp(-((g - 30) / 6) ** 2)
    r, a = ratio(10.0, height=hill)
    monkeypatch.setattr(render, "NY", 4 * render.NY)
    _, b = ratio(10.0, height=hill)
    k, use = np.ones(41) / 41, (r > 12) & (r < 90)
    a, b = np.convolve(a, k, "same")[use], np.convolve(b, k, "same")[use]
    lit = b > 0.05 * np.median(b)
    assert np.abs(10 * np.log10(a[lit] / b[lit])).max() < 0.25 and (np.abs(a - b)[~lit] < 0.05).all()


@pytest.mark.parametrize("beam_deg", [0.21, 0.7, 3.0])
def test_beam_footprint_grows_with_range(beam_deg):
    dx, n = 0.05, 801
    x = torch.zeros((n, 2048))
    x[n // 2] = 1.0
    r = (torch.arange(2048) + 0.5) * 100 / 2048
    out = render._along_track_blur(x, torch.clamp(r * math.radians(beam_deg), min=0.05) / 2.355 / dx)
    s = (torch.arange(n) - n // 2) * dx
    for m in (30.0, 80.0):
        j = min(range(8), key=lambda j: abs((j + 0.5) * 12.5 - m))        # width is constant in eight range bands
        c, centre = out[:, j * 256 + 128], (j + 0.5) * 12.5
        fwhm = 2.355 * float(torch.sqrt((c * s**2).sum() / c.sum()))
        assert fwhm == pytest.approx(centre * math.radians(beam_deg), rel=0.05, abs=0.02)
        assert float(c.sum()) == pytest.approx(1.0, abs=1e-4)             # energy is kept


@pytest.mark.parametrize("snr", [0.0, 1.0, 30.0])
def test_mean_power_is_signal_plus_noise(snr):
    s = Sonar(samples=256)
    db, _ = render.receive(torch.Generator().manual_seed(1), torch.ones(1500, 512), torch.full((1024,), snr), s, BARE, 0.3)
    p = 10 ** (db / 10)
    assert float(p.mean()) == pytest.approx(snr + 1, rel=0.02)


def test_result_does_not_depend_on_compass_direction():
    n, c = 24, np.zeros((160, 160), np.uint8)
    rows, cols = np.mgrid[0:160, 0:160]
    z = (-30 + 1.5 * np.exp(-((cols - 110) ** 2 + (rows - 80) ** 2) / 200)).astype(np.float32)
    s = Sonar(max_range_m=60.0, gain_common_db=0.0, gain_opposite_db=0.0)
    along, across, al = 76.0 + np.arange(n) * 0.3, np.full(n, 80.0), np.full(n, 10.0)
    north = simulate(World(z, c, 1.0, 0.0, 160.0), across, along, al, np.zeros(n), s, BARE, device=CPU)
    # turn world and track by 90 degrees clockwise: (x, y) -> (y, 160 - x)
    east = simulate(World(np.rot90(z, -1).copy(), c, 1.0, 0.0, 160.0), along, 160 - across, al, np.full(n, 90.0), s, BARE,
                    device=CPU)
    d = np.abs(north.db - east.db)[:, :, north.slant_range > 11]
    assert np.median(d) < 0.02 and np.quantile(d, 0.99) < 0.5


@pytest.mark.xfail(strict=True, reason="known limit: ground is kept at least 0.3 m below the sonar, so slopes that rise "
                                       "above it are drawn wrongly")
def test_ground_higher_than_the_sonar():
    a, p = 10.0, a_cos(10.0, 8.0)
    r, q = ratio(a, height=lambda g: g * math.tan(math.radians(8.0)))
    use = (r > 78) & (r < 82)
    expect = ((p / a) ** 2 * np.sqrt(r[use] ** 2 - a**2) / np.sqrt(r[use] ** 2 - p**2)).mean()
    assert 10 * math.log10(q[use].mean() / expect) == pytest.approx(0, abs=0.1)

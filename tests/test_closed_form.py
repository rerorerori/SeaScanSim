"""Problems with an exact answer, worked out outside this package (closed form and a second numerical route) before the engine was run.

Not covered, because the engine does not contain the thing asked for: Gaussian apertures (the engine uses a uniform or Taylor
line) and coherent sums of scatterers (the engine adds power).
"""
import math

import numpy as np
import pytest
import torch

from seascansim import (
    Beam,
    Instrument,
    Receiver,
    Recording,
    Scene,
    Seabed,
    Trajectory,
    Water,
    World,
    randomized,
    surface,
)
from seascansim.physics import render
from seascansim.waveform import ToneBurst, range_correlation

FLAT = Seabed(sediment_slope_deg=0.0, frequency_slope=(0.0, 0.0, 0.0, 0.0))


def picture(z=None, cell=1.0, n=2, seed=0, samples=1000, rmax=100.0, h=10.0, **receiver):
    z = np.full((400, 400), -50.0, np.float32) if z is None else z
    sc = Scene(World(z, np.zeros(z.shape, np.uint8), cell, 0.0, z.shape[0] * cell), FLAT, sound_speed=1500.0)
    tr = Trajectory.above_bottom(sc.world, np.full(n, 200.0), 200 + 0.5 * np.arange(n), h, 0.0, 0.3)
    ins = Instrument("test", ToneBurst(400e3, 1e-4), Beam(0.5, near_field=False), Receiver(None, **receiver), Recording(samples, None, rmax))
    return sc, render(sc, tr, ins, seed=seed, normalize=False)


def test_flat_bottom_between_two_range_cells():
    """Rings of 1 m at 20 and 40 m, 10 m above the bottom, Lambert, no absorption: -15.24995 dB for a line array.

    A line array lights a strip whose length grows with the slant range r, so the echo goes as r^-4 / sqrt(r^2 - h^2). A fixed
    sector of azimuth would give r^-5 and -14.79467 dB; that is another instrument.
    """
    part = lambda r: math.sqrt(r * r - 100) * (2 * r * r + 100) / r**3                 # antiderivative, constant factor dropped
    want = 10 * math.log10((part(41) - part(40)) / (part(21) - part(20)))
    assert want == pytest.approx(-15.24995, abs=1e-5)
    sc, im = picture()
    r = im.slant_range
    p = im.expected_power[0, 1] * 10 ** (2 * sc.water.absorption(400.0) * r / 10)
    far, near = (p[(r > a) & (r < a + 1)].sum() for a in (40, 20))
    assert 10 * math.log10(far / near) == pytest.approx(want, abs=0.03)


def test_position_on_a_slope():
    """Bottom falls 0.2 m per metre: slant range 30 m is met 25.87852 m to the side."""
    x = np.arange(400) + 0.5
    _, im = picture(np.tile((-50 - 0.2 * (x - 200)).astype(np.float32), (400, 1)))
    assert np.interp(30.0, im.slant_range, im.x[0, 1]) - 200 == pytest.approx(25.87852, abs=0.05)


def test_length_of_a_shadow():
    """A wall of 3 m at 20 m, seen from 10 m: the shadow ends 28.571429 m to the side (20 + 8.571429)."""
    z = np.full((3200, 3200), -50.0, np.float32)
    z[:, 1760:1762] += 3.0                                         # 0.125 m cells, far edge of the wall at 20.25 m
    _, im = picture(z, 0.125)
    s = im.slant_range[im.shadow[0, 1] & (im.slant_range > 15)]
    assert math.sqrt(s.max() ** 2 - 100) == pytest.approx(20.125 * 10 / 7, abs=0.35)


@pytest.mark.parametrize("looks, bias, spread", [(1, -2.506816, 5.570043), (2, -1.174171, 3.487723), (3, -0.7636111, 2.729271),
                                                 (4, -0.5653502, 2.313705)])
def test_decibel_statistics_of_averaged_speckle(looks, bias, spread):
    _, im = picture(n=250, samples=1500, rmax=150.0, looks=looks, seed=3)
    p = im.amplitude[:, :, 300:1400:2] ** 2
    db = 10 * np.log10(p)
    assert (db.mean(0) - 10 * np.log10(p.mean(0))).mean() == pytest.approx(bias, abs=0.03)
    assert db.std(0).mean() == pytest.approx(spread, abs=0.04)


def test_echo_of_a_rectangular_pulse_decorrelates_after_half_its_length():
    """100 microseconds: triangular autocorrelation with its first zero at 0.0750000 m."""
    dr = 0.0075
    c = np.sqrt(range_correlation(ToneBurst(400e3, 1e-4), 2 * dr / 1500, lags=14))
    assert c[:11] == pytest.approx(np.maximum(1 - np.arange(11) / 10, 0), abs=0.03) and c[11:].max() < 0.03


@pytest.mark.parametrize("t, want", [(4, (26.68366, 108.3417, 354.7717)), (10, (32.91772, 106.9350, 297.4033)),
                                     (20, (37.98448, 133.3531, 273.3716))])
def test_absorption_table(t, want):
    """Francois and Garrison, 100, 445 and 900 kHz. The table holds the sound speed at 1500 m/s, the engine uses their equation."""
    w = Water(temperature_c=t, salinity=35, depth_m=100.0, ph=8.0)
    assert [1e3 * w.absorption(f) for f in (100, 445, 900)] == pytest.approx(want, rel=0.035)


def test_slope_of_the_rock_relief():
    """Mean square slope of the published spectrum at -14 dB between 0.5 and 8 cycles per metre, from the closed form."""
    c, b, p = 6.083e-3 * 10**-1.4, 1 / 256, 2.18
    f = lambda k: 4 * math.pi**3 * c * ((k * k + b) ** (2 - p) / (2 - p) - b * (k * k + b) ** (1 - p) / (1 - p))
    assert f(20) - f(0.5) == pytest.approx(0.1563036, rel=1e-6)
    n, d, got = 2048, 0.05, []
    k = np.fft.fftfreq(n, d)
    k = np.hypot(k[:, None], k[None])
    for seed in range(3):
        z = surface.rock_relief(torch.Generator().manual_seed(seed), -14.0, 16.0, False, n, n, d, d, torch.device("cpu")).numpy()
        got.append((abs(np.fft.fft2(z.astype(float))) ** 2 * (2 * np.pi * k) ** 2)[(k >= 0.5) & (k <= 8)].sum() / n**4)
    assert np.mean(got) == pytest.approx(f(8) - f(0.5), rel=0.01)


def test_gain_slope_over_sixty_metres():
    """-0.27 dB per metre between 20 and 80 m: -16.2 dB in amplitude."""
    a, b = (picture(gain_slope_db_m=g)[1].amplitude[0, 1] for g in (-0.27, 0.0))
    r = np.arange(len(a)) * 0.1 + 0.05
    q = 20 * np.log10(a / b)
    assert np.interp(80, r[200:], q[200:]) - np.interp(20, r[180:], q[180:]) == pytest.approx(-16.2, abs=0.01)


def test_bounded_rock_stays_between_the_two_measured_surfaces():
    bed = randomized.draw(1, 2, 30.0, rock="bounded").seabed
    s = bed.rock_strength_db + bed.rock_strength_spread_db * surface.Terrain(bed, 0, torch.device("cpu")).strength
    assert -31.001 <= float(s.min()) and float(s.max()) <= 0.001

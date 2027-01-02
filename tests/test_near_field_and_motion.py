"""Numerics, near field, shared speckle and movement during a ping, against closed forms."""
from dataclasses import replace

import numpy as np
import pytest

from seascansim import (
    ROCK,
    Beam,
    Experimental,
    InPing,
    Instrument,
    Numerics,
    Receiver,
    Recording,
    Scattering,
    Scene,
    Seabed,
    Trajectory,
    World,
    aperture,
)
from seascansim.physics import render
from seascansim.waveform import ToneBurst

LAM = 1500 / 445e3
FLAT = Seabed(sediment_slope_deg=0.0, ripple_wavelength_m=0.0)


def instrument(aper=0.815, samples=1024, rng=100.0, **rec):
    return Instrument("t", ToneBurst(445e3, 50e-6), Beam(np.degrees(0.8859 * LAM / aper)), Receiver(None, tvg="full", **rec),
                      Recording(samples, max_range_m=rng))


def flat(n=300, step=0.3, size=400, **kw):
    w = World(np.full((size, 260), -20.0, "f4"), np.zeros((size, 260), "u1"), 1.0, 0.0, float(size))
    s = Scene(w, FLAT) if "scattering" not in kw else Scene(w, FLAT, scattering=kw["scattering"])
    t = np.arange(n) * 0.1343
    return s, Trajectory(t, np.full(n, 130.0), 100 + np.arange(n) * step, np.full(n, -10.0), np.zeros(n))


@pytest.mark.parametrize("near, rays", [(False, 15), (True, 101)])    # the near field of a moving beam needs its rays: rays_needed
def test_still_ping_matches_engine_without_movement(near, rays):
    s, tr = flat(3)
    ins = replace(instrument(), beam=replace(instrument().beam, near_field=near))
    a = render(s, tr, ins, numerics=Numerics(rays, 1))
    b = render(s, tr, ins, numerics=Numerics(rays, 1),
               experimental=Experimental(in_ping=InPing(False, False, False)))
    d = 10 * np.log10(b.expected_power[..., 150:] / a.expected_power[..., 150:])
    assert abs(d).max() < 0.03


@pytest.mark.parametrize("taper", ["uniform", "taylor", "hann"])
def test_near_field_energy_equals_kernel_energy(taper):
    s, tr = flat(4)
    x = render(s, tr, instrument(), experimental=Experimental(near_field_beam=True, antenna_m=0.815, taper=taper))
    y = render(s, tr, instrument(), experimental=Experimental(near_field_beam=True, antenna_m=0.4, taper="uniform"))
    r = x.slant_range
    got = 10 * np.log10(x.expected_power.mean((0, 1)) / y.expected_power.mean((0, 1)))
    e = lambda R, length, tap: (abs(aperture.field(R, np.linspace(-6, 6, 12001), LAM, length, tap)) ** 4).sum()
    for R in (20.0, 45.0, 90.0):
        want = 10 * np.log10(e(R, 0.815, taper) / e(R, 0.4, "uniform"))
        assert abs(got[np.argmin(abs(r - R))] - want) < 0.08


@pytest.mark.parametrize("rate", [0.0, 0.5, -0.5])
def test_yaw_rate_dims_as_the_kernel_says_and_opposite_on_the_two_sides(rate):
    n, v = 4, 2.6
    s, tr = flat(n, step=v * 0.1343)
    t = np.linspace(-1, 3, 401)
    mv = InPing(time_s=t, yaw_deg=rate * t)
    ex = dict(near_field_beam=True, antenna_m=0.587)
    a = render(s, tr, instrument(), experimental=Experimental(**ex))
    b = render(s, tr, instrument(), experimental=Experimental(in_ping=mv, **ex))
    got = 10 * np.log10(b.expected_power / a.expected_power)[1:3].mean(0)
    for R in (30.0, 60.0, 90.0):
        tau, y = 2 * R / 1500, np.sqrt(R**2 - 100)
        for k, sg in enumerate((-1, 1)):
            shift = v * tau - sg * y * np.radians(rate) * tau
            e = lambda q: (abs(aperture.kernel(R, q, LAM, 0.587)[1]) ** 2).sum()
            want = 10 * np.log10(e(shift) / e(0.0))
            assert abs(got[k, np.argmin(abs(a.slant_range - R))] - want) < 0.1


@pytest.mark.parametrize("length,taper", [(0.815, "uniform"), (0.587, "taylor")])
def test_shared_speckle_has_the_correlation_of_the_kernel(length, taper):
    n, step = 1500, 0.12
    edges = np.array([0.0, 30.0, 60.0])
    zero = np.zeros((n, 2))
    sp = aperture.Speckle(np.arange(n) * step, edges, zero, zero, LAM, length, taper, 5)
    z = np.concatenate([a for _, a in sp.draw(np.repeat([0, 1], 300))])
    assert abs((abs(z) ** 2).mean() - 1) < 0.02
    for b, R in ((slice(0, 300), np.sqrt(0.3 * 30)), (slice(300, 600), np.sqrt(1800))):
        m, w = aperture.kernel(R, 0.0, LAM, length, taper, 160)
        for k in (1, 2, 4, 8):
            got = abs((z[k:, b] * z[:-k, b].conj()).mean())
            q = k * step / (m[1] - m[0])
            c = np.array([abs((w[j:] * w[:len(w) - j].conj()).sum()) if j < len(w) else 0.0 for j in (int(q), int(q) + 1)])
            want = (c[0] * (1 - q % 1) + c[1] * (q % 1)) / (abs(w) ** 2).sum()
            assert abs(got - want) < 0.02


def test_turning_between_pings_removes_the_correlation():
    n = 800
    zero = np.zeros((n, 1))
    turn = np.radians(0.3) * (np.arange(n) % 2)[:, None]
    make = lambda t: np.concatenate([a for _, a in aperture.Speckle(np.arange(n) * 0.1, np.array([0.0, 60.0]), zero, t, LAM, 0.815,
                                                                    "uniform", 1).draw(np.zeros(300, int))])
    c = lambda z: abs((z[1:] * z[:-1].conj()).mean())
    assert c(make(zero)) > 0.6 and c(make(turn)) < 0.15


def test_speckle_statistics_in_the_image_stay_exponential():
    s, tr = flat(400)
    im = render(s, tr, instrument(), experimental=Experimental(near_field_beam=True, overlap_speckle=True), numerics=Numerics(15, 1))
    p = im.amplitude[:, :, 300:900] ** 2
    p = p / p.mean((0, 1))
    assert abs(p.mean() - 1) < 0.02 and abs(p.var() - 1) < 0.08


def patch_error(numerics, size, seed=0, n_target=40):
    """Energy of isolated flat bright squares against the exact beam integral."""
    rng = np.random.default_rng(seed)
    cell = size / 4
    out = []
    for _ in range(n_target):
        cls = np.zeros((int(14 / cell), int(8 / cell)), "u1")
        i, j = len(cls) // 2, cls.shape[1] // 2
        cls[i - 2:i + 2, j - 2:j + 2] = ROCK
        R0 = 60.0
        w = World(np.full(cls.shape, 0.0, "f4"), cls, cell, 0.0, len(cls) * cell)
        x = 4 - np.sqrt(R0**2 - 100) + rng.uniform(-0.05, 0.05)
        ys = 7 + np.arange(-6, 7) * 0.1 + rng.uniform(-0.05, 0.05)
        sc = Scene(w, FLAT, scattering=Scattering(level_db=((0, -60.0), (1, -60.0), (2, 0.0), (3, -60.0), (255, -60.0))))
        im = render(sc, Trajectory(np.arange(13) * 0.14, np.full(13, x), ys, np.full(13, 10.0), np.zeros(13)), instrument(), sides=(1,),
                    numerics=numerics)
        out.append(im.expected_power.sum())
    return np.array(out)


def test_new_default_resolves_small_flat_targets_better():
    ref = patch_error(Numerics(127, 8), 0.2, n_target=12)
    rms = lambda q: np.sqrt(np.mean((patch_error(q, 0.2, n_target=12) / ref - 1) ** 2))
    old, new = rms(Numerics(7, 1)), rms(Numerics())
    assert new < 0.01 and new < old


def test_conflicting_or_incomplete_settings_are_refused():
    with pytest.raises(ValueError, match="same fading"):
        Experimental(in_ping=InPing(), ping_gain_db=(1.0, 1.0))
    with pytest.raises(ValueError, match="near_field_beam"):
        Experimental(antenna_m=0.5)
    with pytest.raises(ValueError, match="odd"):
        Numerics(8)

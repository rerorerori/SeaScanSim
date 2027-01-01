"""Noise that does not follow the ground, objects that keep their shape, and enough rays. Expected values come from geometry or
from direct integrals, not from the engines."""
import warnings
from dataclasses import replace

import numpy as np
import pytest

import seascansim as ss
from seascansim.physics import rays_needed

ENGINES = ("reference", "fast")
SAND, ROCK = ss.SEDIMENT, ss.ROCK


def instrument(**receiver):
    kw = dict(snr_db=20.0) | receiver
    return ss.Instrument("t", ss.waveform.ToneBurst(445e3, 50e-6), ss.Beam(0.3, 40.0, 15.0), ss.Receiver(**kw), ss.Recording(samples=600, max_range_m=60.0))


def track(n=1, z=-38.0, x=20.0):
    return ss.Trajectory(np.arange(n) * 0.1, np.full(n, x), 40 + 0.5 * np.arange(n), np.full(n, z), np.zeros(n))


def world(wall_m=0.0, n=160, cell=0.5):
    depth = np.full((n, n), -50.0, np.float32)
    depth[:, 70:74] += wall_m                                     # 2 m wide, from 35 to 37 m, along the track
    return ss.World(depth, np.zeros((n, n), np.uint8), cell, 0.0, n * cell)


def law(sand_db):
    return ss.Scattering(((SAND, sand_db), (ss.MIXED, 3.0), (ROCK, 8.0), (ss.MUD, -7.0), (ss.UNKNOWN, 0.0)))


@pytest.mark.parametrize("engine", ENGINES)
def test_noise_does_not_follow_sand_or_water(engine):
    def noise(scene, **kw):
        return ss.Simulator(instrument(**kw), engine=engine).simulate(scene, track(), 0, 0, "cpu").meta["noise_power"]
    flat = ss.Seabed(sediment_slope_deg=0.0)
    usual = ss.Scene(world(), flat)
    bright = ss.Scene(world(), flat, law(6.0), ss.Water(temperature_c=25.0))
    assert noise(bright) == pytest.approx(noise(usual), rel=1e-9)
    assert noise(usual) == pytest.approx(noise(usual, snr_reference="scene"), rel=1e-5)     # default ground: nothing changes
    assert 10 * np.log10(noise(replace(usual, scattering=law(6.0)), snr_reference="scene") / noise(usual)) == pytest.approx(6.0, abs=1e-3)


def test_noise_seen_in_the_image_does_not_follow_sand():
    level = []
    for db in (0.0, 6.0):
        im = ss.Simulator(instrument(snr_db=10.0), normalize=False).simulate(
            ss.Scene(world(), ss.Seabed(sediment_slope_deg=0.0), law(db)), track(60), 1, 0, "cpu")
        water = (im.slant_range > 2) & (im.slant_range < 11)      # before the first echo: nothing but noise
        level.append(10 * np.log10(np.mean(im.amplitude[:, :, water].astype(float) ** 2)))
    assert level[1] - level[0] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("bits, median, good", [(8, 300.0, False), (8, 60.0, True), (12, 300.0, True), (12, 4095.0, False)])
def test_integer_scale_must_fit(bits, median, good):
    make = lambda: ss.Recording(samples=10, max_range_m=10.0, number_format="uint", bits=bits, uint_median=median)
    if good:
        make()
    else:
        with pytest.raises(ValueError, match="does not fit"):
            make()


def end_of_shadow(im):
    """Slant range where the ground behind the wall is seen again, starboard, median over the pings."""
    dark = im.shadow[:, 1] & (im.slant_range > 19)
    return np.median([im.slant_range[np.flatnonzero(d)[-1]] if d.any() else 0.0 for d in dark])


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("wall", [2.0, 4.0])
def test_object_keeps_height_and_shadow(engine, wall):
    w = world(wall)
    marked = w.with_objects(world(1.0).depth > -50)
    assert np.allclose(marked.depth, -50, atol=1e-4) and np.allclose(marked.depth + marked.objects, w.depth, atol=1e-4)
    # sonar 12 m above the ground at x 20, far edge of the wall at x 37 (its last cell is half a cell nearer after interpolation)
    far = 17.0 * 12 / (12 - wall)
    expected = np.hypot(far, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = lambda w, **bed: ss.Simulator(instrument(snr_db=None), engine=engine).simulate(
            ss.Scene(w, ss.Seabed(sediment_slope_deg=2.0, **bed)), track(4), 0, 0, "cpu")
        for how in (dict(), dict(map_detail="replace")):
            assert end_of_shadow(run(marked, **how)) == pytest.approx(expected, rel=0.05)
        assert end_of_shadow(run(w)) == pytest.approx(expected, rel=0.05)         # by default the map keeps it unmarked too
    with pytest.warns(UserWarning, match="with_objects"):
        lost = run(w, map_detail="replace")
    assert end_of_shadow(lost) < 0.9 * expected


@pytest.mark.parametrize("engine", ENGINES)
def test_an_object_without_height_leaves_no_trace(engine):
    rng = np.random.default_rng(4)
    ramp = world()
    ramp.depth[:] = -50 + 0.05 * np.arange(160)[None] * 0.5
    ramp.classes[:, 60:90] = ROCK
    mask = np.zeros((160, 160), bool)
    mask[60:100, 65:80] = rng.random((40, 15)) < 0.5
    empty = replace(ramp, objects=np.zeros((160, 160), np.float32))
    run = lambda w: ss.Simulator(instrument(snr_db=None), engine=engine).simulate(ss.Scene(w, ss.Seabed()), track(2), 0, 0, "cpu").expected_power
    assert np.array_equal(run(ramp), run(empty))
    assert np.abs(ramp.with_objects(mask).objects).max() < 0.002   # a plain slope is recovered under any mask


def test_old_engine_refuses_objects():
    w = replace(world(), objects=np.zeros((160, 160), np.float32))
    with pytest.raises(ValueError, match="objects"):
        ss.simulate(w, np.full(6, 20.0), 40 + 0.3 * np.arange(6), np.full(6, 12.0), np.zeros(6))


def test_ray_rule_against_direct_integrals():
    """Own quadrature of the antenna, no engine code: power of a uniform line antenna that moved between transmission and reception."""
    rng, worst = np.random.default_rng(77), 0.0
    for _ in range(120):
        lam, length, r = 1500 / rng.uniform(1e5, 9e5), rng.uniform(0.3, 1.2), rng.uniform(6, 120)
        move, f = rng.uniform(0, 4), length**2 / (lam * r)
        v, weight = np.polynomial.legendre.leggauss(int(30 + 12 * f))
        half = 2 + 1.5 * f

        def total(n):
            t = ((np.arange(n) + 0.5) / n * 2 - 1) * half
            one = lambda q: abs((weight * np.exp(1j * np.pi * (f * (v / 2) ** 2 - q[:, None] * v))).sum(1) / 2) ** 2
            return (one(t + move / 2) * one(t - move / 2)).sum() / n
        worst = max(worst, abs(10 * np.log10(total(rays_needed(r, length, lam)) / total(int(60 + 40 * f)))))
    assert worst < 0.1

"""Noise chain, effective receiver slope, residual gain, randomized settings."""
from dataclasses import replace

import numpy as np
import pytest
from test_scale_and_soft_labels import instrument, line, scene

from seascansim import Experimental, Numerics
from seascansim.physics import InPing, render
from seascansim.randomized import draw

N = Numerics(7, 1)


def run(snr, looks=1, slope=0.0, tvg="full", n=24):
    i = instrument(tvg, snr)
    return render(scene(), line(n), replace(i, receiver=replace(i.receiver, looks=looks, gain_slope_db_m=slope)), seed=3,
                  numerics=N, normalize=False)


def test_noise_level_does_not_change_the_speckle():
    a, b = run(20.0), run(50.0)
    assert np.array_equal(a.meta["clean_power"], b.meta["clean_power"])
    assert a.meta["noise_power"] / b.meta["noise_power"] == pytest.approx(1000.0)


@pytest.mark.parametrize("looks", [1, 2])
def test_noise_is_complex_gaussian_and_adds_in_power(looks):
    quiet, loud = run(None, looks), run(-40.0, looks)
    w = quiet.slant_range > 20
    p = loud.amplitude[..., w] ** 2 / 10 ** (np.asarray(loud.meta["tvg_db"])[w] / 10)
    p /= p.mean()
    assert np.var(p) == pytest.approx(1 / looks, rel=0.08)        # noise alone: exponential power per look, not a constant floor
    some = run(10.0, looks)
    t = 10 ** (np.asarray(some.meta["tvg_db"]) / 10)
    scale = np.median(quiet.amplitude[..., w] ** 2 / t[w] / quiet.meta["clean_power"][..., w])
    extra = (some.amplitude[..., w] ** 2 / t[w] / scale - some.meta["clean_power"][..., w]).mean() / some.meta["noise_power"]
    assert extra == pytest.approx(1.0, abs=0.05)                  # the cross term averages to zero


def test_slope_acts_on_echo_and_noise_alike():
    a, b = run(20.0), run(20.0, slope=0.1)
    d = b.db - a.db
    assert np.allclose(d - 0.1 * a.slant_range, (d - 0.1 * a.slant_range).mean(), atol=1e-6)


def test_gain_and_motion_together_need_the_explicit_flag():
    with pytest.raises(ValueError):
        Experimental(in_ping=InPing(), ping_gain_db=(0.1, 0.1))
    Experimental(in_ping=InPing(), ping_gain_db=(0.1, 0.1), residual_gain=True)


def test_randomized_draws():
    a, b, c = draw(1, 0, 5.0), draw(1, 0, 5.0), draw(1, 1, 5.0)
    assert a.values == b.values
    assert a.instrument.receiver == c.instrument.receiver and a.values["rock_db"] != c.values["rock_db"]
    for i in range(60):
        v = draw(i, 0, 5.0).values
        assert not (v["motion"] and (v["gain_common_db"] or v["gain_opposite_db"]))


def test_calibrated_preset_reaches_the_instrument():
    from seascansim.presets import calibrated
    sim, law = calibrated(6.0, seed=1, numerics=N)
    r = sim.instrument.receiver
    assert (r.snr_db, r.looks, r.gain_slope_db_m) == (50.9, 2, -0.27)
    assert any("gain_slope_db_m" in a for a in sim.instrument.assumptions)
    im = sim.simulate(replace(scene(), scattering=law), line(16))
    assert np.isfinite(im.db).all()

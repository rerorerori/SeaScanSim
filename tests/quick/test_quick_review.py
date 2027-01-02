"""Faults found by an outside review of version 0.9.0b0. Every test here failed before the repair."""
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

import seascansim as ss
from seascansim import physics, waveform
from seascansim.instrument import Beam, Instrument, Receiver, Recording, from_profile
from seascansim.scene import Scene, Trajectory

C = 1500.0


def line(pings=2, z=10.0, pitch=0.0, t=0.5):
    i = np.arange(pings)
    return Trajectory(i * t, 0 * i, i * 0.1, np.full(pings, z), 0 * i, pitch)


def flat(size=300, cell=1.0, slope_north=0.0, slope_east=0.0):
    y = size * cell / 2 - (np.arange(size) + 0.5) * cell
    x = (np.arange(size) + 0.5) * cell - size * cell / 2
    d = slope_north * y[:, None] + slope_east * x[None]
    return Scene(ss.World(d.astype(np.float64), np.zeros((size, size), np.uint8), cell, -size * cell / 2, size * cell / 2), ss.Seabed(sediment_slope_deg=0.0), sound_speed=C)


def sonar(beam=0.5, samples=1000, rng=50.0, pulse=5e-5, wave=None, snr=None, **k):
    return Instrument("t", wave or waveform.ToneBurst(445e3, pulse), Beam(beam), Receiver(snr, **k), Recording(samples, max_range_m=rng))


# --- settings and files -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [np.array([[256, 257], [258, 259]]), np.array([[-256, 0], [0, 0]]), np.array([[0.5, 0], [0, 2]]), 258])
def test_class_codes_are_checked_before_they_are_stored(tmp_path, bad):
    f = tmp_path / "m.npz"
    np.savez(f, depth=np.zeros((2, 2)), cell_m=1.0, x0=0.0, y1=2.0)
    with pytest.raises(ValueError, match="class"):
        Scene.from_bathymetry(f, classes=bad)
    if np.ndim(bad):
        np.savez(f, depth=np.zeros((2, 2)), cell_m=1.0, x0=0.0, y1=2.0, classes=bad)
        with pytest.raises(ValueError, match="class"):
            Scene.from_bathymetry(f)


@pytest.mark.parametrize("change", [dict(samples=1024.9), dict(looks=0), dict(looks=1.5), dict(bits=0), dict(bandwidth_khz=0), dict(window=""),
                                    dict(number_format=""), dict(tvg=""), dict(sample_us=0), dict(gain_slope_db_m="1"), dict(lever_m=())])
def test_profile_settings_are_refused_not_replaced(change):
    with pytest.raises((ValueError, TypeError)):
        from_profile("klein_3000h_445", alternative=("pulse_us",), snr_db=None, **change)


def test_range_of_a_recorder_with_a_fixed_sample_interval():
    a = dict(alternative=("beam_deg",), snr_db=None)
    with pytest.raises(ValueError, match="max_range_m"):
        from_profile("edgetech_2205_120", max_range_m=100.0, **a)
    ins = from_profile("edgetech_2205_120", max_range_m=100.0, sample_us=None, samples=1000, **a)
    assert ins.recording.interval(C) == pytest.approx(2 * 100 / C / 1000)
    assert from_profile("edgetech_2205_120", **a).recording.sample_s == pytest.approx(46.08e-6)
    with pytest.raises(ValueError, match="max_range_m"):
        from_profile("klein_3000h_445", alternative=("pulse_us",), snr_db=None, max_range_m=50.0, sample_us=20.0)


# --- from energy cells to signal samples --------------------------------------------------------------------------------------

@pytest.mark.parametrize("sub", range(1, 14))
def test_every_energy_cell_keeps_its_energy(sub):
    ov = physics.signal_samples(sub)
    assert ov >= physics.OVER
    fine = np.arange(5 * ov) * sub // ov
    assert np.allclose(np.bincount(fine, minlength=5 * sub) * sub / ov, 1, atol=1e-12)


@pytest.mark.parametrize("window", sorted(waveform.WINDOWS))
@pytest.mark.parametrize("fs", [30.7e3, 40.96e3, 177e3, 1e6])
def test_pulse_keeps_its_length(window, fs):
    """The energy of the filter over that of a rectangle is the mean of window^2 times the pulse length, at every sample rate."""
    pulse = 5e-5
    if window != "rect" and fs < 1e5:
        pytest.skip("two or three samples cannot show the shape of a smooth window")
    h = waveform.ToneBurst(445e3, pulse, window).receive_filter(fs)
    u = (np.arange(20000) + 0.5) / 20000 - 0.5
    want = (waveform.WINDOWS[window](u) ** 2).mean() * pulse
    assert (abs(h) ** 2).sum() / fs == pytest.approx(want, rel=1e-9 if window == "rect" else 0.02)
    assert len(h) == math.ceil(pulse * fs - 1e-9)


def test_chirp_keeps_its_sweep():
    """Phase against the continuous pulse, at a sample rate that does not divide the pulse length."""
    w, fs = waveform.Chirp(100e3, 130e3, 1.01e-3, "rect"), 61.3e3
    s = w.transmit(fs)
    t = (np.arange(len(s)) + 0.5) / fs - w.duration_s / 2
    assert np.allclose(s[:-1], np.exp(1j * np.pi * 30e3 / w.duration_s * t[:-1] ** 2), atol=1e-9)


# --- pitch and first return --------------------------------------------------------------------------------------------------

def direct(pitch, slope_n, slope_e, beam, z0=10.0, lo=20.0, hi=30.0):
    """Echo of both sides between two ranges: plain sum over small squares of a plane, without any part of the package's geometry."""
    d = 0.02
    p = math.radians(pitch)
    al = np.arange(-35, 35, d) + d / 2
    k = 0.8859 / math.radians(beam)
    a_db = ss.Water().absorption(445.0)
    n = np.array([-slope_e, -slope_n, 1.0]) / math.sqrt(1 + slope_e**2 + slope_n**2)
    out = []
    for sg in (-1, 1):
        ac = sg * (np.arange(0, 35, d) + d / 2)
        X, Y = np.meshgrid(ac, al)
        Z = slope_n * Y + slope_e * X - z0                                    # from the sonar to the ground
        r = np.sqrt(X**2 + Y**2 + Z**2)
        on = (r > lo) & (r <= hi)
        s = (Y * math.cos(p) + Z * math.sin(p)) / r                           # sine of the angle from the antenna normal
        near = on & (abs(s) < 1 / k)
        cosi = -(X * n[0] + Y * n[1] + Z * n[2])[near] / r[near]
        out.append((np.sinc(k * s[near]) ** 4 * cosi**2 * r[near] ** -4.0 * 10 ** (-0.2 * a_db * r[near])).sum() * d * d / n[2])
    return np.array(out)


@pytest.mark.parametrize("pitch,north,east", [(0, 0, 0), (20, 0, 0), (40, 0, 0), (-40, 0, 0), (20, 0.2, 0.1), (-20, 0.2, 0.1), (0, 0.3, 0.3), (10, -0.2, -0.2)])
def test_echo_of_a_pitched_sonar_agrees_with_a_direct_sum(pitch, north, east):
    ins = sonar(beam=3.0, samples=500)
    im = physics.render(flat(slope_north=north, slope_east=east), line(1, pitch=pitch), ins)
    r = im.slant_range
    got = im.expected_power[0][:, (r > 20) & (r <= 30)].sum(1)
    assert np.allclose(10 * np.log10(got / direct(pitch, north, east, 3.0)), 0, atol=0.02)


@pytest.mark.parametrize("pitch", [0, 10, 30, 60])
@pytest.mark.parametrize("fast", [False, True])
def test_no_echo_is_labelled_as_water(pitch, fast):
    im = ss.Simulator(sonar(beam=3.0, samples=1024, rng=100.0), engine="fast" if fast else "reference").simulate(flat(), line(2, 10.07, pitch))
    lit = im.expected_power > 0
    assert not (lit & (im.label == ss.UNKNOWN)).any() and not (lit & im.shadow).any()
    edge = (np.arange(1024) + 1) * 100 / 1024
    assert (im.first_return[..., None] - edge[None, None])[lit].max() < 100 / 1024 * 0.51     # a patch may start half a step early


def test_first_return_is_that_of_the_whole_beam():
    """20 degrees uphill, wide beam: the ground ahead is nearer than the ground abeam."""
    s = math.tan(math.radians(20))
    im = physics.render(flat(slope_north=s), line(1), sonar(beam=10.0))
    up, half = math.radians(20), math.asin(math.radians(10.0) / 0.8859 * 14 / 15)           # the outermost ray sits at 14/15 of the beam
    want = 10.0 * math.cos(up) / math.cos(up - half)
    assert im.first_return[0] == pytest.approx([want, want], abs=0.02)


def test_spreading_holds_below_one_metre():
    """Halving every length: 1/16 from r^4 and 1/4 of the area, so 4 times the power (absorption is negligible here).
    Far-field beam: the near field of an antenna does not shrink with the scene."""
    far = lambda **k: replace(sonar(**k), beam=replace(sonar(**k).beam, near_field=False))
    a = physics.render(flat(cell=0.01), line(1, z=0.4), far(samples=200, rng=1.0, pulse=5e-6)).expected_power[0].sum()
    b = physics.render(flat(cell=0.005), line(1, z=0.2), far(samples=200, rng=0.5, pulse=2.5e-6)).expected_power[0].sum()
    assert 10 * math.log10(b / a) == pytest.approx(20 * math.log10(2), abs=0.15)


def test_formulas_outside_their_range_warn():
    w = flat().world
    for water in (ss.Water(temperature_c=45), ss.Water(salinity=80), ss.Water(salinity=5)):
        with pytest.warns(UserWarning, match="water"):
            Scene(w, water=water)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Scene(w)

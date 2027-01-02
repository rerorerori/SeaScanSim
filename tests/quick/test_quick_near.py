"""The near field of the beam, on by default, against a sum over the elements of the antenna with exact distances."""
import math

import numpy as np
import pytest

import seascansim as ss
from seascansim import waveform

C, F = 1500.0, 445e3


def scene():
    w = ss.World(np.full((120, 120), -20.0), np.zeros((120, 120), np.uint8), 1.0, 0.0, 120.0)
    return ss.Scene(w, ss.Seabed(sediment_slope_deg=0.0), sound_speed=C)


def sonar(beam, **receiver):
    return ss.Instrument("n", waveform.ToneBurst(F, 5e-5), beam, ss.Receiver(**{"snr_db": None, **receiver}), ss.Recording(500, max_range_m=60.0))


def run(beam, engine="reference", pings=1, **receiver):
    n = pings
    track = ss.Trajectory(np.arange(n) * 0.2, np.full(n, 60.0), np.full(n, 60.0), np.full(n, -12.0), np.zeros(n))
    return ss.Simulator(sonar(beam, **receiver), engine=engine, normalize=False).simulate(scene(), track, seed=3)


def integral(r, beam_deg, near):
    """Two-way power over the track direction: every element at its own distance, or the far-field formula."""
    lam = C / F
    length = 0.8859 * lam / math.radians(beam_deg)
    x = np.linspace(-1, 1, 4001) * (3 * r * lam / length + length)
    if not near:
        return np.sum(np.sinc(length * x / np.hypot(r, x) / lam) ** 4) * (x[1] - x[0])
    el = (np.arange(800) + 0.5) / 800 * length - length / 2
    f = np.array([abs(np.exp(2j * np.pi / lam * (np.hypot(r, a - el) - r)).mean()) for a in x])
    return np.sum(f**4) * (x[1] - x[0])


@pytest.mark.parametrize("engine", ["reference", "fast"])
@pytest.mark.parametrize("beam", [0.21, 0.5])
def test_default_beam_agrees_with_a_sum_over_elements(beam, engine):
    a, b = run(ss.Beam(beam), engine), run(ss.Beam(beam, near_field=False), engine)
    for r in (12.0, 25.0, 50.0):
        k = int(np.argmin(abs(a.slant_range - r)))
        got = 10 * np.log10(a.expected_power[0, 1, k] / b.expected_power[0, 1, k])
        want = 10 * np.log10(integral(a.slant_range[k], beam, True) / integral(a.slant_range[k], beam, False))
        assert abs(got - want) < 0.05


@pytest.mark.parametrize("engine", ["reference", "fast"])
@pytest.mark.parametrize("near", [True, False])
def test_snr_means_the_echo_of_the_beam_in_use(engine, near):
    """Flat sand at 50 m: snr_db corrected for the angle (45 degrees in the definition) and nothing else."""
    im = run(ss.Beam(0.21, near_field=near), engine, snr_db=20.0, snr_range_m=50.0)
    k = int(np.argmin(abs(im.slant_range - 50.0)))
    r, cell = im.slant_range[k], im.slant_range[1] - im.slant_range[0]
    cos = 8.0 / r                                                 # Lambert: cos^2; length of ground per cell: cell / sin
    angle = 10 * np.log10(cos**2 / math.sqrt(1 - cos**2) / (0.5 * 2**0.5))
    ov = ss.physics.signal_samples(max(1, math.ceil(cell / (C * 5e-5 / 2 / 1.5))), ss.waveform.ToneBurst(F, 5e-5))
    snr = 10 * np.log10(im.expected_power[0, 1, k] / ov / im.meta["noise_power"])
    assert abs(snr - angle - 20.0) < 0.1


def test_beams_left_in_the_far_field_are_right_from_the_first_metre_on():
    """The widest antenna without a near field, L^2 / wavelength = 0.1 m, against the sum over its elements at 0.3 m, where the engine starts."""
    lam = C / F
    beam = math.degrees(0.8859 * lam / math.sqrt(0.1 * lam))
    assert abs(10 * math.log10(integral(0.3, beam, True) / integral(0.3, beam, False))) < 0.06


def test_wide_beams_have_no_near_field():
    for beam in (10.0, 40.0, 60.0, 170.0):                         # 51 degrees and more once stopped with an overflow
        assert not ss.Beam(beam).has_near_field(C / F)
        a = run(ss.Beam(beam)).expected_power
        assert a.sum() > 0 and np.array_equal(a, run(ss.Beam(beam, near_field=False)).expected_power)
        assert np.allclose(a, run(ss.Beam(beam), "fast").expected_power, rtol=1e-4)


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_movement_needs_a_narrow_beam(engine):
    track = ss.Trajectory(np.zeros(1), np.full(1, 60.0), np.full(1, 60.0), np.full(1, -12.0), np.zeros(1))
    move = ss.Experimental(in_ping=ss.InPing(True, False, False))
    with pytest.raises(ValueError, match="narrower"):
        ss.Simulator(sonar(ss.Beam(60.0)), mode="experimental", experimental=move, engine=engine).simulate(scene(), track)


def test_setting():
    with pytest.raises(ValueError, match="near_field"):
        ss.Beam(0.3, near_field="no")
    for near in (True, False):
        ins = ss.from_profile("klein_3000h_445", alternative=("pulse_us",), snr_db=None, near_field=near)
        assert ins.beam.near_field is near

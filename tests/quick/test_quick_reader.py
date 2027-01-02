"""Errors found by a reader of the code: wide moving beams, turning sonars, far echoes, the place of an output sample.
From "custom" on: a third reading, with combinations of settings that no test had covered."""
import math
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest

import seascansim as ss
from seascansim import aperture, physics, waveform
from seascansim.profiles import MissingValue, Profile
from seascansim.xtf import write_xtf

C = 1500.0
ENGINES = ("reference", "fast")


def flat(n=120, h=10.0, cell=1.0):
    return ss.Scene(ss.World(np.full((n, n), -h, "f4"), np.zeros((n, n), np.uint8), cell, -n / 2 * cell, n / 2 * cell),
                    ss.Seabed(sediment_slope_deg=0.0), sound_speed=C)


def sonar(beam=3.0, freq=445e3, samples=300, rng=30.0, wave=None):
    return ss.Instrument("a", wave or waveform.ToneBurst(freq, 1e-4), ss.Beam(beam, near_field=False), ss.Receiver(snr_db=None),
                         ss.Recording(samples, max_range_m=rng))


def track(n=2, **kw):
    return ss.Trajectory(np.arange(n) * 0.2, kw.pop("x", 0.0), 0.0, 0.0, kw.pop("heading", 0.0), kw.pop("pitch", 0.0))


def run(sc, ins, tr, engine, exp=None, **kw):
    return ss.Simulator(ins, engine=engine, mode="experimental" if exp else "physics", experimental=exp, normalize=False, **kw).simulate(sc, tr, 1)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("beam", [36.0, 42.0, 47.0])
def test_wide_beam_with_movement_equals_the_still_one(beam, engine):
    ins = sonar(beam, samples=30, wave=waveform.ToneBurst(445e3, 2e-3))
    t = time.time()
    got = run(flat(), ins, track(), engine, ss.Experimental(in_ping=ss.InPing())).expected_power[:, :, 12:28].mean((0, 1))
    assert time.time() - t < 20                                   # took minutes, or never ended
    want = run(flat(), ins, track(), engine).expected_power[:, :, 12:28].mean((0, 1))
    assert np.abs(10 * np.log10(got / want)).max() < 0.1


def likeness(g):
    return abs(np.vdot(g[0], g[1])) / np.linalg.norm(g[0]) / np.linalg.norm(g[1])


def by_integral(r, turn, lam, length):
    """Field correlation of two pings at one place, turned against each other."""
    m, w = aperture.kernel(r, 0.0, lam, length, n=2000)
    return abs((abs(w) ** 2 * np.exp(4j * np.pi / lam * turn * m)).sum()) / (abs(w) ** 2).sum()


@pytest.mark.parametrize("freq", [445e3, 900e3])
@pytest.mark.parametrize("deg", [0.05, 0.1, 1.0, 2.387, 3.0, 4.829, 30.0])
def test_speckle_of_a_turned_beam(freq, deg):
    lam = C / freq
    length, a = ss.Beam(0.21).aperture(lam), math.radians(deg)
    sp = aperture.Speckle(np.zeros(2), np.array([0.0, 50.0]), np.zeros((2, 1)), np.array([[0.0], [a]]), lam, length, "uniform", 0)
    _, g = next(sp.draw(np.zeros(8000, int)))
    assert likeness(g) == pytest.approx(by_integral(math.sqrt(0.3 * 50.0), a, lam, length), abs=0.04)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("deg, inside", [(0.03, True), (0.1, True), (0.03, False), (0.1, False), (5.0, False)])
def test_slow_turn_changes_the_speckle(deg, inside, engine):
    ins = sonar(0.21, samples=2400, rng=60.0, wave=waveform.ToneBurst(445e3, 5e-5))
    exp = ss.Experimental(overlap_speckle=True, in_ping=ss.InPing() if inside else None)
    im = run(flat(160), ins, track(heading=np.array([0.0, deg])), engine, exp, numerics=ss.Numerics(5))
    k = np.asarray(im.slant_range) > 30
    p = np.asarray(im.amplitude, float)[:, 1, k] ** 2 / im.expected_power[:, 1, k]
    want = np.mean([by_integral(r, math.radians(deg) * 0.97, C / 445e3, ins.beam.aperture(C / 445e3)) ** 2 for r in (34, 44, 54)])
    assert np.corrcoef(p)[0, 1] == pytest.approx(want, abs=0.12)


def test_speckle_follows_the_phase_centre():
    """Ping 0 stands still, ping 1 moves 0.4 m before the echo is back. Direct sum over the antenna: 0.751."""
    lam, edges = C / 445e3, np.array([90.0, 110.0])
    tr = ss.Trajectory(np.array([0.0, 1.0, 2.0]), 0.0, np.array([0.0, 0.0, 3.0]), 0.0, 0.0, 0.0)
    x = physics.phase_centres(tr, ss.InPing(), edges, C)
    rb = math.sqrt(90 * 110)
    assert x[:, 0] == pytest.approx([0.0, 3 * rb / C, 3 + 3 * rb / C])
    sp = aperture.Speckle(x[:2], edges, np.array([[0.0], [6 * rb / C]]), np.zeros((2, 1)), lam, 0.8, "uniform", 0)
    assert likeness(next(sp.draw(np.zeros(20000, int)))[1]) == pytest.approx(0.751, abs=0.03)


def test_kernel_close_to_the_antenna():
    lam, length, r = C / 445e3, 0.815, math.sqrt(1.2)
    m, w = aperture.kernel(r, 0.0, lam, length)
    m1, w1 = aperture.kernel(r, 0.0, lam, length, n=1600)
    w1 = np.interp(m, m1, w1.real) + 1j * np.interp(m, m1, w1.imag)
    assert abs(np.vdot(w, w1)) / np.linalg.norm(w) / np.linalg.norm(w1) > 0.99


@pytest.mark.parametrize("engine", ENGINES)
def test_far_ground_is_not_shadow(engine):
    im = run(flat(100, cell=13.0), sonar(0.5, 900e3, 300, 600.0), track(1), engine)
    far = np.asarray(im.slant_range) > 20
    assert not im.shadow[..., far].any() and (im.label[..., far] == ss.SEDIMENT).all() and np.isfinite(im.x[..., far]).all()


@pytest.mark.parametrize("sub", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("wave, later", [(waveform.ToneBurst(445e3, 4e-3), 1.5), (waveform.ToneBurst(445e3, 4.4e-3, "hann"), 1.65),
                                         (waveform.Chirp(444.6e3, 445.4e3, 20e-3), 0.0)])
def test_output_sample_lies_in_the_middle_of_its_cell(wave, later, sub):
    """One cell with echo. A chirp comes back around the middle of it, a tone burst half a pulse length later."""
    c = C
    power = np.zeros((1, 1, 64 * sub))
    power[..., 30 * sub:31 * sub] = 1 / sub
    ov = physics.signal_samples(sub, wave)
    fs = ov / (2 / c)
    delay, p = wave.response(fs)
    m = 4096
    first, spec = physics.output_grid(ov, wave, np.fft.fft(p, m))
    lead = int(round(-delay[0] * fs))
    v = np.repeat(power[0, 0], ov // sub) * sub / ov
    one = np.fft.ifft(spec)                                       # mean power out = energy in, convolved with |pulse|^2
    out = np.fft.ifft(np.fft.fft(v, m) * np.fft.fft(abs(one) ** 2)).real
    out = np.roll(out, -lead)[first:first + 64 * ov:ov]
    r = np.arange(64) + 0.5
    assert (out * r).sum() / out.sum() == pytest.approx(30.5 + later, abs=0.02)


def test_xtf_time_is_rounded(tmp_path):
    tr = ss.Trajectory(np.array([0.0, 0.234, 0.996]), 0.0, np.arange(3.0), 0.0, 0.0)
    im = run(flat(), sonar(samples=32), tr, "fast")
    write_xtf(tmp_path / "a.xtf", im, tr, C, 445.0)
    b = (tmp_path / "a.xtf").read_bytes()
    size = (len(b) - 1024) // 3
    assert [tuple(b[1024 + i * size + 20:1024 + i * size + 22]) for i in range(3)] == [(0, 0), (0, 23), (1, 0)]


@pytest.mark.parametrize("kw, warns", [(dict(temperature_c=-3.0), True), (dict(depth_m=9000.0), True), (dict(salinity=29.0), True),
                                       (dict(temperature_c=-2.0, salinity=30.0, depth_m=8000.0), False)])
def test_water_outside_the_formula_warns(kw, warns):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ss.Scene(flat(8).world, water=ss.Water(**kw))
    assert bool(seen) == warns


def test_a_line_in_parts_needs_its_reach():
    from seascansim.fast.engine import render_fast
    with pytest.raises(ValueError, match="fixed_far_m"):
        render_fast(ss, flat(), track(1), sonar(samples=30), experimental=ss.Experimental(range_ambiguity=True), stream_state={})


def test_shared_ground_belongs_to_one_scene():
    from seascansim.fast.engine import PrecomputedSession
    first = PrecomputedSession(ss, flat(), sonar(samples=30))
    PrecomputedSession(ss, flat(), sonar(samples=40), shared_ground=first.ground)
    with pytest.raises(ValueError, match="another"):
        PrecomputedSession(ss, flat(), sonar(freq=200e3, samples=30), shared_ground=first.ground)


def test_device_random_numbers_do_not_depend_on_the_batch():
    import torch

    from seascansim.fast.rng import COMP_NOISE, COMP_SPECKLE, draw_on_device
    draw = lambda p, kind: draw_on_device(0, np.array(p), 0, 0, 4000, kind, torch.device("cpu"), torch.float64)
    a = draw([0, 1, 2], COMP_SPECKLE)
    assert torch.equal(a[2], draw([2], COMP_SPECKLE)[0]) and (a.abs() ** 2).mean() == pytest.approx(1, abs=0.03)
    assert likeness(torch.stack([a[0], draw([0], COMP_NOISE)[0]]).numpy()) < 0.06


def custom(**kw):
    known = dict(frequency_khz=445.0, beam_deg=0.3, pulse_us=50.0, samples=1024, max_range_m=100.0, **kw)
    return Profile("custom", "Custom", "documented", "", {k: {"value": v, "status": "unknown" if v is None else "documented",
                                                                 "source": "" if v is None else "data sheet"} for k, v in known.items()}, {})


def test_unknown_noise_is_not_silence():
    with pytest.raises(MissingValue, match="noise"):
        ss.from_profile(custom(snr_db=None))
    assert ss.from_profile(custom(snr_db=None), snr_db=None).receiver.snr_db is None


def test_fixed_interval_takes_no_range():
    assert ss.from_profile(custom(snr_db=40.0, sample_us=50.0), max_range_m=None).recording.sample_s == pytest.approx(50e-6)


def test_every_drawn_number_is_recorded():
    from seascansim import randomized
    from seascansim.motion import random_yaw
    d = next(d for d in (randomized.draw(0, k, 5.0) for k in range(20)) if d.values["motion"])
    again = random_yaw(7.0, d.values["yaw_rms_deg"], corner_hz=d.values["yaw_corner_hz"], seed=d.values["yaw_seed"])
    assert np.array_equal(again.yaw_deg, d.experimental.in_ping.yaw_deg)


@pytest.mark.parametrize("engine", ENGINES)
def test_noise_power_and_echo_compare(engine):
    ins = ss.Instrument("a", waveform.ToneBurst(445e3, 3e-5), ss.Beam(0.3, near_field=False), ss.Receiver(snr_db=20.0, snr_range_m=50.0),
                        ss.Recording(256, max_range_m=80.0))
    im = run(flat(200, 50 / 2**0.5), ins, track(1), engine)
    k = np.argmin(abs(im.slant_range - 50))
    assert 10 * np.log10(im.expected_power[0, 1, k] / im.meta["signal_samples"] / im.meta["noise_power"]) == pytest.approx(20.0, abs=0.15)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pitch, roll", [(25.0, 0.0), (-25.0, 0.0), (0.0, 10.0)])
def test_vertical_beam_follows_pitch_and_roll(pitch, roll, engine):
    beam = ss.Beam(0.5, 30.0, 25.0, near_field=False)
    tr = ss.Trajectory(np.zeros(1), 0.0, 0.0, 0.0, 0.0, pitch, roll)
    with_beam, without = (run(flat(), replace(sonar(samples=200, rng=40.0), beam=b), tr, engine).expected_power[0]
                          for b in (beam, ss.Beam(0.5, near_field=False)))
    r = (np.arange(200) + 0.5) * 0.2
    use = r > 15
    down = np.degrees(np.arcsin(10 / math.cos(math.radians(pitch)) / r[use]))
    for side, sign in ((0, 1), (1, -1)):
        got = 10 * np.log10(with_beam[side, use] / without[side, use])
        assert np.abs(got - beam.vertical_db(down + sign * roll)).max() < 0.1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("f0, f1", [(400e3, 440e3), (440e3, 400e3)])
def test_chirp_arrives_at_its_range(f0, f1, engine):
    wave = waveform.Chirp(f0, f1, 4e-3)                           # as long as 3 m of range
    assert wave.bandwidth_hz == 40e3
    im = run(flat(h=20.0), sonar(samples=256, rng=60.0, wave=wave), track(1), engine)
    assert im.slant_range[np.argmax(im.amplitude[0], axis=-1)] == pytest.approx(20.0, abs=1.5)


def test_echo_of_the_previous_ping_passes_every_batch():
    from seascansim.fast.engine import render_fast
    n, old = 34, ss.Experimental(range_ambiguity=True)
    tr = ss.Trajectory(np.arange(n) * 80.0 / C, 0.0, 0.0, 0.0, 0.0)
    for im in (physics.render(flat(h=20.0), tr, sonar(samples=60), experimental=old),
               render_fast(ss, flat(h=20.0), tr, sonar(samples=60), experimental=old, chunk_pings=8)):
        late = im.expected_power[1:, :, 5:35].sum((1, 2))         # water column: only ground seen by the ping before
        assert late.min() > 0 and np.allclose(late, late[0], rtol=1e-4)


@pytest.mark.parametrize("engine", ENGINES)
def test_spreading_gain_is_40_log_r(engine):
    a, b = (run(flat(), replace(sonar(samples=200), receiver=ss.Receiver(snr_db=None, tvg=g)), track(1), engine) for g in ("none", "spreading"))
    use = a.slant_range > 12
    gain = 20 * np.log10(b.amplitude * b.meta["scale"] / (a.amplitude * a.meta["scale"]))[..., use]
    assert np.abs(gain - 40 * np.log10(a.slant_range[use])).max() < 1e-2


@pytest.mark.parametrize("engine", ENGINES)
def test_lever_arm_moves_forward_with_pitch(engine):
    im = run(flat(), replace(sonar(samples=100), lever_m=(0.0, 0.0, 2.0)), track(1, pitch=10.0), engine)
    low = 10 - 2 * math.cos(math.radians(10))
    ahead = im.y[0, 1, 60:] - low * math.tan(math.radians(10)) * np.array([-1, 1])[:, None]
    assert min(np.abs(a - 2 * math.sin(math.radians(10))).max() for a in ahead) < 0.05


def test_uint_recorder_sets_its_own_level():
    assert np.all(ss.Recording(100, max_range_m=50.0, number_format="uint").store(np.full((1, 2, 100), 0.25)) == 300)

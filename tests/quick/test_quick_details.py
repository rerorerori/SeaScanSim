"""Small rules that a picture does not show: pulse direction, noise level, number format, time stamps, positions, seeds."""
import struct
from datetime import datetime, timedelta

import numpy as np
import pytest

import seascansim as ss
from seascansim import physics, surface, xtf
from seascansim.waveform import WINDOWS, Chirp, ToneBurst

QUIET = dict(sediment_slope_deg=0.0, rock_strength_from_depth=False, rock_strength_db=-100.0)


@pytest.mark.parametrize("window", sorted(WINDOWS))
def test_sweep_direction_does_not_matter(window):
    fs = 400e3
    up, down = (Chirp(f0, f1, 4e-3, window).response(fs) for f0, f1 in ((114e3, 126e3), (126e3, 114e3)))
    assert np.allclose(abs(up[1]), abs(down[1]), atol=1e-9) and np.array_equal(up[0], down[0])
    for delay, p in (up, down):
        assert abs(delay[abs(p).argmax()]) <= 1 / fs and (abs(p) ** 2)[abs(delay) < 2 / 12e3].sum() > 0.85     # compressed, at delay 0


@pytest.mark.parametrize("pulse", [ToneBurst(445e3, 60e-6), ToneBurst(445e3, 60e-6, "hann"), Chirp(114e3, 126e3, 2e-3), Chirp(126e3, 114e3, 2e-3, "rect")],
                         ids=["tone", "tone_hann", "chirp_hann", "chirp_rect_down"])
def test_noise_has_the_stated_power_for_every_pulse(pulse):
    n = 60
    w = ss.World(np.full((60, 60), -60.0, "f4"), np.zeros((60, 60), "u1"), 2.0, 0.0, 120.0)
    line = ss.Trajectory(np.arange(n) * 0.2, np.full(n, 60.0), np.full(n, 60.0), np.full(n, -10.0), np.zeros(n))
    ins = ss.Instrument("n", pulse, ss.Beam(1.0, None, 0.0), ss.Receiver(20.0), ss.Recording(200, max_range_m=40.0))     # no echo before 50 m
    im = ss.Simulator(ins, numerics=ss.Numerics(3), normalize=False).simulate(ss.Scene(w, ss.Seabed(**QUIET)), line, 4, 0, "cpu")
    assert 10 * np.log10(((im.amplitude.astype(float) * im.meta["scale"]) ** 2).mean() / float(np.mean(im.meta["noise_power"]))) == pytest.approx(0.0, abs=0.25)


def test_absorption_uses_every_property_of_the_water():
    boric = lambda ph: ss.Water(ph=ph).absorption(2.0) - ss.Water(ph=0.0).absorption(2.0)              # the only part with pH
    assert boric(8.3) / boric(7.7) == pytest.approx(10 ** (0.78 * 0.6), rel=1e-6)
    for other in (dict(temperature_c=5.0), dict(salinity=30.0), dict(depth_m=1000.0), dict(ph=7.7)):
        assert abs(ss.Water(**other).absorption(100.0) / ss.Water().absorption(100.0) - 1) > 1e-4, other


def test_reliefs_of_one_seed_are_independent():
    t = surface.Terrain(ss.Seabed(sediment_slope_deg=5.0), 3, "cpu")
    a, b = t.rock.double(), t.sediment.double()
    fa, fb = (np.fft.rfft2((v - v.mean()).numpy())[1:60, 1:60] for v in (a, b))
    assert abs(np.mean(np.exp(1j * (np.angle(fa) - np.angle(fb))))) < 0.1                            # phases of the long waves
    other = surface.Terrain(ss.Seabed(sediment_slope_deg=5.0), 4, "cpu")
    assert abs(np.corrcoef(a.ravel(), other.rock.double().ravel())[0, 1]) < 0.2


@pytest.mark.parametrize("times", [[0.0, 0.1, 0.2, 0.3], [0.0, 0.3, 0.4, 0.9], [0.0, 1.0]])
def test_motion_continues_with_the_last_speed(times):
    tk = np.array(times)
    t = np.linspace(tk[-1], tk[-1] + 2 * (tk[-1] - tk[-2]), 7)
    assert np.allclose(physics._at(t, tk, 5 + 2.5 * tk), 5 + 2.5 * t)
    v = np.r_[np.zeros(len(tk) - 1), 1.0]                          # only the last step moves
    assert np.allclose(physics._at(t, tk, v), 1 + (t - tk[-1]) / (tk[-1] - tk[-2]))


def test_integers_are_scaled_by_the_median_and_cut():
    rec = ss.Recording(6, max_range_m=10.0, number_format="uint", bits=12, uint_median=300.0)
    a = np.array([[[0.0, 0.0, 0.0, 1.0, 3.0, 1000.0]], [[0.0, 0.0, 0.0, 1.5, 2.5, 40.0]]])            # median of the numbers above 0: 2.75
    want = np.minimum(np.floor(a * 300 / 2.75), 4095)
    assert np.array_equal(rec.store(a), want) and want.max() == 4095 and (want[a == 0] == 0).all()
    assert np.array_equal(rec.store(a, fixed=True), np.minimum(np.floor(a * 300), 4095))


def test_xtf_time_stamps_over_midnight(tmp_path):
    n, start = 9, datetime(2024, 12, 31, 23, 59, 58, 500000)
    w = ss.World(np.full((60, 60), -20.0, "f4"), np.zeros((60, 60), "u1"), 1.0, 0.0, 60.0)
    line = ss.Trajectory(np.arange(n) * 0.5, np.full(n, 30.0), 20 + np.arange(n) * 0.5, np.full(n, -10.0), np.zeros(n))
    ins = ss.Instrument("x", ToneBurst(445e3, 60e-6), ss.Beam(1.0, None, 0.0), ss.Receiver(None), ss.Recording(32, max_range_m=20.0))
    im = ss.Simulator(ins, numerics=ss.Numerics(3)).simulate(ss.Scene(w, ss.Seabed(**QUIET)), line, 0, 0, "cpu")
    path = tmp_path / "a.xtf"
    xtf.write_xtf(path, im, line, sound_speed_m_s=1500.0, frequency_khz=445.0, start=start)
    data, at, got = path.read_bytes(), 1024, []
    while at < len(data):
        assert struct.unpack_from("<H", data, at)[0] == 0xFACE
        got.append(struct.unpack_from("<HBBBBBBH", data, at + 14))
        at += struct.unpack_from("<I", data, at + 10)[0]
    when = [start + timedelta(seconds=0.5 * i) for i in range(n)]
    assert got == [(q.year, q.month, q.day, q.hour, q.minute, q.second, q.microsecond // 10000, q.timetuple().tm_yday) for q in when]
    assert {g[-1] for g in got} == {366, 1}


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_positions_lie_at_the_range_of_their_cell(engine):
    """Also where part of a cell is hidden: hidden ground must not pull the position away."""
    x = (np.arange(240) + 0.5) * 0.5
    ground = -50 + 3 * np.exp(-((x - 85) / 2.5) ** 2) + 1.5 * np.exp(-((x - 100) / 1.5) ** 2)
    w = ss.World(np.tile(ground, (240, 1)).astype("f4"), np.zeros((240, 240), "u1"), 0.5, 0.0, 120.0)
    line = ss.Trajectory(*(np.array([v]) for v in (0.0, 60.0, 60.0, -38.0, 0.0)))
    ins = ss.Instrument("p", ToneBurst(445e3, 60e-6), ss.Beam(0.3, None, 0.0), ss.Receiver(None), ss.Recording(75, max_range_m=60.0))
    im = ss.Simulator(ins, numerics=ss.Numerics(5), engine=engine, normalize=False).simulate(ss.Scene(w, ss.Seabed(**QUIET)), line, 0, 0, "cpu")
    gx, gy = im.x[0, 1].astype(float), im.y[0, 1].astype(float)
    lit = np.isfinite(gx)
    assert im.shadow[0, 1].any() and lit.sum() > 30
    far = np.sqrt((gx - 60) ** 2 + (gy - 60) ** 2 + (-38 - np.interp(gx, x, ground)) ** 2)
    assert abs(far - im.slant_range)[lit].max() < 0.5 * 0.8 + 0.05                                   # half a cell

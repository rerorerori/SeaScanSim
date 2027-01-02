"""Fast closed-form receiver, speckle, SNR, TVG, waveform, recording, lever-arm, and near-field tests."""

from __future__ import annotations

import math
import pathlib
import tempfile

import numpy as np
import pytest

import seascansim as ss
from seascansim import aperture, waveform, xtf

trapezoid = getattr(np, "trapezoid", None) or np.trapz              # NumPy before 2.0


def _flat(n=100, cell_m=2.0, z0=-50.0):
    w = ss.World(np.full((n, n), z0, np.float32), np.zeros((n, n), np.uint8), cell_m, 0.0, n * cell_m)
    sb = ss.Seabed(sediment_slope_deg=0.0, rock_strength_from_depth=False, mixed_rock_fraction=0.0)
    return ss.Scene(w, seabed=sb, water=ss.Water(), sound_speed=1500.0)


@pytest.mark.parametrize("looks", [1, 4])
def test_speckle_gamma_variance(looks):
    sc = _flat()
    n_p = 40
    tr = ss.Trajectory(np.arange(n_p) * 0.2, np.full(n_p, 100.0), np.full(n_p, 100.0),
                       np.full(n_p, -35.0), np.zeros(n_p))
    ins = ss.Instrument(name="sp", waveform=waveform.ToneBurst(445e3, 5e-6), beam=ss.Beam(0.3, None, 0.0),
                        recording=ss.Recording(max_range_m=70.0, samples=128), receiver=ss.Receiver(snr_db=None, looks=looks))
    im = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc, tr, 123, 0, "cpu")
    m = (im.slant_range >= 22.0) & (im.slant_range <= 65.0)
    x = (im.amplitude[:, :, m].astype(np.float64) ** 2) / np.maximum(im.expected_power[:, :, m], 1e-30)
    x = x.ravel() / np.mean(x)
    assert abs(float(np.var(x)) - 1.0 / looks) <= 0.12


def test_snr_and_tvg_exact():
    sc = _flat(n=140, cell_m=2.0, z0=-100.0)
    H = 50.0 / math.sqrt(2.0)
    tr = ss.Trajectory(np.arange(30) * 0.2, np.full(30, 140.0), np.full(30, 140.0),
                       np.full(30, -100.0 + H), np.zeros(30))
    ins = ss.Instrument(name="sn", waveform=waveform.ToneBurst(445e3, 30e-6), beam=ss.Beam(0.3, None, 0.0),
                        recording=ss.Recording(max_range_m=70.0, samples=128), receiver=ss.Receiver(snr_db=20.0, snr_range_m=50.0, tvg="none"))
    im = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc, tr, 42, 0, "cpu")
    k45 = int(np.argmin(np.abs(im.slant_range - 50.0)))
    near = (im.slant_range > 40.0) & (im.slant_range < 65.0)       # every cell as an estimate of the one at 50 m: 2700 values
    mean = im.expected_power[:, :, near] / im.expected_power[:, :, k45, None]
    snr_meas = 10.0 * math.log10(float(np.mean(im.meta["clean_power"][:, :, near] / mean)) / float(im.meta["noise_power"]))
    assert abs(snr_meas - 20.0) <= 0.35

    # TVG full + gain_slope deterministic check
    tr1 = ss.Trajectory(np.array([0.0]), np.array([140.0]), np.array([140.0]), np.array([-100.0 + H]), np.array([0.0]))
    ins_tvg = ss.Instrument(name="tvg", waveform=waveform.ToneBurst(445e3, 30e-6), beam=ss.Beam(0.3, None, 0.0),
                            recording=ss.Recording(max_range_m=70.0, samples=128), receiver=ss.Receiver(snr_db=None, tvg="full", gain_slope_db_m=0.1))
    ins_0 = ss.Instrument(name="tvg0", waveform=waveform.ToneBurst(445e3, 30e-6), beam=ss.Beam(0.3, None, 0.0),
                          recording=ss.Recording(max_range_m=70.0, samples=128), receiver=ss.Receiver(snr_db=None, tvg="none", gain_slope_db_m=0.0))
    im0 = ss.Simulator(ins_0, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc, tr1, 7, 0, "cpu")
    im1 = ss.Simulator(ins_tvg, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc, tr1, 7, 0, "cpu")
    r = im0.slant_range; m = (r >= 40.0) & (im0.amplitude[0, 1] > 1e-10)
    alpha = sc.water.absorption(445.0)
    exp_db = 40.0 * np.log10(r[m]) + 2.0 * alpha * r[m] + 0.1 * r[m] - 40.0 * math.log10(50.0)
    got_db = 20.0 * np.log10(im1.amplitude[0, 1, m] / im0.amplitude[0, 1, m])
    assert float(np.max(np.abs(got_db - exp_db))) <= 1e-3


def test_waveforms_recording_and_near_field():
    # Chirp Hann vs Rect width & unit energy
    for win, k_w in (("rect", 0.886), ("hann", 1.44)):
        wf = waveform.Chirp(114e3, 126e3, 4e-3, window=win)
        fs = 12e3 * 32.0
        _, p = wf.response(fs)
        assert abs(float(np.sum(np.abs(p) ** 2)) - 1.0) <= 1e-5
        above = np.flatnonzero(np.abs(p) >= np.abs(p).max() / math.sqrt(2.0))
        w_meas = (above[-1] - above[0]) / fs
        assert abs(w_meas - k_w / 12e3) / (k_w / 12e3) <= 0.08

    # Recording uint clamping & block accuracy
    rng = np.random.default_rng(1)
    x = rng.exponential(1.0, size=(4, 2, 64))
    y_u = ss.Recording(max_range_m=75.0, samples=64, number_format="uint", bits=12).store(x, fixed=True)
    assert y_u.min() >= 0 and y_u.max() <= 4095 and np.all(y_u == np.floor(y_u))
    y_b = ss.Recording(max_range_m=75.0, samples=64, number_format="block", bits=12).store(x, fixed=True)
    assert float(np.max(np.abs(y_b - x) / np.maximum(x.max(-1, keepdims=True), 1e-30))) <= 2e-3

    # Near-field Fresnel vs direct sum
    sc = _flat()
    H, L, f_khz = 10.0, 0.6, 445.0
    lam = 1500.0 / (f_khz * 1e3)
    tr = ss.Trajectory(np.array([0.0]), np.array([100.0]), np.array([100.0]), np.array([-50.0 + H]), np.array([0.0]))
    ins = ss.Instrument(name="nf", waveform=waveform.ToneBurst(f_khz * 1e3, 40e-6), beam=ss.Beam(0.3, None, 0.0),
                        recording=ss.Recording(max_range_m=50.0, samples=100), receiver=ss.Receiver(snr_db=None))
    im = ss.Simulator(ins, mode="experimental", experimental=ss.Experimental(near_field_beam=True, antenna_m=L),
                      numerics=ss.Numerics(21, 1), normalize=False).simulate(sc, tr, 0, 0, "cpu")
    k = 40; r_t = float(im.slant_range[k]); dr = 0.5
    th = math.asin(lam / L); half = r_t * math.tan(th) + 0.75 * L
    xs = np.linspace(-half, half, 401); u_el, a_el = aperture.weights(L, "uniform", n=200)
    f_ind = (a_el[None, :] * np.exp(1j * math.pi / (lam * r_t) * (xs[:, None] - u_el[None, :]) ** 2)).sum(1) / a_el.sum()
    p_ind = (H / r_t) ** 2 * (r_t / math.sqrt(r_t**2 - H**2)) * dr * float(trapezoid(np.abs(f_ind) ** 4, xs)) * (r_t**-4) * 10 ** (-2 * sc.water.absorption(f_khz) * r_t / 10)
    assert abs(10.0 * math.log10(float(im.expected_power[0, 1, k]) / p_ind)) <= 0.15


def test_lever_arm_and_xtf_roundtrip():
    sc = _flat()
    tr = ss.Trajectory(np.array([0.0, 0.2]), np.array([100.0, 100.0]), np.array([100.0, 100.4]),
                       np.array([-35.0, -35.0]), np.array([0.0, 0.0]), pitch=5.0, roll=6.0)
    ins = ss.Instrument(name="lv", waveform=waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=60.0, samples=128), receiver=ss.Receiver(snr_db=None), lever_m=(0.5, -0.4, 0.8))
    im = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=True).simulate(sc, tr, 1, 0, "cpu")
    # Exact altitude with lever_m=(0.5, -0.4, 0.8), pitch=5, roll=6
    pr, rr = math.radians(5.0), math.radians(6.0)
    d1 = -0.4 * math.sin(rr) + 0.8 * math.cos(rr)
    d2 = -0.5 * math.sin(pr) + d1 * math.cos(pr)
    assert abs(float(im.altitude[0]) - (15.0 - d2)) <= 1e-4

    # XTF write + pyxtf readback
    pyxtf = pytest.importorskip("pyxtf")
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "line.xtf"
        xtf.write_xtf(str(p), im, tr, sound_speed_m_s=1500.0, frequency_khz=445.0)
        _, pkts = pyxtf.xtf_read(str(p))
        sp = pkts[pyxtf.XTFHeaderType.sonar]
        assert len(sp) == 2 and len(sp[0].data[0]) == 128
        assert abs(float(sp[0].ping_chan_headers[0].SlantRange) - 60.0) <= 0.5

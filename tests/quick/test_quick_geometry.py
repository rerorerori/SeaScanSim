"""Fast closed-form geometry, propagation, beam, slope, shadow, and class tests (reference + fast)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import seascansim as ss
from seascansim import physics

trapezoid = getattr(np, "trapezoid", None) or np.trapz              # NumPy before 2.0

SINC4_INT = float(trapezoid(np.sinc(np.linspace(-1.0, 1.0, 4001)) ** 4, np.linspace(-1.0, 1.0, 4001)))


def _scene(z, cls, cell_m=1.0, c=1500.0, fslope=(0.09, 0.55, 0.18, -0.14)):
    w = ss.World(z.astype(np.float32), cls.astype(np.uint8), cell_m, 0.0, z.shape[0] * cell_m)
    sb = ss.Seabed(sediment_slope_deg=0.0, rock_strength_from_depth=False, rock_strength_db=-100.0,
                   mixed_rock_fraction=0.0, frequency_slope=fslope)
    return ss.Scene(world=w, seabed=sb, water=ss.Water(), sound_speed=c)


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_flat_seabed_closed_form_and_absorption(engine):
    n = 160; z = np.full((n, n), -50.0, np.float32); cls = np.zeros((n, n), np.uint8)
    H, Rmax, ns, f_khz, bh = 15.0, 75.0, 150, 445.0, 0.30
    dr = Rmax / ns
    sc = _scene(z, cls)
    tr = ss.Trajectory(np.array([0.0]), np.array([80.0]), np.array([80.0]), np.array([-50.0 + H]), np.array([0.0]))
    ins = ss.Instrument(name="t", waveform=ss.waveform.ToneBurst(f_khz * 1e3, 40e-6), beam=ss.Beam(bh, None, 0.0, near_field=False),
                        recording=ss.Recording(max_range_m=Rmax, samples=ns), receiver=ss.Receiver(snr_db=None))
    im = ss.Simulator(ins, numerics=ss.Numerics(15, 1), normalize=False, engine=engine).simulate(sc, tr, 0, 0, "cpu")
    alpha = sc.water.absorption(f_khz)
    sin_null = math.radians(bh) / 0.8859
    for r_target in (25.0, 45.0, 65.0):
        k = int(round(r_target / dr))
        rk = float(im.slant_range[k])
        p_exp = (H**2 * sin_null * SINC4_INT * dr) / (rk**4 * math.sqrt(rk**2 - H**2)) * (10.0 ** (-2.0 * alpha * rk / 10.0))
        p_got = float(im.expected_power[0, 1, k])
        err_db = abs(10.0 * math.log10(p_got / p_exp))
        assert err_db <= 0.12, f"{engine} r={rk:.1f}m err={err_db:.4f} dB"
    assert abs(float(im.first_return[0, 1]) - H) <= 0.25


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_vertical_beam_tilt_and_floor(engine):
    n = 160; z = np.full((n, n), -50.0, np.float32); cls = np.zeros((n, n), np.uint8)
    H, Rmax, ns, bv, tilt, fl = 14.0, 75.0, 150, 40.0, 15.0, -40.0
    sc = _scene(z, cls)
    tr = ss.Trajectory(np.array([0.0]), np.array([80.0]), np.array([80.0]), np.array([-50.0 + H]), np.array([0.0]))
    wf = ss.waveform.ToneBurst(445e3, 40e-6); rec = ss.Recording(max_range_m=Rmax, samples=ns)
    im0 = ss.Simulator(ss.Instrument(name="0", waveform=wf, beam=ss.Beam(0.3, None, 0.0), recording=rec, receiver=ss.Receiver(snr_db=None)),
                       numerics=ss.Numerics(7, 1), normalize=False, engine=engine).simulate(sc, tr, 0, 0, "cpu")
    im1 = ss.Simulator(ss.Instrument(name="1", waveform=wf, beam=ss.Beam(0.3, bv, tilt, vertical_floor_db=fl), recording=rec, receiver=ss.Receiver(snr_db=None)),
                       numerics=ss.Numerics(7, 1), normalize=False, engine=engine).simulate(sc, tr, 0, 0, "cpu")
    r = im0.slant_range
    m = (r >= H * 1.15) & (im0.expected_power[0, 1] > 0)
    down = np.degrees(np.arcsin(np.clip(H / r[m], 0.0, 1.0)))
    exp_v = np.clip(-6.0 * ((down - tilt) / (bv / 2.0)) ** 2, fl, 0.0)
    got_v = 10.0 * np.log10(im1.expected_power[0, 1, m] / im0.expected_power[0, 1, m])
    assert float(np.max(np.abs(got_v - exp_v))) <= 0.1


def test_port_starboard_roll_pitch_and_class_levels():
    n = 160; z = np.full((n, n), -50.0, np.float32)
    cls = np.zeros((n, n), np.uint8)
    cls[:, 80:] = ss.MUD  # starboard MUD (-7 dB), port SEDIMENT (0 dB)
    sc = _scene(z, cls)
    H = 15.0
    # 1) Port/Stbd + frequency_slope at 150 kHz
    tr = ss.Trajectory(np.array([0.0]), np.array([80.0]), np.array([80.0]), np.array([-50.0 + H]),
                       np.array([0.0]), pitch=0.0, roll=0.0)
    ins = ss.Instrument(name="t", waveform=ss.waveform.ToneBurst(150e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=70.0, samples=140), receiver=ss.Receiver(snr_db=None))
    im = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc, tr, 0, 0, "cpu")
    lf = math.log10(150.0 / 445.0)
    exp_diff_db = (-7.0 + 10.0 * (-0.14) * lf) - (0.0 + 10.0 * 0.09 * lf)
    k = 80
    got_diff_db = 10.0 * math.log10(float(im.expected_power[0, 1, k]) / float(im.expected_power[0, 0, k]))
    assert abs(got_diff_db - exp_diff_db) <= 0.15

    # 2) Positive roll (starboard down): starboard beam tilts further down -> at shallow grazing (far range) starboard gets weaker vs port!
    cls_flat = np.zeros((n, n), np.uint8)
    sc_flat = _scene(z, cls_flat)
    tr_r = ss.Trajectory(np.array([0.0]), np.array([80.0]), np.array([80.0]), np.array([-50.0 + H]),
                         np.array([0.0]), pitch=0.0, roll=8.0)
    im_r = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc_flat, tr_r, 0, 0, "cpu")
    # At r=60m, down_deg = asin(15/60) = 14.48 deg. Port: down + 8 = 22.48 (near 15 tilt); Stbd: down - 8 = 6.48 (farther from 15 tilt)
    k_far = int(round(60.0 / (70.0 / 140)))
    r_k = float(im_r.slant_range[k_far])
    d0 = math.degrees(math.asin(H / r_k))
    exp_roll_db = (-6.0 * ((d0 - 8.0 - 15.0) / 20.0) ** 2) - (-6.0 * ((d0 + 8.0 - 15.0) / 20.0) ** 2)
    got_roll_db = 10.0 * math.log10(float(im_r.expected_power[0, 1, k_far]) / float(im_r.expected_power[0, 0, k_far]))
    assert abs(got_roll_db - exp_roll_db) <= 0.15

    # 3) Positive pitch on flat bottom: first_return = H / cos(pitch)
    tr_p = ss.Trajectory(np.array([0.0]), np.array([80.0]), np.array([80.0]), np.array([-50.0 + H]),
                         np.array([0.0]), pitch=10.0, roll=0.0)
    im_p = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc_flat, tr_p, 0, 0, "cpu")
    assert abs(float(im_p.first_return[0, 1]) - H / math.cos(math.radians(10.0))) <= 0.25


def test_sloped_seabed_and_wall_shadow():
    # 1) Constant slope +15 deg rising toward starboard: first_return == H * cos(15 deg) & stbd brighter than port!
    n = 160; gx = np.arange(n) + 0.5; xx = np.broadcast_to(gx[None, :], (n, n))
    beta = math.radians(15.0); H = 18.0
    z_sl = (-50.0 + (xx - 80.0) * math.tan(beta)).astype(np.float32)
    cls = np.zeros((n, n), np.uint8)
    sc = _scene(z_sl, cls)
    tr = ss.Trajectory(np.array([0.0]), np.array([80.0]), np.array([80.0]), np.array([-50.0 + H]), np.array([0.0]))
    ins = ss.Instrument(name="sl", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, None, 0.0),
                        recording=ss.Recording(max_range_m=60.0, samples=150), receiver=ss.Receiver(snr_db=None))
    im = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc, tr, 0, 0, "cpu")
    assert abs(float(im.first_return[0, 1]) - H * math.cos(beta)) <= 0.35
    # Starboard (facing slope) must be significantly brighter than port (sloping away)
    ratio_db = 10.0 * math.log10(float(im.expected_power[0, 1].sum()) / float(im.expected_power[0, 0].sum()))
    assert ratio_db > 3.0

    # 2) 4 m wall shadow on pure SEDIMENT: g_end = g_far * H / (H - h)
    cf = 0.5; nf = 240; xf = (np.arange(nf) + 0.5) * cf
    zw = np.full((30, nf), -50.0, np.float32)
    zw[:, (xf >= 20.0 + 20.0) & (xf <= 20.0 + 24.0)] = -46.0  # h=4m at g=20..24m
    sc_w = _scene(zw, np.zeros_like(zw, np.uint8), cell_m=cf)
    tr_w = ss.Trajectory(np.array([0.0]), np.array([20.0]), np.array([7.5]), np.array([-38.0]), np.array([0.0]))  # H=12m
    ins_w = ss.Instrument(name="w", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, None, 0.0),
                          recording=ss.Recording(max_range_m=60.0, samples=240), receiver=ss.Receiver(snr_db=None))
    im_w = ss.Simulator(ins_w, numerics=ss.Numerics(7, 1), normalize=False).simulate(sc_w, tr_w, 0, 0, "cpu")
    g_end = 24.0 * 12.0 / (12.0 - 4.0)  # 36.0 m
    r_end_exp = math.hypot(g_end, 12.0)  # 37.95 m
    sh_r = im_w.slant_range[im_w.shadow[0, 1]]
    assert sh_r.size >= 10, "Wall must cast a geometric shadow"
    assert abs(float(sh_r.max()) - r_end_exp) <= 1.2


def test_shares_of_hidden_patches_are_complete():
    at, wide = torch.tensor([[1.0]], dtype=torch.float64), torch.tensor([[0.5]], dtype=torch.float64)      # from 0.75 to 1.25 cells
    shares = lambda counted: {int(c): float(p) for c, p in physics.patch_shares(at, wide, torch.tensor([[counted]])) if float(p) > 0}
    assert shares(True) == {0: 0.5, 1: 0.5}


def test_beam_table_reaches_both_ends():
    one = torch.ones(2, physics.FINE)
    x = torch.tensor([-physics.WIDE - 0.01, -physics.WIDE, 0.0, physics.WIDE, physics.WIDE + 0.01])
    assert physics._look_up(one, torch.zeros(5, dtype=torch.long), torch.zeros(5), x).tolist() == [0, 1, 1, 1, 0]


@pytest.mark.parametrize("bits", [1, 0, 8.5, 64])
def test_impossible_number_of_bits_is_refused(bits):
    with pytest.raises(ValueError, match="bits"):
        ss.Recording(samples=10, max_range_m=10.0, number_format="block", bits=bits)

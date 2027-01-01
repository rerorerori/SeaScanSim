"""Fast reference-vs-fast engine parity, edge-input validation."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import seascansim as ss


def _mini_scene(cls_val=0, cell_m=1.0, sb=None):
    n = 48
    z = np.full((n, n), -40.0, np.float32)
    c = np.full((n, n), cls_val, np.uint8)
    w = ss.World(z, c, cell_m, 0.0, n * cell_m)
    if sb is None:
        sb = ss.Seabed(sediment_slope_deg=0.0, rock_strength_from_depth=False, mixed_rock_fraction=0.0)
    return ss.Scene(w, seabed=sb, water=ss.Water(), sound_speed=1500.0)


def test_reference_vs_fast_parity_and_soft_labels():
    n = 48
    gx = np.arange(n) + 0.5
    z = (-40.0 + 0.8 * np.sin(2.0 * np.pi * gx / 20.0))[None, :].repeat(n, axis=0).astype(np.float32)
    c = np.zeros((n, n), np.uint8); c[:, n // 2 :] = ss.MUD
    sc = ss.Scene(ss.World(z, c, 1.0, 0.0, float(n)),
                  seabed=ss.Seabed(sediment_slope_deg=0.0, rock_strength_from_depth=False), sound_speed=1500.0)
    tr = ss.Trajectory(np.array([0.0, 0.15]), np.array([24.0, 24.0]), np.array([24.0, 24.3]),
                       np.array([-26.0, -26.0]), np.array([15.0, 15.0]), pitch=3.0, roll=-4.0)
    ins = ss.Instrument(name="p", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=45.0, samples=96), receiver=ss.Receiver(snr_db=20.0, looks=2, tvg="full", gain_slope_db_m=0.05))
    im_r = ss.Simulator(ins, numerics=ss.Numerics(11, 4), normalize=False, soft_labels=True, engine="reference").simulate(sc, tr, 5, 0, "cpu")
    im_f = ss.Simulator(ins, numerics=ss.Numerics(11, 4), normalize=False, soft_labels=True, engine="fast").simulate(sc, tr, 5, 0, "cpu")
    m = (im_r.expected_power > 1e-25) | (im_f.expected_power > 1e-25)
    rel = np.max(np.abs(im_r.expected_power[m] - im_f.expected_power[m]) / np.maximum(im_r.expected_power[m], 1e-30))
    assert float(rel) <= 1e-4
    assert np.array_equal(im_r.label, im_f.label)
    assert np.array_equal(im_r.shadow, im_f.shadow)
    assert float(np.max(np.abs(im_r.first_return - im_f.first_return))) <= 1e-4
    assert float(np.max(np.abs(im_r.class_share - im_f.class_share))) <= 1e-4


def test_invalid_inputs_raise_value_error():
    sc = _mini_scene()
    ins = ss.Instrument(name="e", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=50.0, samples=64), receiver=ss.Receiver(snr_db=None))
    # Sonar below seabed
    tr_low = ss.Trajectory(np.array([0.0]), np.array([24.0]), np.array([24.0]), np.array([-45.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        ss.Simulator(ins).simulate(sc, tr_low, 0, 0, "cpu")
    # Reversed ping times
    with pytest.raises(ValueError):
        ss.Trajectory(np.array([1.0, 0.5]), np.array([24.0, 24.0]), np.array([24.0, 24.2]), np.array([-25.0, -25.0]), np.array([0.0, 0.0]))
    # Experimental model in physics mode
    with pytest.raises(ValueError):
        ss.Simulator(ins, mode="physics", experimental=ss.Experimental(near_field_beam=True))
    # Overlapping pings
    tr_ov = ss.Trajectory(np.array([0.0, 0.01]), np.array([24.0, 24.0]), np.array([24.0, 24.1]), np.array([-25.0, -25.0]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        ss.Simulator(ins).simulate(sc, tr_ov, 0, 0, "cpu")


def test_marked_step_keeps_shadow_when_the_map_is_smoothed():
    z = np.full((100, 100), -50.0, np.float32); z[:, 65:72] = -46.0
    c1 = np.zeros((100, 100), np.uint8)
    c2 = c1.copy(); c2[0, 0] = ss.MIXED
    sb = ss.Seabed(sediment_slope_deg=0.0, rock_strength_from_depth=False, rock_strength_db=-100.0, mixed_rock_fraction=0.0, map_detail="replace")
    tr = ss.Trajectory(np.array([0.0]), np.array([40.0]), np.array([50.0]), np.array([-35.0]), np.array([0.0]))
    ins = ss.Instrument(name="h1", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=60.0, samples=128), receiver=ss.Receiver(snr_db=None))
    im1 = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(ss.Scene(ss.World(z, c1, 1.0, 0.0, 100.0), sb), tr, 0, 0, "cpu")
    im2 = ss.Simulator(ins, numerics=ss.Numerics(7, 1), normalize=False).simulate(ss.Scene(ss.World(z, c2, 1.0, 0.0, 100.0).with_objects(z > -50), sb), tr, 0, 0, "cpu")
    assert np.array_equal(im1.shadow, im2.shadow)


def test_fast_outside_map_warning():
    sc = _mini_scene()
    tr = ss.Trajectory(np.array([0.0]), np.array([-300.0]), np.array([-300.0]), np.array([-25.0]), np.array([0.0]))
    ins = ss.Instrument(name="h3", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=50.0, samples=64), receiver=ss.Receiver(snr_db=None))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        ss.Simulator(ins, numerics=ss.Numerics(7, 1), engine="fast").simulate(sc, tr, 0, 0, "cpu")
    assert len(wl) >= 1


def test_negative_cell_m():
    with pytest.raises(ValueError):
        ss.World(np.full((16, 16), -40.0, np.float32), np.zeros((16, 16), np.uint8), -1.0, 0.0, 16.0)


def test_fast_meta_keys():
    sc = _mini_scene()
    tr = ss.Trajectory(np.array([0.0]), np.array([24.0]), np.array([24.0]), np.array([-25.0]), np.array([0.0]))
    ins = ss.Instrument(name="h6", waveform=ss.waveform.ToneBurst(445e3, 40e-6), beam=ss.Beam(0.3, 40.0, 15.0),
                        recording=ss.Recording(max_range_m=45.0, samples=64), receiver=ss.Receiver(snr_db=20.0))
    im_r = ss.Simulator(ins, numerics=ss.Numerics(7, 1), engine="reference").simulate(sc, tr, 0, 0, "cpu")
    im_f = ss.Simulator(ins, numerics=ss.Numerics(7, 1), engine="fast").simulate(sc, tr, 0, 0, "cpu")
    for k in ("noise_power", "clean_power", "tvg_db"):
        assert k in im_f.meta and k in im_r.meta

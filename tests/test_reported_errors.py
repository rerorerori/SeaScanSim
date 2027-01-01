"""Errors found by an independent check of the previous version. Expected values come from geometry and from the documentation."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import seascansim as ss
from seascansim.physics import patch_shares

ENGINES = ("reference", "fast")


def sonar(engine, max_range=50.0, samples=64, snr=None):
    return ss.Simulator(ss.Instrument("t", ss.waveform.ToneBurst(445e3, 50e-6), ss.Beam(0.3, 40.0, 15.0), ss.Receiver(snr),
                                      ss.Recording(samples=samples, max_range_m=max_range)), engine=engine, normalize=False)


def track(x, y, z):
    return ss.Trajectory(np.array([0.0]), np.array([x]), np.array([y]), np.array([z]), np.array([0.0]))


def test_steep_patch_is_spread_evenly_over_the_cells_it_covers():
    r, size = torch.tensor([[10.0, 10.5]], dtype=torch.float64), torch.tensor([[4.0, 0.5]], dtype=torch.float64)
    out = np.zeros((2, 20))
    for cell, part in patch_shares(r, size, torch.ones_like(r, dtype=torch.bool)):
        for i in range(2):
            out[i, int(cell[0, i])] += float(part[0, i])
    assert np.allclose(out[0, 8:12], 0.25) and out[0].sum() == pytest.approx(1)      # from 8 to 12
    assert out[1, 10] == pytest.approx(1) and out[1].sum() == pytest.approx(1)       # from 10.25 to 10.75


@pytest.mark.parametrize("seed", range(3))
def test_shares_match_the_overlap_of_intervals(seed):
    g = np.random.default_rng(seed)
    r, size = g.uniform(20, 60, 200), 10 ** g.uniform(-3, 1.4, 200)
    got = np.zeros((200, 100))
    for cell, part in patch_shares(torch.tensor(r)[None], torch.tensor(size)[None], torch.ones(1, 200, dtype=torch.bool)):
        np.add.at(got, (np.arange(200), cell[0].numpy()), part[0].numpy())
    e = np.arange(100)
    want = np.clip(np.minimum(r + size / 2, e[:, None] + 1) - np.maximum(r - size / 2, e[:, None]), 0, None).T / size[:, None]
    assert np.abs(got - want).max() < 1e-5


@pytest.mark.parametrize("engine", ENGINES)
def test_track_outside_the_map_warns(engine):
    w = ss.World(np.full((32, 32), -40.0, np.float32), np.zeros((32, 32), np.uint8), 1.0, 0.0, 32.0)
    with pytest.warns(UserWarning, match="outside the map"):
        sonar(engine).simulate(ss.Scene(w), track(-300.0, -300.0, -25.0), 0, 0, "cpu")


def test_both_engines_agree_on_a_steep_step_and_on_the_common_meta():
    z = np.full((60, 120), -50.0, np.float32)
    z[:, 45:51] = -45.5
    scene = ss.Scene(ss.World(z, np.zeros_like(z, np.uint8), 0.5, 0.0, 30.0), ss.Seabed(sediment_slope_deg=0.0))
    a, b = (sonar(e, 40.0, 192, 30.0).simulate(scene, track(12.0, 15.0, -35.0), 0, 0, "cpu") for e in ENGINES)
    assert np.allclose(a.expected_power, b.expected_power, rtol=1e-4, atol=1e-6 * a.expected_power.max())
    assert set(a.meta) <= set(b.meta)
    assert b.meta["noise_power"] == pytest.approx(a.meta["noise_power"], rel=1e-5) and np.allclose(a.meta["tvg_db"], b.meta["tvg_db"], atol=1e-4)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
def test_values_that_cannot_be_physical_are_refused(bad):
    z, c = np.zeros((4, 4), np.float32), np.zeros((4, 4), np.uint8)
    for make in (lambda: ss.World(z, c, bad), lambda: ss.Beam(bad), lambda: ss.Beam(0.3, bad), lambda: ss.Recording(64, max_range_m=bad),
                 lambda: ss.Recording(64, sample_s=bad), lambda: ss.Scene(ss.World(z, c), sound_speed=bad)):
        with pytest.raises(ValueError, match="must"):
            make()


def test_readme_example_runs_as_printed():
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf8")
    exec(compile(text.split("```python\n")[1].split("```")[0], "README", "exec"), {})


def test_dataset_example_explains_its_arguments():
    p = subprocess.run([sys.executable, str(Path(__file__).parents[1] / "examples/segmentation_dataset.py")], capture_output=True, text=True)
    assert p.returncode == 1 and "usage" in p.stderr and "Traceback" not in p.stderr


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("wall_m, slope_deg, how, warned", [(2.0, 2.0, "replace", True), (2.0, 2.0, "keep", False),
                                                           (2.0, 0.0, "replace", False), (0.0, 2.0, "replace", False)])
def test_lost_objects_are_reported(engine, wall_m, slope_deg, how, warned):
    import warnings
    depth = np.full((160, 160), -50.0, np.float32)
    depth[:, 70:74] += wall_m
    scene = ss.Scene(ss.World(depth, np.zeros((160, 160), np.uint8), 0.5, 0.0, 80.0), ss.Seabed(sediment_slope_deg=slope_deg, map_detail=how))
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        sonar(engine).simulate(scene, track(20.0, 40.0, -38.0), 0, 0, "cpu")
    assert sum("lowers objects" in str(w.message) for w in got) == int(warned)

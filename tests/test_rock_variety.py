"""Smooth and rough rock on one map."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from seascansim import ROCK, Scene, Seabed, World, physics, simulate, surface

CPU = torch.device("cpu")
BED = Seabed(sediment_slope_deg=3.0, rock_strength_from_depth=False, rock_strength_db=-14.0)
VAR = replace(BED, rock_strength_spread_db=6.0, rock_strength_patch_m=20.0)


def world(cls=ROCK, n=220):
    return World(np.full((n, n), -30.0, np.float32), np.full((n, n), cls, np.uint8), 1.0, 0.0, float(n))


def grid(x0=0.0, n=1200, step=0.5):
    x, y = torch.meshgrid(torch.arange(n, dtype=torch.float64) * step + x0, torch.arange(n, dtype=torch.float64) * step, indexing="ij")
    return x, y


def ground(bed, cls=ROCK, seed=3):
    return physics._Ground(Scene(world(cls), seabed=bed), seed, CPU, 445.0)


def test_zero_spread_changes_nothing():
    x, y = grid(n=200)
    lab = torch.full(x.shape, ROCK)
    a, b = ground(BED), ground(replace(BED, rock_strength_patch_m=10.0))
    assert a.relief.strength is None and torch.equal(a.fine(x, y, lab), b.fine(x, y, lab))


def test_other_fields_keep_their_random_numbers():
    a, b = ground(BED).relief, ground(VAR).relief
    assert torch.equal(a.rock, b.rock) and torch.equal(a.sediment, b.sediment) and torch.equal(a.patch, b.patch)


def test_spread_and_patch_size_are_the_requested_ones():
    s, p = [], []
    for seed in range(6):
        t = surface.Terrain(VAR, seed, CPU)
        f = t.sample(t.strength, *grid())
        s.append(float(f.var()))
        p.append(float((f[40:] * f[:-40]).mean() / f.var()))                   # 40 cells of 0.5 m = one patch length
    assert np.mean(s) == pytest.approx(1.0, abs=0.12)
    assert np.mean(p) == pytest.approx(np.exp(-1), abs=0.08)


def test_relief_strength_follows_the_field():
    g = ground(VAR)
    x, y = grid(n=600, step=0.2)
    lab = torch.full(x.shape, ROCK)
    amp = g.fine(x, y, lab) / ground(BED).fine(x, y, lab)
    want = 6.0 * g.relief.sample(g.relief.strength, x, y).clamp(-2.5, 2.5)
    ok = torch.isfinite(amp) & (ground(BED).fine(x, y, lab).abs() > 1e-3)
    assert float((20 * torch.log10(amp[ok].abs()) - want[ok]).abs().max()) < 0.05


def test_field_adds_no_noticeable_slope():
    """Slope from the change of strength (relief times gradient of amplitude) against the slope of the relief itself."""
    g = ground(VAR)
    x, y = grid(n=800, step=0.1)
    lab = torch.full(x.shape, ROCK)
    r0, a = ground(BED).fine(x, y, lab), 10 ** (6.0 * g.relief.sample(g.relief.strength, x, y).clamp(-2.5, 2.5) / 20)
    d = lambda v: (v[1:] - v[:-1]) / 0.1
    mid = lambda v: (v[1:] + v[:-1]) / 2
    assert float((mid(r0) * d(a)).std() / (mid(a) * d(r0)).std()) < 0.1


def test_sand_is_untouched_and_ground_is_fixed():
    x, y = grid(n=200)
    assert torch.equal(ground(BED, 0).fine(x, y, torch.zeros(x.shape)), ground(VAR, 0).fine(x, y, torch.zeros(x.shape)))
    lab, g = torch.full(x.shape, ROCK), ground(VAR)
    assert torch.equal(g.fine(x, y, lab)[50:90], g.fine(x[50:90], y[50:90], lab[50:90]))


@pytest.mark.parametrize("bad", [dict(rock_strength_spread_db=-1.0), dict(rock_strength_spread_db=5.0, rock_strength_patch_m=100.0)])
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        surface.Terrain(replace(BED, **bad), 0, CPU)


def test_legacy_engine_refuses_it():
    n = np.arange(20) * 0.3
    with pytest.raises(ValueError, match="legacy"):
        simulate(world(), 110 + 0 * n, 100 + n, 0 * n + 10, 0 * n, seabed=VAR, device="cpu")


def test_varied_draw_changes_only_the_rock_relief():
    from seascansim import randomized
    a, b = randomized.draw(1, 2, 30.0), randomized.draw(1, 2, 30.0, rock="varied")
    assert {k for k in b.values if b.values[k] != a.values.get(k)} == {"rock_strength_db", "rock_spread_db", "rock_patch_m"}
    assert a.instrument == b.instrument and a.scattering == b.scattering and a.water == b.water
    assert a.seabed.rock_strength_spread_db == 0 and b.seabed.rock_strength_spread_db == b.values["rock_spread_db"]
    with pytest.raises(ValueError):
        randomized.draw(1, 2, 30.0, rock="other")


def test_organized_draw_keeps_the_values_and_changes_only_their_place():
    from seascansim import randomized
    a, b = randomized.draw(1, 2, 30.0), randomized.draw(1, 2, 30.0, rock="organized")
    assert {k for k in b.values if b.values[k] != a.values.get(k)} == {"rock_strength_db", "rock_spread_db", "rock_patch_m"}
    assert a.instrument == b.instrument and a.scattering == b.scattering and a.water == b.water
    v = []
    for seed in range(6):
        t = surface.Terrain(b.seabed, seed, CPU)
        v.append(b.seabed.rock_strength_db + b.seabed.rock_strength_spread_db * t.strength.flatten())
    v = torch.cat(v)
    assert -19.001 <= float(v.min()) < -18.9 and -9.1 < float(v.max()) <= -8.999
    assert torch.quantile(v[::97].double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).numpy() == pytest.approx([-16.5, -14.0, -11.5], abs=0.6)
    with pytest.raises(ValueError):
        surface.Terrain(replace(b.seabed, rock_strength_shape="other"), 0, CPU)

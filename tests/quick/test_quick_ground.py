"""Quick checks of the ground, the noise and the file header. Each expected value follows from a formula, not from an earlier run."""
import math

import numpy as np
import pytest
import torch

import seascansim as ss
from seascansim.physics import Experimental, _Ground, _smooth, rays_needed, rays_reach_from
from seascansim.xtf import write_xtf


def world(cls=0, n=200, cell=1.0, z=-50.0):
    return ss.World(np.full((n, n), z, np.float32), np.full((n, n), cls, np.uint8), cell, 0.0, n * cell)


def points(cls, n=40000, size=200.0, seed=5):
    q = torch.as_tensor(np.random.default_rng(seed).uniform(5, size - 5, (2, n)))
    return q[0], q[1], torch.full((n,), cls, dtype=torch.uint8)


def one_ping(scene, seed=0, **receiver):
    ins = ss.Instrument("q", ss.waveform.ToneBurst(445e3, 40e-6), ss.Beam(0.3, 40.0, 15.0), ss.Receiver(**receiver),
                        ss.Recording(samples=128, max_range_m=60.0))
    track = ss.Trajectory(np.array([0.0]), np.array([100.0]), np.array([100.0]), np.array([-35.0]), np.array([30.0]))
    return ss.Simulator(ins, normalize=False).simulate(scene, track, seed, 0, "cpu")


def test_random_relief_stays_off_objects():
    w = world(ss.ROCK)
    height = np.zeros((200, 200), np.float32)
    height[:, 100:] = 1.5
    ground = _Ground(ss.Scene(ss.World(w.depth, w.classes, 1.0, 0.0, 200.0, height), ss.Seabed()), 0, "cpu", 445.0)
    x, y, lab = points(ss.ROCK)
    relief = ground.fine(x, y, lab)
    assert (relief[x > 101] == 0).all() and relief[x < 99].abs().mean() > 0.01
    assert ground.base(x, y)[x > 101].numpy() == pytest.approx(-48.5, abs=1e-3)


def test_map_is_smoothed_by_a_gaussian_once():
    w = world()
    w.depth[100, 100] += 10.0
    s = ss.surface.DTM_SIGMA_M
    assert _smooth(w).depth[100, 100] + 50 == pytest.approx(10 / (2 * math.pi * s**2), rel=0.02)


@pytest.mark.parametrize("shape", ["normal", "uniform"])
def test_rock_strength_spread(shape):
    x, y, lab = points(ss.ROCK)
    kw = dict(sediment_slope_deg=0.0, rock_strength_from_depth=False, rock_strength_shape=shape, rock_strength_patch_m=5.0)
    a, b = (_Ground(ss.Scene(world(ss.ROCK), ss.Seabed(rock_strength_spread_db=s, **kw)), 3, "cpu", 445.0).fine(x, y, lab).double() for s in (5.0, 0.0))
    use = b.abs() > b.abs().median() / 10
    assert float((20 * torch.log10((a[use] / b[use]).abs())).std()) == pytest.approx(5.0, rel=0.1)


def test_noise_reference_and_seed():
    law = lambda db: ss.Scattering(((ss.SEDIMENT, db), (ss.MIXED, 3.0), (ss.ROCK, 8.0), (ss.MUD, -7.0), (ss.UNKNOWN, 0.0)))
    flat = ss.Seabed(sediment_slope_deg=0.0)
    a, b = (one_ping(ss.Scene(world(), flat, law(db)), snr_db=10.0) for db in (0.0, 6.0))
    assert a.meta["noise_power"] == pytest.approx(b.meta["noise_power"], rel=1e-9)
    old = one_ping(ss.Scene(world(), flat, law(6.0)), snr_db=10.0, snr_reference="scene")
    assert 10 * math.log10(old.meta["noise_power"] / a.meta["noise_power"]) == pytest.approx(6.0, abs=0.01)
    water = a.slant_range < 13                                     # the ground starts at 15 m
    again, other = (one_ping(ss.Scene(world(), flat, law(0.0)), seed=s, snr_db=10.0) for s in (0, 1))
    assert np.array_equal(a.amplitude, again.amplitude)
    assert not np.any(a.amplitude[:, :, water] == other.amplitude[:, :, water])


def test_ray_count_covers_the_two_way_bandwidth():
    rng = np.random.default_rng(8)
    for _ in range(300):
        r, length, lam = rng.uniform(4, 120), rng.uniform(0.3, 1.5), 1500 / rng.uniform(1e5, 9e5)
        n = rays_needed(r, length, lam)
        need = 8 + 6 * length**2 / (lam * r)                       # window 4 + 3F, two-way bandwidth 2, both edges
        assert n % 2 == 1 and need < n <= max(21, 1.1 * need + 2)
        assert rays_reach_from(n, length, lam) <= r * 1.0001


def test_xtf_angles(tmp_path):
    pyxtf = pytest.importorskip("pyxtf")
    n = 5
    track = ss.Trajectory(np.arange(n) * 0.2, np.full(n, 100.0), 100 + np.arange(n) * 0.3, np.full(n, -35.0), np.full(n, 30.0), np.full(n, 2.0), np.full(n, -3.0))
    ins = ss.Instrument("q", ss.waveform.ToneBurst(445e3, 40e-6), ss.Beam(0.3, 40.0, 15.0), ss.Receiver(None), ss.Recording(samples=64, max_range_m=60.0))
    im = ss.Simulator(ins).simulate(ss.Scene(world(), ss.Seabed(sediment_slope_deg=0.0)), track, 0, 0, "cpu")
    write_xtf(tmp_path / "a.xtf", im, track, 1500.0, 445.0)
    _, packets = pyxtf.xtf_read(str(tmp_path / "a.xtf"))
    p = packets[pyxtf.XTFHeaderType.sonar][2]
    port, starboard = (np.asarray(v, float) for v in p.data)         # port is stored from far to near
    for stored, side in ((port[::-1], 0), (starboard, 1)):
        want = im.amplitude[2, side] / im.amplitude[2].max() * max(port.max(), starboard.max())
        assert np.abs(stored - want).max() <= 1.0
    assert (p.SensorHeading, p.SensorPitch, p.SensorRoll) == pytest.approx((30.0, track.pitch[2], track.roll[2]))


def test_rock_relief_follows_the_roughness_of_the_map():
    x, y, lab = points(ss.ROCK)
    out = []
    for height in (0.2, 0.4):
        w = world(ss.ROCK)
        w.depth[:] += height * np.sin(2 * np.pi * np.arange(200) / 20)[None].astype(np.float32)
        out.append(_Ground(ss.Scene(w, ss.Seabed(sediment_slope_deg=0.0)), 3, "cpu", 445.0).fine(x, y, lab))
    use = (out[0].abs() > 1e-4) & (x > 40) & (x < 160) & (y > 40) & (y < 160)
    assert (out[1][use] / out[0][use]).numpy() == pytest.approx(2.0, rel=0.01)


def test_opposite_ping_gain_moves_the_sides_apart():
    n = 80
    track = ss.Trajectory(np.arange(n) * 0.2, np.full(n, 100.0), np.full(n, 100.0), np.full(n, -35.0), np.zeros(n))
    ins = ss.Instrument("q", ss.waveform.ToneBurst(445e3, 40e-6), ss.Beam(0.3, 40.0, 15.0), ss.Receiver(None), ss.Recording(samples=256, max_range_m=60.0))
    im = ss.Simulator(ins, "experimental", Experimental(ping_gain_db=(0.0, 3.0))).simulate(
        ss.Scene(world(), ss.Seabed(sediment_slope_deg=0.0)), track, 0, 0, "cpu")
    level = 10 * np.log10(np.mean(im.amplitude[:, :, 80:].astype(float) ** 2, axis=2))
    assert np.corrcoef(level.T)[0, 1] < -0.9
    assert level.std(0) == pytest.approx(3.0, rel=0.3)


@pytest.mark.parametrize("roll", [30.0, -30.0])
def test_lever_arm_swings_with_roll(roll):
    """Ground rising 0.2 m per metre towards starboard; the sonar hangs 2 m below the navigation point."""
    w = world()
    w.depth[:] += 0.2 * (np.arange(200) + 0.5)[None].astype(np.float32)
    ins = ss.Instrument("q", ss.waveform.ToneBurst(445e3, 40e-6), ss.Beam(0.3, 40.0, 15.0), ss.Receiver(None),
                        ss.Recording(samples=64, max_range_m=60.0), (0.0, 0.0, 2.0))
    track = ss.Trajectory(np.array([0.0]), np.array([100.0]), np.array([100.0]), np.array([-5.0]), np.array([0.0]), np.array([0.0]), np.array([roll]))
    im = ss.Simulator(ins).simulate(ss.Scene(w, ss.Seabed(sediment_slope_deg=0.0)), track, 0, 0, "cpu")
    a = math.radians(roll)                                         # starboard down: a weight below swings to port
    assert np.ravel(im.altitude)[0] == pytest.approx(-5 - 2 * math.cos(a) - (-50 + 0.2 * (100 - 2 * math.sin(a))), abs=0.01)


def test_echo_of_the_previous_ping_folds_back():
    """A ping every 40 m of travel: before the first echo only the previous ping is heard, from 40 m further out."""
    c, beam = 1500.0, ss.Beam(0.3, 40.0, 15.0)
    scene = ss.Scene(world(n=240), ss.Seabed(sediment_slope_deg=0.0), sound_speed=c)
    track = lambda n: ss.Trajectory(np.arange(n) * 80 / c, np.full(n, 120.0), np.full(n, 120.0), np.full(n, -30.0), np.zeros(n))
    ins = lambda k, r: ss.Instrument("q", ss.waveform.ToneBurst(445e3, 40e-6), beam, ss.Receiver(None), ss.Recording(samples=k, max_range_m=r))
    near = ss.Simulator(ins(300, 30.0), "experimental", Experimental(range_ambiguity=True), normalize=False).simulate(scene, track(2), 0, 0, "cpu")
    far = ss.Simulator(ins(600, 60.0), normalize=False).simulate(scene, track(1), 0, 0, "cpu")
    assert near.expected_power[0, :, 20:180].max() == 0
    folded, heard = near.expected_power[1, :, 20:180].sum(1), far.expected_power[0, :, 420:580].sum(1)
    assert 10 * np.log10(folded / heard) == pytest.approx(0.0, abs=0.05)


def half_rock():
    """Rough map, sand in the west half and rock in the east half."""
    w = world()
    w.depth += np.random.default_rng(3).normal(0, 0.3, w.depth.shape).astype(np.float32)
    w.classes[:, 100:] = ss.ROCK
    return w


def test_ground_without_relief_keeps_the_map():
    w = half_rock()
    g = _Ground(ss.Scene(w, ss.Seabed(sediment_slope_deg=0.0, map_detail="replace")), 0, "cpu", 445.0)
    x, y = torch.rand(4000, dtype=torch.float64) * 100, 20 + torch.rand(4000, dtype=torch.float64) * 160
    assert torch.equal(g.base(x, y) + g.fine(x, y, w.label(x, y)), w.height(x, y))
    deep = _smooth(w).depth[20:180, 110:180]
    assert np.array_equal(g.world.depth[20:180, 110:180], deep)
    step = lambda x0: g.base(y * 0 + x0, y) + g.fine(y * 0 + x0, y, w.label(y * 0 + x0, y)) - w.height(y * 0 + x0, y)
    assert (step(100.001) - step(99.999)).abs().max() < 0.05      # relief starts from zero, so no wall appears at the edge


def test_kept_map_gets_only_relief_it_cannot_show():
    w = half_rock()
    w.classes[:] = ss.ROCK
    ground = lambda how: _Ground(ss.Scene(w, ss.Seabed(map_detail=how, rock_strength_from_depth=False)), 0, "cpu", 445.0)
    keep, full = ground("keep"), ground("replace")
    assert np.array_equal(keep.world.depth, w.depth) and ss.Seabed().map_detail == "keep"
    line = torch.arange(300, dtype=torch.float64) * 0.2 + 50
    x, y = torch.meshgrid(line, line, indexing="ij")
    lab = w.label(x, y)
    a, b = keep.fine(x, y, lab), full.fine(x, y, lab)
    long = lambda z: z.reshape(15, 20, 15, 20).mean((1, 3))        # means over 4 m: shown by the map itself
    assert long(a).std() < 0.35 * long(b).std() and a.std() > 0.05 * b.std()
    n, wave = 1000, 4.0                                            # one wave of 4 m on a 0.1 m tile, map cell 1 m
    tile = torch.cos(2 * math.pi * torch.arange(n, dtype=torch.float64) * 0.1 / wave)[:, None].expand(n, n).contiguous()
    left = (tile - ss.surface.resolved_part(tile, 0.1, 1.0)).std() / tile.std()
    assert float(left) == pytest.approx(math.sqrt(1 - (math.sin(math.pi / wave) / (math.pi / wave)) ** 4), rel=1e-6)
    with pytest.raises(ValueError, match="map_detail"):
        ground("none")

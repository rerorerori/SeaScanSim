import math

import numpy as np
import pytest
import torch

from seascansim import (
    MUD,
    ROCK,
    UNKNOWN,
    Seabed,
    Sonar,
    Water,
    World,
    demo_track,
    demo_world,
    normalise,
    render,
    simulate,
    surface,
)

CPU = "cpu"


def flat(cls=0, size=260):
    return World(np.full((size, size), -30.0, np.float32), np.full((size, size), cls, np.uint8), 1.0, 0.0, size)


def test_same_seed_same_image_and_other_seed_differs():
    w = demo_world(200)
    tr = demo_track(w, 24)
    a, b, c = (simulate(w, *tr, seed=s, device=CPU).db for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_flat_bottom_has_unit_echo_ratio():
    al = torch.full((8,), 10.0)
    q, _ = render.echo_ratio(torch.Generator().manual_seed(0), torch.zeros((8, 200), dtype=torch.uint8), al, 100.0,
                             0.3, Seabed(sediment_slope_deg=0.0), (0.3, 0.5))
    r = (torch.arange(q.shape[1]) + 0.5) * 100 / q.shape[1]
    assert torch.allclose(q[:, r > 11].mean(0), torch.ones(int((r > 11).sum())), atol=0.02)


def test_sediment_slope_is_the_requested_one():
    h = surface.sediment_relief(torch.Generator().manual_seed(1), 4.0, 1536, 4096, 0.1, 100 / 4096, torch.device(CPU))
    s = (h[:, 2:] - h[:, :-2]) / (2 * 100 / 4096)
    assert math.degrees(math.atan(float(s.std()))) == pytest.approx(4.0, abs=0.3)


def test_port_is_left_of_heading_and_mud_is_darker():
    w = flat()
    w.classes[:, :130] = MUD                                  # west half; northbound track, so port side
    x, y, al, hd = np.full(48, 130.0), 100 + np.arange(48) * 0.3, np.full(48, 10.0), np.zeros(48)
    rec = simulate(w, x, y, al, hd, Sonar(gain_common_db=0.0, gain_opposite_db=0.0), Seabed(mud_offset_db=-6.0), device=CPU)
    band = (rec.slant_range > 20) & (rec.slant_range < 50)
    assert set(np.unique(rec.label[:, 0][:, band])) == {MUD} and set(np.unique(rec.label[:, 1][:, band])) == {0}
    p = (10 ** (rec.db[:, :, band] / 10)).mean((0, 2))
    assert 10 * np.log10(p[1] / p[0]) == pytest.approx(6.0, abs=0.7)
    assert (rec.x[:, 0][:, band] < 130).all() and (rec.x[:, 1][:, band] > 130).all()


def test_wall_casts_a_shadow():
    w = flat()
    w.depth[:, 155:157] += 5.0                                # 5 m wall 25 m to starboard, sonar 10 m up
    n = 24
    rec = simulate(w, np.full(n, 130.0), 100 + np.arange(n) * 0.3, np.full(n, 10.0), np.zeros(n), device=CPU)
    r = rec.slant_range
    behind, before = (r > 33) & (r < 45), (r > 14) & (r < 22)
    star = lambda b: np.median(rec.db[:, 1][:, b])
    assert star(before) - star(behind) > 15 and np.median(rec.db[:, 0][:, behind]) - star(behind) > 15


def test_absorption_transfer_only_changes_far_range():
    dev = torch.device(CPU)
    w = Water()
    a = render.snr_curve(Sonar(), w, dev)
    b = render.snr_curve(Sonar(frequency_khz=300.0), w, dev)
    db = 10 * torch.log10(b / a)
    expect = 2 * 99.99 * (w.absorption(445.0) - w.absorption(300.0))
    assert float(db[0]) == pytest.approx(0, abs=0.05) and float(db[-1]) == pytest.approx(expect, rel=0.01)


def test_second_pass_sees_the_same_seabed():
    w = flat(ROCK)
    n = 240                                                   # 72 m: enough independent rock faces
    track = np.full(n, 130.0), 90 + np.arange(n) * 0.3, np.full(n, 10.0), np.zeros(n)
    bed = Seabed(rock_gamma_shape=None, rock_strength_from_depth=False)
    band = slice(150, 500)
    im = [simulate(w, *track, seabed=bed, seed=s, terrain_seed=t, device=CPU).db[:, 1, band] for s, t in
          ((1, 0), (2, 0), (3, 9))]
    r = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
    assert r(im[0], im[1]) > 0.8 and abs(r(im[0], im[2])) < 0.3
    # opposite heading: starboard of one pass is port of the other, seen from the same line
    x, y, al, hd = track
    back = simulate(w, x, y[::-1], al, hd + 180, seabed=bed, seed=4, device=CPU).db[::-1, 0, band]
    assert r(im[0], back) > 0.8


def test_labels_and_normalisation():
    w = demo_world(200)
    x, y, al, hd = demo_track(w, 24)
    rec = simulate(w, x, y, al, hd, device=CPU)
    assert (rec.label[:, :, rec.slant_range < 9] == UNKNOWN).all()
    v = normalise(rec.db, rec.slant_range, rec.altitude)
    assert np.isnan(v[:, :, rec.slant_range < 9]).all()
    assert abs(float(np.nanmedian(v))) < 0.2 and np.isfinite(rec.db).all()


def test_short_last_chunk_and_rock_option():
    w = flat(ROCK, 400)
    n = 514                                                   # 512 + 2: tail must join the first chunk
    rec = simulate(w, np.full(n, 200.0), 100 + np.arange(n) * 0.3, np.full(n, 10.0), np.zeros(n),
                   Sonar(max_range_m=20.0), Seabed(rock_gamma_shape=None), device=CPU)
    assert rec.db.shape == (n, 2, 1024) and np.isfinite(rec.db).all()


@pytest.mark.parametrize("bad", ["nan", "short", "altitude"])
def test_bad_tracks_are_rejected(bad):
    w = flat()
    x, y, al, hd = (v.copy() for v in demo_track(w, 24))
    if bad == "nan":
        x[3] = np.nan
    elif bad == "short":
        x, y, al, hd = x[:2], y[:2], al[:2], hd[:2]
    else:
        al[:] = 0
    with pytest.raises(ValueError):
        simulate(w, x, y, al, hd, device=CPU)


def test_bad_worlds_are_rejected():
    z, c = np.zeros((20, 20), np.float32), np.zeros((20, 20), np.uint8)
    hole, odd = z.copy(), c.copy()
    hole[3, 3], odd[0, 0] = np.nan, 7
    for args in ((hole, c), (z, odd), (z, c[:5])):
        with pytest.raises(ValueError):
            World(*args)


def test_track_must_stay_inside():
    w = flat()
    x, y, al, hd = demo_track(w, 24)
    with pytest.raises(ValueError):
        simulate(w, x + 500, y, al, hd, device=CPU)


def test_ping_gain_is_opposite_on_the_two_sides():
    from seascansim.simulate import _ping_gain
    g = _ping_gain(np.random.default_rng(0), 20000, Sonar())
    c, d = (g[:, 0] + g[:, 1]) / 2, (g[:, 0] - g[:, 1]) / 2
    k = int(0.75 * 1024)
    assert c[:, k].std() == pytest.approx(1.377, rel=0.06) and d[:, k].std() == pytest.approx(1.938, rel=0.06)


def test_rock_roughness_follows_the_depth_map():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((200, 200)).astype(np.float32)
    z[:, 100:] *= 0.1
    r = World(z, np.zeros((200, 200), np.uint8), 1.0, 0.0, 200.0).rock_roughness().numpy()
    assert np.nanmedian(r[:, 30:80]) / np.nanmedian(r[:, 120:170]) == pytest.approx(10, rel=0.2)
    assert np.isnan(r[0, 0])


def test_fine_relief_does_not_repeat_and_keeps_its_variance():
    t = surface.Terrain(Seabed(), 0, torch.device(CPU))
    x, y = torch.meshgrid(torch.arange(0, 700, 0.5, dtype=torch.float64), torch.arange(0, 60, 3.0, dtype=torch.float64),
                          indexing="ij")
    a = t.sample(t.sediment, x, y)
    for dx, dy in ((204.8, 0), (0, 204.8), (150, 0), (409.6, 0)):
        b = t.sample(t.sediment, x + dx, y + dy)
        assert abs(float(torch.corrcoef(torch.stack([a.ravel(), b.ravel()]))[0, 1])) < 0.15
    parts = torch.stack([p.std() for p in a.split(200)])
    assert float(parts.max() / parts.min()) < 1.4
    step = (t.sample(t.sediment, x + 0.01, y) - a).abs().max()       # no jumps at block borders
    assert float(step) < 0.05
    assert float(t.mixed_rock(x, y).float().mean()) == pytest.approx(0.03, abs=0.015)


def test_shadow_falls_away_from_the_sonar_on_both_headings():
    w = flat()
    w.depth[:, 155:157] += 5.0
    n = 24
    x, y, al = np.full(n, 185.0), 100 + np.arange(n) * 0.3, np.full(n, 10.0)   # wall now to the west of the track
    north, south = (simulate(w, x, y, al, np.full(n, h), device=CPU) for h in (0.0, 180.0))
    r = north.slant_range
    behind, before = (r > 37) & (r < 45), (r > 14) & (r < 22)
    for rec, side in ((north, 0), (south, 1)):
        assert np.median(rec.db[:, side][:, before]) - np.median(rec.db[:, side][:, behind]) > 15
        assert np.median(rec.db[:, 1 - side][:, behind]) - np.median(rec.db[:, side][:, behind]) > 15


def test_one_line_or_two_halves_show_the_same_rock():
    w = flat(ROCK)
    n = 240
    x, y, al, hd = np.full(n, 130.0), 90 + np.arange(n) * 0.3, np.full(n, 10.0), np.zeros(n)
    bed, quiet = Seabed(rock_gamma_shape=None, rock_strength_from_depth=False), Sonar(gain_common_db=0, gain_opposite_db=0)
    whole = simulate(w, x, y, al, hd, quiet, bed, seed=1, device=CPU).db[120:, 1, 150:500]
    half = simulate(w, x[120:], y[120:], al[120:], hd[120:], quiet, bed, seed=2, device=CPU).db[:, 1, 150:500]
    assert np.corrcoef(whole.ravel(), half.ravel())[0, 1] > 0.8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_and_cuda_agree():
    w = demo_world(200)
    a, b = (simulate(w, *demo_track(w, 200), device=d).db for d in (CPU, "cuda"))
    far = slice(150, 900)
    assert np.median(a[..., far]) == pytest.approx(np.median(b[..., far]), abs=0.3)
    assert a[..., far].std() == pytest.approx(b[..., far].std(), rel=0.05)

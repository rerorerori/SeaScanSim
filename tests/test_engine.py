"""Known answers for the physics engine. Every expected value is computed here, not taken from a previous run."""
import math

import numpy as np
import pytest
import torch

from seascansim import (
    MUD,
    ROCK,
    Beam,
    Experimental,
    Instrument,
    Receiver,
    Recording,
    Scene,
    Seabed,
    Simulator,
    Trajectory,
    World,
    demo_track,
    demo_world,
    profiles,
    simulate,
)
from seascansim.instrument import from_profile
from seascansim.physics import _Ground, _receive, render
from seascansim.profiles import MissingValue
from seascansim.waveform import Chirp, ToneBurst, range_correlation

trapezoid = getattr(np, "trapezoid", None) or np.trapz              # NumPy before 2.0

FLAT = Seabed(sediment_slope_deg=0.0, frequency_slope=(0.0, 0.0, 0.0, 0.0))
H = 20.0


def scene(z=None, cls=0, cell=1.0, size=400, **kw):
    z = np.full((size, size), -50.0, np.float32) if z is None else z
    return Scene(World(z, np.full(z.shape, cls, np.uint8), cell, 0.0, size * cell), FLAT, sound_speed=1500.0, **kw)


def line(sc, n=8, h=H, step=0.5, ping_s=0.3, heading=0.0, **kw):
    s = np.arange(n) * step
    a = math.radians(heading)
    return Trajectory.above_bottom(sc.world, 200 + s * math.sin(a), 200 + s * math.cos(a), h, heading, ping_s, **kw)


def device(wave=None, beam=None, snr=None, samples=1000, rmax=100.0, **kw):
    return Instrument("test", wave or ToneBurst(400e3, 1e-4), beam or Beam(0.5), Receiver(snr, **kw),
                      Recording(samples, None, rmax))


def test_energy_of_a_flat_bottom_matches_the_integral():
    sc, ins = scene(), device(beam=Beam(0.5, near_field=False))
    im = render(sc, line(sc, 2), ins)
    r, dr = im.slant_range, im.meta["sample_m"]
    lam = 1500 / 400e3
    null = math.asin(lam / ins.beam.aperture(lam))
    power = lambda a: trapezoid(np.sinc(ins.beam.aperture(lam) / lam * np.sin(a)) ** 4, a)
    beam = power(np.linspace(-null, null, 20001))                 # the engine stops at the first nulls
    assert beam / power(np.linspace(-0.5, 0.5, 400001)) > 0.98    # and loses less than 0.1 dB there
    keep = r > 25
    y = np.sqrt(r[keep] ** 2 - H**2)
    want = (H / r[keep]) ** 2 * (r[keep] / y * dr) * r[keep] * beam * r[keep] ** -4.0
    want *= 10 ** (-2 * sc.water.absorption(400.0) * r[keep] / 10)
    for side in (0, 1):
        db = 10 * np.log10(im.expected_power[0, side, keep] / want)
        assert abs(db.mean()) < 0.01 and np.convolve(db, np.ones(10) / 10, "valid").std() < 0.05


def test_energy_does_not_depend_on_the_sampling():
    sc = scene()
    one = render(sc, line(sc, 2), device(samples=500)).expected_power[0, 0]
    two = render(sc, line(sc, 2), device(ToneBurst(400e3, 2.5e-5), samples=2000)).expected_power[0, 0]
    two = two.reshape(500, 4).sum(1)
    assert np.abs(10 * np.log10(one[150:] / two[150:])).max() < 0.1


def test_recorded_power_follows_the_expected_power():
    sc = scene()
    im = render(sc, line(sc, 600), device(Chirp(390e3, 410e3, 2e-3)), seed=1)
    a, b = (im.amplitude**2).mean((0, 1)), im.expected_power.mean((0, 1))
    bins = lambda v: v[250:950].reshape(-1, 50).mean(1)
    db = 10 * np.log10(bins(a) / bins(b))
    assert np.ptp(db) < 0.25


@pytest.mark.parametrize("wave", [ToneBurst(400e3, 1e-4), Chirp(394e3, 406e3, 4e-3, "hann"),
                                  Chirp(394e3, 406e3, 4e-3, "blackman-harris")])
def test_speckle_of_one_look_is_rayleigh_and_correlated_as_the_pulse_says(wave):
    sc = scene()
    ins = Instrument("t", wave, Beam(0.5), Receiver(None), Recording(3000, 4e-5))
    im = render(sc, line(sc, 500), ins, seed=2)
    p = im.amplitude[:, 0, 1500:2700] ** 2
    p = p / p.mean(0)
    db = 10 * np.log10(p)
    assert db.var() == pytest.approx(31.03, abs=0.5)               # (10 / ln 10)^2 * pi^2 / 6
    assert ((db - db.mean()) ** 3).mean() / db.std() ** 3 == pytest.approx(-1.14, abs=0.05)
    q = p - 1
    got = [(q[:, k:] * q[:, :q.shape[1] - k]).mean() / (q * q).mean() for k in range(4)]
    assert np.allclose(got, range_correlation(wave, 4e-5, 3), atol=0.02)


def test_looks_lower_the_speckle():
    sc = scene()
    p = render(sc, line(sc, 300), device(looks=4)).amplitude[:, 0, 400:900] ** 2
    assert (p.std(0) / p.mean(0)).mean() == pytest.approx(0.5, abs=0.03)


def test_echo_of_a_single_cell_is_recorded_at_its_range():
    sc, sub = scene(), 4
    tr = line(sc, 200)
    for wave, late in ((Chirp(390e3, 410e3, 2e-3), 0.0), (ToneBurst(400e3, 4e-4), 1500 * 4e-4 / 4)):
        ins, power = device(wave), np.zeros((200, 2, 1000 * sub), np.float32)
        power[:, :, 500 * sub:501 * sub] = 1.0
        im = _receive(sc, ins, tr, 0, power, dict(label=None, shadow=None, x=None, y=None, first_return=None, altitude=None),
                      Experimental(), 1500.0, 2 * 0.1 / 1500, sub, 0.0, 1500 / 400e3, (-1, 1))
        m = (im.amplitude**2).mean((0, 1))
        assert (m * im.slant_range).sum() / m.sum() == pytest.approx(50.05 + late, abs=0.03)


def test_first_return_of_a_slope():
    beta = math.radians(10)
    x = np.arange(400) + 0.5
    z = np.tile((-50 - math.tan(beta) * (x - 200)).astype(np.float32), (400, 1))      # falls to starboard (east)
    sc = scene(z)
    im = render(sc, line(sc, 3), device())
    assert im.first_return[1, 0] == pytest.approx(H * math.cos(beta), abs=0.02)      # uphill side holds the nearest point
    assert im.first_return[1, 1] == pytest.approx(H, abs=0.02)


def test_shadow_of_a_wall():
    z = np.full((1600, 1600), -50.0, np.float32)
    z[:, 920:922] += 5.0                                          # 0.25 m cells: wall at 30 m to starboard
    sc = Scene(World(z, np.zeros(z.shape, np.uint8), 0.25, 0.0, 400.0), FLAT, sound_speed=1500.0)
    im = render(sc, line(sc, 3), device())
    end = 30.25 * H / (H - 5)
    s = im.slant_range[im.shadow[1, 1]]
    assert s.max() == pytest.approx(math.hypot(end, H), abs=0.6)
    assert not im.shadow[1, 0].any() and np.all(im.label[im.shadow] == 255)


def test_labels_and_positions_follow_the_map():
    z = np.full((400, 400), -50.0, np.float32)
    cls = np.zeros((400, 400), np.uint8)
    cls[:, 240:] = MUD
    sc = Scene(World(z, cls, 1.0, 0.0, 400.0), FLAT, sound_speed=1500.0)
    im = render(sc, line(sc, 3), device())
    ok = np.isfinite(im.x[1, 1]) & (im.label[1, 1] != 255)
    assert np.allclose(im.x[1, 1, ok], 200 + np.sqrt(np.maximum(im.slant_range[ok] ** 2 - H**2, 0)), atol=1.5)
    assert ((im.x[1, 1, ok] > 240.2) == (im.label[1, 1, ok] == MUD)).mean() > 0.995
    assert (im.label[:, 0][im.label[:, 0] != 255] == 0).all()


def test_turning_the_world_with_the_vehicle_changes_nothing():
    sc = scene()
    a, b = (render(sc, line(sc, 2, heading=q), device()).expected_power for q in (0.0, 137.0))
    assert np.allclose(a[:, :, 250:], b[:, :, 250:], rtol=1e-3, atol=0)


def test_pitch_moves_the_footprint_forward_and_roll_moves_the_beam():
    sc = scene()
    im = render(sc, line(sc, 2, pitch=5.0), device())
    assert np.nanmedian(im.y[0, :, 210:220]) - 200 == pytest.approx(H * math.tan(math.radians(5)), abs=0.1)
    narrow = device(beam=Beam(0.5, 20.0, 30.0))
    level, roll = render(sc, line(sc, 2), narrow).expected_power, render(sc, line(sc, 2, roll=5.0), narrow).expected_power
    k = int(H / math.sin(math.radians(35)) / 0.1)                 # starboard down: the axis now meets the bottom at 35 deg
    gain = 10 * np.log10(roll[0, 1, k] / level[0, 1, k])
    assert gain == pytest.approx(6 * (5 / 10) ** 2, abs=0.05)
    assert 10 * np.log10(roll[0, 0, k] / level[0, 0, k]) == pytest.approx(-6 * ((10 / 10) ** 2 - (5 / 10) ** 2), abs=0.05)


def test_lever_arm_shifts_the_sonar():
    sc = scene()
    ins = Instrument("t", ToneBurst(400e3, 1e-4), Beam(0.5), Receiver(None), Recording(1000, None, 100.0),
                     lever_m=(3.0, 1.0, 2.0))
    im = render(sc, line(sc, 2, heading=90.0), ins)
    assert im.altitude[0] == pytest.approx(H - 2)
    assert np.nanmean(im.x[0, :, 200:300]) == pytest.approx(203.0, abs=0.1)          # forward is east
    assert np.nanmean(im.y[0, :, 200:300]) == pytest.approx(199.0, abs=0.1)          # starboard is south


def test_previous_ping_is_folded_to_its_ambiguity_range():
    sc = scene()
    ping = 0.16                                                   # ambiguity range 120 m
    far = render(sc, line(sc, 2, ping_s=0.3), device(samples=2000, rmax=200.0)).expected_power
    im = render(sc, line(sc, 3, ping_s=ping), device(), experimental=Experimental(range_ambiguity=True)).expected_power
    assert (im[0, :, :190] == 0).all()                            # nothing before the first ping
    assert np.allclose(im[1, 0, 20:180].reshape(-1, 10).sum(1), far[0, 0, 1220:1380].reshape(-1, 10).sum(1), rtol=0.02, atol=0)


def test_near_field_beam_joins_the_far_field_and_is_wide_when_close():
    sc = scene()
    ins, exp = device(beam=Beam(0.4, near_field=False)), Experimental(near_field_beam=True)
    a, b = render(sc, line(sc, 2), ins).expected_power[0, 0], render(sc, line(sc, 2), ins, experimental=exp).expected_power[0, 0]
    r = (np.arange(1000) + 0.5) * 0.1
    lam, length = 1500 / 400e3, ins.beam.aperture(1500 / 400e3)

    def total(rr):                                                # separate integral with its own grid
        s = np.linspace(-length / 2, length / 2, 1501)
        x = np.linspace(-6 * length, 6 * length, 1201)
        f = trapezoid(np.exp(1j * np.pi / lam / rr * (x[:, None] - s) ** 2), s, axis=1) / length
        return trapezoid(abs(f) ** 4, x)

    for i in (300, 600, 990):
        ang = np.linspace(-0.02, 0.02, 20001)
        want = total(r[i]) / (r[i] * trapezoid(ins.beam.horizontal_power(np.sin(ang), lam), ang))
        assert b[i - 5:i + 5].sum() / a[i - 5:i + 5].sum() == pytest.approx(want, rel=0.06)


def test_noise_has_the_requested_level():
    sc = scene()
    im = render(sc, line(sc, 300), device(snr=20.0), seed=3)
    p = (im.amplitude**2).mean((0, 1))
    k = int(50 / 0.1)
    y = math.sqrt(50**2 - H**2)
    lambert = (H / 50) ** 2 * 50 / y / (0.5 * 2**0.5)            # this bottom against the reference seen at 45 degrees
    noise = p[20:150].mean()
    assert 10 * np.log10((p[k - 15:k + 15].mean() - noise) / noise) == pytest.approx(20 + 10 * np.log10(lambert), abs=0.4)


def test_block_and_unsigned_formats():
    a = np.random.default_rng(0).rayleigh(size=(3, 2, 500))
    b = Recording(500, 1e-4, number_format="block").store(a)
    assert np.abs(b - a).max() < 2.0**-12 and (b <= a).all()
    c = Recording(500, 1e-4, number_format="uint", bits=8, uint_median=100).store(a)
    assert c.max() == 255 and (c == np.floor(c)).all()


def test_same_ground_new_speckle():
    w = demo_world(200, 1)
    sc = Scene(w)
    tr = Trajectory.above_bottom(w, *demo_track(w, 6)[:3], 0.0, 0.3)
    run = lambda s, t: Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=30.0).simulate(sc, tr, s, t)
    a, b, c = run(1, 5), run(2, 5), run(1, 6)
    assert np.array_equal(a.expected_power, b.expected_power) and not np.array_equal(a.amplitude, b.amplitude)
    assert not np.array_equal(a.expected_power, c.expected_power)
    assert np.array_equal(a.amplitude, run(1, 5).amplitude)


def test_result_does_not_depend_on_the_chunk():
    w = demo_world(200, 1)
    sc, ins = Scene(w), from_profile("klein_3000h_445", alternative=("pulse_us",), snr_db=30.0)
    tr = Trajectory.above_bottom(w, *demo_track(w, 9)[:3], 0.0, 0.16)
    e = Experimental(range_ambiguity=True)
    a, b = render(sc, tr, ins, chunk=2, experimental=e), render(sc, tr, ins, chunk=9, experimental=e)
    assert np.allclose(a.expected_power, b.expected_power, rtol=1e-4, atol=0)


def test_legacy_mode_is_the_old_engine():
    sc = scene(cls=MUD)                                           # flat ground needs no gain tables: seconds instead of minutes
    tr = line(sc, 40)
    al = tr.z - sc.world.height(torch.tensor(tr.x), torch.tensor(tr.y)).numpy()
    old = simulate(sc.world, tr.x, tr.y, al, tr.heading, profiles.load("legacy_v4").sonar(), FLAT, device="cpu", seed=4)
    new = Simulator("legacy_v4", "legacy_v4").simulate(sc, tr, seed=4)
    assert np.array_equal(old.db, new.db) and np.array_equal(old.label, new.label)


def test_nothing_unknown_is_filled_in_silently():
    with pytest.raises(MissingValue, match="beam_deg"):
        Simulator("edgetech_2205_120")
    with pytest.raises(MissingValue, match="pulse_us"):
        Simulator("klein_3000h_445")
    with pytest.raises(MissingValue):
        Simulator("edgetech_2205_120", "legacy_v4")
    s = Simulator("edgetech_2205_120", alternative=("beam_deg",), snr_db=30.0)
    text = " ".join(s.instrument.assumptions)
    assert all(k in text for k in ("beam_deg", "window", "tvg", "vertical", "snr_db"))
    with pytest.raises(ValueError, match="experimental"):
        Simulator("edgetech_2205_120", alternative=("beam_deg",), snr_db=30.0, experimental=Experimental(near_field_beam=True))


def test_rock_is_brighter_than_mud():
    out = [render(scene(cls=c), line(scene(), 2), device()).expected_power[0, 0, 300:900].sum() for c in (ROCK, MUD)]
    assert out[0] > 10 * out[1]


def test_readers(tmp_path):
    (tmp_path / "a.asc").write_text("ncols 3\nnrows 2\nxllcorner 10\nyllcorner 20\ncellsize 2\n"
                                    "NODATA_value -9999\n-1 -2 -3\n-4 -5 -6\n")
    s = Scene.from_bathymetry(tmp_path / "a.asc", classes=ROCK)
    assert (s.world.x0, s.world.y1, s.world.cell_m, s.world.depth[1, 2], s.world.classes[0, 0]) == (10, 24, 2, -6, ROCK)
    (tmp_path / "b.asc").write_text("ncols 2\nnrows 2\nxllcenter 10\nyllcenter 20\ncellsize 2\n"
                                    "NODATA_value -9999\n-1 -9999\n-4 -5\n")
    with pytest.raises(ValueError, match="gaps"):
        Scene.from_bathymetry(tmp_path / "b.asc")
    (tmp_path / "t.csv").write_text("t,x,y,depth,heading\n0,0,0,5,350\n1,1,2,7,10\n")
    t = Trajectory.from_csv(tmp_path / "t.csv", [0.5])
    assert (t.x[0], t.z[0], round(t.heading[0] % 360, 6) % 360) == (0.5, -6.0, 0.0)
    with pytest.raises(ValueError, match="outside"):
        Trajectory.from_csv(tmp_path / "t.csv", [2.0])


def test_frequency_changes_the_level_by_the_class_slope():
    w = World(np.full((400, 400), -50.0, np.float32), np.full((400, 400), ROCK, np.uint8), 1.0, 0.0, 400.0)
    flat_rock = dict(sediment_slope_deg=0.0, rock_strength_db=-80.0, rock_strength_from_depth=False)
    p = [render(Scene(w, Seabed(frequency_slope=(0.0, 0.0, v, 0.0), **flat_rock), sound_speed=1500.0), line(scene(), 2), device())
         .expected_power[0, 0, 400] for v in (0.0, 0.5)]
    assert 10 * np.log10(p[1] / p[0]) == pytest.approx(0.5 * 10 * math.log10(400 / 445), abs=1e-3)


def test_map_detail_replaced_by_random_relief_is_not_counted_twice():
    wave = 8.0
    z = (-50 + np.sin(2 * np.pi * np.arange(400) / wave))[None].repeat(400, 0).astype(np.float32)
    x = torch.linspace(100, 300, 5001, dtype=torch.float64)
    size = lambda sc: float(_Ground(sc, 0, torch.device("cpu"), 445.0).base(x, torch.full_like(x, 200.0)).std() * 2**0.5)
    assert size(scene(z)) == pytest.approx(1.0, abs=0.06)                             # no random relief: map kept
    rough = Scene(World(z, np.zeros(z.shape, np.uint8), 1.0, 0.0, 400.0), Seabed(map_detail="replace"))
    assert size(rough) == pytest.approx(math.exp(-2 * (math.pi * 2.5 / wave) ** 2), abs=0.02)

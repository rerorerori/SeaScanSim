"""Every test here stands for a fault that an outside audit found, or planted and the other quick tests missed."""
import math
import struct
from dataclasses import replace

import numpy as np
import pytest

import seascansim as ss
from seascansim import aperture, waveform
from seascansim.xtf import sonar_position, write_xtf

C, F = 1500.0, 445e3
LAM = C / F
ENGINES = pytest.mark.parametrize("engine", ["reference", "fast"])


def scene(h=10.0, east=0.0, north=0.0, cell=1.0, n=160, ridge=None):
    """Plane h below z = 0 in the middle of the map, rising by east and north per metre."""
    x = (np.arange(n) + 0.5 - n / 2) * cell
    z = -h + east * x[None] - north * x[:, None] + 0.0
    if ridge:
        z = z + ridge[1] * (abs(x - ridge[0]) < 0.6 * cell)[None]
    return ss.Scene(ss.World(z.astype("f4"), np.zeros((n, n), np.uint8), cell, -n / 2 * cell, n / 2 * cell), ss.Seabed(sediment_slope_deg=0.0),
                    sound_speed=C)


def sonar(beam=3.0, samples=400, rng=40.0, pulse=1e-4, lever=(0.0, 0.0, 0.0), near=False, freq=F, **receiver):
    return ss.Instrument("a", waveform.ToneBurst(freq, pulse), ss.Beam(beam, near_field=near), ss.Receiver(**{"snr_db": None, **receiver}),
                         ss.Recording(samples, max_range_m=rng), lever)


def still(n=1, dt=0.2, pitch=0.0, **kw):
    return ss.Trajectory(np.arange(n) * dt, 0.0, 0.0, 0.0, kw.pop("heading", 0.0), pitch, **kw)


def run(sc, ins, track, engine="reference", exp=None, seed=1, normalize=False, **kw):
    return ss.Simulator(ins, engine=engine, mode="experimental" if exp else "physics", experimental=exp, normalize=normalize, **kw).simulate(sc, track, seed)


# the beam -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("taper", aperture.TAPERS)
def test_field_on_the_axis_far_away_is_one(taper):
    assert abs(aperture.field(1e7, [0.0], LAM, 0.8, taper)[0]) == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("deg", [0.2, 5.0, 50.0, 120.0])
def test_beam_has_the_width_that_was_asked_for(deg):
    length = ss.Beam(deg).aperture(LAM)
    assert np.sinc(length / LAM * math.sin(math.radians(deg / 2))) ** 2 == pytest.approx(0.5, abs=1e-6)


def test_vertical_beam_takes_a_number():
    assert ss.Beam(1.0, 40.0).vertical_db(10.0) == pytest.approx(-1.5)


@ENGINES
def test_forward_movement_during_the_ping_weakens_the_echo(engine):
    """Sent from one place and heard at another: integral |b(x - s/2)|^2 |b(x + s/2)|^2, every element of the antenna at its own distance.
    Two pings are enough to know the speed."""
    speed, beam = 5.0, 0.21
    track = ss.Trajectory([0.0, 0.2], 0.0, [0.0, 0.2 * speed], 0.0, 0.0)
    ins, rays = sonar(beam, 300, 60.0, near=True), ss.Numerics(101, 1)
    move = ss.Experimental(in_ping=ss.InPing(True, False, False))
    a, b = run(scene(), ins, track, engine, move, numerics=rays), run(scene(), ins, track, engine, numerics=rays)
    length = ins.beam.aperture(LAM)
    el = (np.arange(600) + 0.5) / 600 * length - length / 2
    for r0 in (30.0, 50.0):
        k = int(np.argmin(abs(a.slant_range - r0)))
        r, x = a.slant_range[k], np.linspace(-1.6, 1.6, 1281)
        f = np.array([abs(np.exp(2j * np.pi / LAM * (np.hypot(r, q - el) - r)).mean()) ** 2 for q in x])
        s = speed * 2 * r / C
        want = np.sum(np.interp(x - s / 2, x, f) * np.interp(x + s / 2, x, f)) / np.sum(f * f)
        assert want < 0.8
        assert a.expected_power[0, 1, k] / b.expected_power[0, 1, k] == pytest.approx(want, rel=0.02)


@ENGINES
def test_sonar_on_a_boom_of_a_turning_vehicle(engine):
    """A sonar 3 m to starboard of the navigation point sees what a sonar on its own path sees."""
    t = np.arange(5) * 0.1
    track = ss.Trajectory(t, 0.0, 2.0 * t, 0.0, 25.0 * t)
    x, y, z = sonar_position(track, (0.0, 3.0, 0.0))
    own = ss.Trajectory(t, x, y, z, 25.0 * t)
    move = ss.Experimental(in_ping=ss.InPing(True, True, True))
    a = run(scene(), sonar(0.5, lever=(0.0, 3.0, 0.0)), track, engine, move).expected_power[1:4]
    b = run(scene(), sonar(0.5), own, engine, move).expected_power[1:4]
    far = slice(200, 390)
    assert np.allclose(a[..., far], b[..., far], rtol=0.01)


# the ground ---------------------------------------------------------------------------------------------------------------------

@ENGINES
@pytest.mark.parametrize("pitch", [-65.0, 45.0, 65.0])
def test_total_echo_of_a_slope_under_a_strongly_pitched_sonar(pitch, engine):
    """Sum over directions on the unit sphere: dA = R^2 dOmega / cos(incidence). No ground cells and no search for the ground.
    Pitched 65 degrees towards falling ground the beam nearly grazes it: 15 rays then miss 0.05 dB, 61 rays 0.006 dB."""
    east, north, h, far, beam = 0.08, -0.21, 10.0, 40.0, 7.0
    sc = scene(h, east, north, n=400)
    got = run(sc, sonar(beam, 800, far), still(pitch=pitch), engine, numerics=ss.Numerics(61 if abs(pitch) > 45 else 15, 1)).expected_power.sum()
    k, t, total = ss.Beam(beam).aperture(LAM) / LAM, math.radians(pitch), 0.0
    phi = (np.arange(4000) + 0.5) / 4000 * np.pi
    for u in (np.arange(400) + 0.5) / 200 - 1:                     # sine of the angle from the plane across the antenna
        ahead, side = u / k, math.sqrt(1 - (u / k) ** 2)
        down = side * np.sin(phi) * math.cos(t) - ahead * math.sin(t)
        slope = down + east * side * np.cos(phi) + north * (ahead * math.cos(t) + side * np.sin(phi) * math.sin(t))
        with np.errstate(divide="ignore"):
            r = np.where((down > 0) & (slope > 0), h / slope, np.inf)
        ok = r < far
        total += np.sum(np.sinc(u) ** 4 * slope[ok] / r[ok] ** 2 * 10 ** (-0.2 * sc.water.absorption(F / 1e3) * r[ok]))
    total *= np.pi / 4000 / 200 / k / math.sqrt(1 + east**2 + north**2)
    assert 10 * math.log10(got / total) == pytest.approx(0, abs=0.01)


@ENGINES
def test_length_of_a_short_shadow(engine):
    """A ridge of 0.3 m, 30 m to the side and seen from 10 m: 0.3 * 30 / 9.7 = 0.93 m of ground are dark."""
    sc = scene(cell=0.05, n=1400, ridge=(30.0, 0.3))
    im = run(sc, sonar(3.0, 3600, 36.0, 1e-5), still(), engine)
    far = im.slant_range[im.shadow[0, 1] & (im.slant_range > 25)]
    ground = np.sqrt(far**2 - 100)
    assert ground.max() - ground.min() == pytest.approx(0.928, abs=0.05)


@ENGINES
def test_hidden_ground_has_a_visible_share_of_zero(engine):
    im = run(scene(ridge=(15.0, 5.0)), sonar(), still(), engine, soft_labels=True)
    dark = im.shadow[0, 1] & (im.slant_range > 21) & (im.slant_range < 24)
    assert dark.sum() > 20 and np.array_equal(im.visible_share[0, 1, dark], np.zeros(dark.sum()))


# the receiver -------------------------------------------------------------------------------------------------------------------

@ENGINES
def test_looks_do_not_change_the_mean_power(engine):
    power = lambda looks: np.mean(run(scene(), sonar(looks=looks, tvg="full"), still(40), engine).amplitude[:, :, 120:].astype(float) ** 2)
    assert power(4) / power(1) == pytest.approx(1, abs=0.04)


@pytest.mark.parametrize("looks", [1, 3])
def test_clean_power_is_the_square_of_a_record_without_noise(looks):
    im = run(scene(), sonar(looks=looks), still(2))
    assert np.allclose(im.meta["clean_power"], (im.amplitude.astype(float) * im.meta["scale"]) ** 2, rtol=1e-4)


def test_echo_stays_in_its_range_cell():
    """Bright ground in the last 2 m only: nothing may turn up at the start, and its near edge stays where it is."""
    w = scene().world
    classes = np.zeros(w.classes.shape, np.uint8)
    classes[:, 80 + 30:] = ss.ROCK
    levels = ((0, -200.0), (1, 0.0), (2, 0.0), (3, 0.0), (255, 0.0))
    sc = ss.Scene(ss.World(w.depth, classes, 1.0, w.x0, w.y1), ss.Seabed(sediment_slope_deg=0.0, rock_strength_db=-200.0), sound_speed=C,
                  scattering=ss.Scattering(level_db=levels))
    chirp = replace(sonar(3.0, 340, 34.0), waveform=waveform.Chirp(430e3, 460e3, 5e-4))     # its echo is centred on the arrival time
    im = run(sc, chirp, still(200, 0.05))
    got, want = im.meta["clean_power"][:, 1].mean(0), im.expected_power[:, 1].mean(0)
    assert got[:200].max() < 1e-6 * got.max()
    bright = lambda p: p[300:325].sum() / p[325:334].mean()        # cells
    assert bright(got) == pytest.approx(bright(want), abs=0.35)


def test_block_format_cuts_and_does_not_round():
    a = np.array([[[1.0, 0.99, 0.30, 0.26, 0.24, 0.01]]])
    assert np.array_equal(ss.Recording(6, max_range_m=6.0, number_format="block", bits=3).store(a, fixed=True)[0, 0] * 4 % 1, np.zeros(6))
    assert np.all(ss.Recording(6, max_range_m=6.0, number_format="block", bits=3).store(a, fixed=True) <= a + 1e-7)


# settings -----------------------------------------------------------------------------------------------------------------------

@ENGINES
def test_speckle_grid_follows_a_short_antenna(engine):
    """A beam of 10 degrees at 900 kHz has an antenna of 8 mm: a fixed grid of 2 cm lost whole pings."""
    shared = ss.Experimental(overlap_speckle=True)
    track = ss.Trajectory(np.arange(12) * 0.1, 0.0, np.arange(12) * 0.013, 0.0, 0.0)
    im = run(scene(), sonar(4.0, 160, 16.0, freq=900e3), track, engine, shared)
    assert np.isfinite(im.amplitude).all() and (im.amplitude[:, :, 110:].mean((1, 2)) > 0).all()
    with pytest.raises(ValueError, match="2 cm"):
        run(scene(), sonar(10.0, 160, 16.0, freq=900e3), track, engine, shared)


@pytest.mark.parametrize("length", [0.021, 0.05, 0.19])
def test_speckle_of_a_short_antenna_ends_after_its_length(length):
    n, edges = 2, np.array([0.0, 100.0])
    same = lambda d: aperture.Speckle([0.0, d], edges, np.zeros((n, 1)), np.zeros((n, 1)), LAM, length, "uniform", 5)
    rho = []
    for d in (0.0, 0.3 * length, 1.3 * length):
        a = next(same(d).draw(np.zeros(20000, int)))[1]
        rho.append(abs(np.mean(a[0] * a[1].conj())) / np.mean(abs(a) ** 2))
    assert rho[0] == pytest.approx(1, abs=1e-5) and 0.2 < rho[1] < 0.95 and rho[2] < 0.04


@ENGINES
def test_pings_right_after_each_other(engine):
    """0.3 - 0.2 is a little less than 0.1 in floating point."""
    ins = sonar(samples=100, rng=75.0)
    assert run(scene(), ins, still(5, 0.1), engine).amplitude.shape[0] == 5
    with pytest.raises(ValueError, match="previous record"):
        run(scene(), ins, still(5, 0.0999), engine)


@ENGINES
def test_looks_given_as_2_0(engine):
    assert np.array_equal(run(scene(), sonar(looks=2.0), still(), engine).amplitude, run(scene(), sonar(looks=2), still(), engine).amplitude)


def test_class_named_twice():
    with pytest.raises(ValueError, match="twice"):
        ss.Scattering(level_db=(*ss.Scattering().level_db, (0, 6.0)))


def test_map_in_feet_is_refused(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    for epsg, fine in ((2263, False), (32632, True)):
        name = tmp_path / f"{epsg}.tif"
        with rasterio.open(name, "w", driver="GTiff", height=3, width=3, count=1, dtype="float32", crs=f"EPSG:{epsg}",
                           transform=rasterio.transform.from_origin(5e5, 2e5, 10, 10)) as f:
            f.write(np.full((3, 3), -20, "f4"), 1)
        if fine:
            assert ss.Scene.from_bathymetry(name).world.cell_m == 10
        else:
            with pytest.raises(ValueError, match="foot"):
                ss.Scene.from_bathymetry(name)


# XTF ----------------------------------------------------------------------------------------------------------------------------

def packets(path):
    raw, out = path.read_bytes()[1024:], []
    while raw:
        size = struct.unpack_from("<I", raw, 10)[0]
        out.append(raw[:size])
        raw = raw[size:]
    return out


def test_xtf_times_positions_and_reach(tmp_path):
    t = np.array([0.0, 0.2, 0.55, 0.93])
    track = ss.Trajectory(t, 5.0, 7.0 + t, 0.0, 0.0)
    im = run(scene(), sonar(samples=50, lever=(4.0, 1.5, 0.0)), track)
    write_xtf(tmp_path / "a.xtf", im, track, C, 445.0)
    for i, p in enumerate(packets(tmp_path / "a.xtf")):
        assert p[20] + p[21] / 100 == pytest.approx(t[i], abs=0.011)
        assert struct.unpack_from("<dd", p, 128) == pytest.approx((7.0 + t[i], 5.0))
        assert struct.unpack_from("<dd", p, 160) == pytest.approx((11.0 + t[i], 6.5))
        for o in (256, 256 + 64 + 100):
            assert struct.unpack_from("<f", p, o + 4)[0] == pytest.approx(40.0, rel=1e-6)
            assert struct.unpack_from("<f", p, o + 16)[0] == pytest.approx(80.0 / C, rel=1e-6)


@ENGINES
def test_xtf_holds_the_pose_that_was_simulated(tmp_path, engine):
    """Pitch added within the ping lifts a sonar 8 m ahead by 8 sin(1 deg); depth and altitude must add up to the bottom."""
    track = still(3)
    move = ss.Experimental(in_ping=ss.InPing(time_s=np.array([0.0, 1.0]), pitch_deg=1.0))
    im = run(scene(20.0), sonar(samples=50, lever=(8.0, 0.0, 0.0)), track, engine, move)
    write_xtf(tmp_path / "a.xtf", im, track, C, 445.0)
    for p in packets(tmp_path / "a.xtf"):
        depth, altitude = struct.unpack_from("<ff", p, 192)
        assert depth == pytest.approx(-8 * math.sin(math.radians(1)), abs=1e-4) and depth + altitude == pytest.approx(20, abs=1e-3)
        assert struct.unpack_from("<fff", p, 204) == pytest.approx((1.0, 0.0, 0.0), abs=1e-5)


def test_xtf_range_axis(tmp_path):
    im = run(scene(), sonar(samples=1, rng=16.0, pulse=1e-4), still())
    write_xtf(tmp_path / "a.xtf", im, still(), C, 445.0)
    assert struct.unpack_from("<f", packets(tmp_path / "a.xtf")[0], 260)[0] == pytest.approx(16.0)
    for bad in (0.0, np.nan):
        im.slant_range[:] = bad
        with pytest.raises(ValueError, match="range steps"):
            write_xtf(tmp_path / "b.xtf", im, still(), C, 445.0)

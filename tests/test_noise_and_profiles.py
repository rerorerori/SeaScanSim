import numpy as np
import pytest

from seascansim import ROCK, Scattering, Scene, Seabed, Trajectory, World, profiles
from seascansim.instrument import from_profile
from seascansim.physics import Experimental, InPing, Numerics, render
from seascansim.profiles import MissingValue
from seascansim.rock_fine import RockFine

FLAT = Seabed(sediment_slope_deg=0.0, rock_strength_db=-2000.0, rock_strength_from_depth=False, frequency_slope=(0.0,) * 4)


def world(classes):
    return World(np.zeros((120, 160), np.float32), classes, 1.0, -80.0, 60.0)


def track(n, step=0.24):
    t = np.arange(n) * 0.1
    return Trajectory(t, np.zeros(n), np.arange(n) * step - 10, np.full(n, 10.0), np.zeros(n))


def test_noise_must_be_given():
    with pytest.raises(MissingValue, match="noise"):
        from_profile("klein_3000h_445", ("pulse_us",))
    i = from_profile("klein_3000h_445", ("pulse_us", "snr_db"))
    assert i.receiver.snr_db == 50.9 and any("snr_db = 50.9 (assumed" in a for a in i.assumptions)
    assert from_profile("klein_3000h_445", ("pulse_us",), snr_db=None).receiver.snr_db is None
    with pytest.raises(MissingValue):
        from_profile("edgetech_2205_120", ("beam_deg", "vertical_beam_deg", "tilt_deg", "window"))
    with pytest.raises(KeyError):                                 # the Klein assumption is not offered for another device
        from_profile("edgetech_2205_120", ("beam_deg", "snr_db"))


def test_devices_share_no_fitted_value():
    k, e = profiles.load("klein_3000h_445"), profiles.load("edgetech_2205_120")
    for name, q in k.values.items():
        if q["status"] == "fitted":
            assert e.values.get(name, {"value": None})["value"] is None, name


def test_class_number_alone_changes_nothing():
    g = np.random.default_rng(0)
    a = np.repeat(np.repeat(g.integers(0, 4, (10, 14)), 12, 0), 12, 1)[:120, :160].astype(np.uint8)
    b = np.roll(a, 17, 1)
    law = Scattering(tuple((c, 0.0) for c in (0, 1, 2, 3, 255)))
    ins = from_profile("klein_3000h_445", ("pulse_us", "snr_db"), max_range_m=50.0, samples=512)
    e = Experimental(ping_gain_db=(0.5, 1.0))
    x, y = (render(Scene(world(c), FLAT, law), track(16), ins, seed=3, experimental=e) for c in (a, b))
    assert np.array_equal(x.amplitude, y.amplitude) and not np.array_equal(x.label, y.label)


@pytest.mark.parametrize("rays,ok", [(7, False), (25, True)])
def test_rays_of_a_moving_near_field_beam(rays, ok):
    """The change of echo with a small extra yaw rate must agree with a dense sum over the beam."""
    n, t = 6, np.arange(-1.0, 3.0, 0.005)
    ins = from_profile("klein_3000h_445", ("pulse_us",), snr_db=None, max_range_m=72.0, samples=256)
    sc = Scene(world(np.zeros((120, 160), np.uint8)), FLAT)

    def level(rate, r):
        e = Experimental(near_field_beam=True, antenna_m=0.815, in_ping=InPing(True, True, True, t, t * rate))
        return render(sc, track(n), ins, experimental=e, numerics=Numerics(r, 1)).expected_power[:, 1].mean(0)

    def change(r):
        d = 10 * np.log10(level(2.5, r)[95:230] / level(-2.5, r)[95:230])   # 27 to 65 m
        return d.reshape(-1, 15).mean(1)

    if ok:
        assert abs(change(rays) - change(61)).max() < 0.1
    else:
        with pytest.warns(UserWarning, match="undersample"):
            assert abs(change(rays) - change(61)).max() > 1.0


def test_sediment_on_rock_acts():
    rock = np.full((120, 160), ROCK, np.uint8)
    ins = from_profile("klein_3000h_445", ("pulse_us",), snr_db=None, max_range_m=50.0, samples=256)
    out = [render(Scene(world(rock), Seabed(rock_strength_db=-2000.0, rock_strength_from_depth=False, sediment_on_rock=s)), track(4), ins,
                  numerics=Numerics(3, 1)).expected_power for s in (False, True)]
    rough = [np.std(np.diff(np.log(p[:, :, 90:]), axis=0)) for p in out]    # change from ping to ping: no range trend
    assert rough[1] > 0.05 and rough[1] > 5 * rough[0]


def test_ray_rule():
    from seascansim.physics import rays_needed, rays_reach_from
    lam = 1500 / 445e3
    assert rays_needed(30, 0.815, lam) == 53 and rays_needed(13, 0.815, lam) == 109 and rays_needed(5.5, 0.815, lam) == 247
    assert rays_needed(100, 0.5, 1500 / 120e3) == 21 and rays_needed(30, 0.37, 1500 / 900e3) == 27
    for r in (5, 9, 14):
        assert rays_reach_from(rays_needed(r, 0.815, lam), 0.815, lam) <= r


def test_coarse_map_is_announced():
    import warnings as W
    z = np.random.default_rng(0).normal(-20, .3, (40, 40)).astype("f4")
    c = np.full(z.shape, ROCK, "u1")
    ins = from_profile("klein_3000h_445", pulse_us=100.0, max_range_m=30.0, samples=64, snr_db=None)
    for cell, said in ((1.0, False), (2.0, True)):
        w = World(z, c, cell, 0.0, 40 * cell)
        m = 20 * cell
        tr = Trajectory.above_bottom(w, np.array([m, m]), np.array([m, m + .3]), 8.0, np.zeros(2), np.array([0.0, .13]))
        with W.catch_warnings(record=True) as got:
            W.simplefilter("always")
            render(Scene(w), tr, ins, numerics=Numerics(7, 1), device="cpu")
        assert any("depth map cell" in str(g.message) for g in got) == said


def test_fine_rock_relief():
    rng = np.random.default_rng(3)
    z = np.kron(rng.normal(0, .15, (30, 40)), np.ones((4, 4))).astype("f4")
    ins = from_profile("klein_3000h_445", pulse_us=100.0, max_range_m=40.0, samples=128, snr_db=None)

    def image(cls, fine):
        w = World(z, np.full(z.shape, cls, "u1"), 1.0, -80.0, 60.0)
        return render(Scene(w), track(3), ins, experimental=Experimental(rock_fine=fine), numerics=Numerics(5, 1)).expected_power

    plain = image(ROCK, None)
    same = image(ROCK, RockFine(-15.0, 1.0))                # law equal to the map strength: nothing may change
    lit = (plain > 0) & (same > 0)
    assert np.median(abs(10 * np.log10(same[lit] / plain[lit]))) < 0.02
    assert abs(10 * np.log10(image(ROCK, RockFine(-5.0, 1.0))[lit].clip(1e-30) / plain[lit])).mean() > 1.0
    assert np.array_equal(image(0, None), image(0, RockFine(-5.0, 1.0)))      # sand is untouched

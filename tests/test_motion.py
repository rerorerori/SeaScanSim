import numpy as np
import pytest
import torch

from seascansim import MUD, ROCK, Attitude, Motion, Seabed, Sonar, Water, World, random_yaw, simulate
from seascansim.motion import LineMotion, chirp_range_shift_m, cw_doppler_loss_db, line_field

CPU = "cpu"
N, DT, STEP = 64, 0.13, 0.325                                  # 2.5 m/s
WATER = Water()
C = WATER.sound_speed()


def line(n=N):
    return np.full(n, 130.0), 100 + np.arange(n) * STEP, np.full(n, 12.0), np.zeros(n)


def flat(cls=0, size=260):
    return World(np.full((size, size), -30.0, np.float32), np.full((size, size), cls, np.uint8), 1.0, 0.0, size)


def ramp(yaw=0.0, pitch=0.0, roll=0.0, n=N):
    """Constant rates in deg/s, zero at the middle of the line."""
    t = np.arange(-0.5, n * DT + 0.5, 0.01)
    c = t - n * DT / 2
    return Attitude(t, yaw * c, pitch * c, roll * c)


def lm(attitude=None, n=N, **kw):
    return LineMotion(Motion(DT, attitude, **kw), np.full(n, 12.0), STEP, Sonar(), 1500.0, 3)


def overlap_db(r, d):
    x = np.arange(-3, 3, 0.004)
    p = np.abs(line_field(r, x, 1500 / 445e3, 0.48)) ** 2
    return 10 * np.log10((np.interp(x - d / 2, x, p) * np.interp(x + d / 2, x, p)).sum() / (p * p).sum())


def test_no_attitude_keeps_the_level():
    e = lm().combiner(1, 0, N, torch.device(CPU))(torch.ones(N * 3, 2048))
    assert float((10 * torch.log10(e)).abs().max()) < 0.05


@pytest.mark.parametrize("rate", [1.0, -1.0, 2.0])
def test_yaw_rate_gives_the_independent_overlap_loss(rate):
    """Opposite change on the two sides; compared with a separate Fresnel integral."""
    n = 24                                                     # short: the yaw itself must stay small
    m = lm(ramp(yaw=rate, n=n), n)
    for side in (-1, 1):
        e = 10 * torch.log10(m.combiner(side, 0, n, torch.device(CPU))(torch.ones(n * 3, 2048)))[n // 2]
        for r in (50.0, 75.0, 97.0):
            tau, y = 2 * r / 1500, np.sqrt(r * r - 144)
            d0 = STEP / DT * tau
            want = overlap_db(r, d0 - side * y * np.radians(rate) * tau) - overlap_db(r, d0)
            assert float(e[int(r / 100 * 2048)]) == pytest.approx(want, abs=0.12)


def test_constant_yaw_and_pitch_move_the_footprint_without_loss():
    t = np.array([-1.0, 20.0])
    m = lm(Attitude(t, np.full(2, 1.0), np.full(2, 1.0)))
    base = lm()
    r = np.array([99.0])
    y = np.sqrt(99.0**2 - 144)
    for side in (-1, 1):
        shift = (m.centre(side, r) - base.centre(side, r))[N // 2, 0]
        assert shift == pytest.approx(12 * np.tan(np.radians(1)) - side * y * np.tan(np.radians(1)), abs=0.01)
        e = m.combiner(side, 0, N, torch.device(CPU))(torch.ones(N * 3, 2048))[:, 246:]   # beyond the water column
        assert float((10 * torch.log10(e)).abs().max()) < 0.05


def test_image_feature_moves_with_yaw():
    """A mud/sand border across the track is met later (starboard beam looks aft) when the bow points to starboard."""
    w = flat()
    w.classes[:140] = MUD                                      # north of y = 120
    x, y, al, hd = line(150)
    y = y - 10
    t = np.array([-1.0, 40.0])
    quiet = Sonar(gain_common_db=0.0, gain_opposite_db=0.0)
    cross = {}
    for name, yaw in (("zero", 0.0), ("yaw", 2.0)):
        rec = simulate(w, x, y, al, hd, quiet, Seabed(sediment_slope_deg=0.0, mud_offset_db=-15.0), device=CPU,
                       motion=Motion(DT, Attitude(t, np.full(2, yaw))))
        for side in (0, 1):
            band = rec.db[:, side][:, 780:830].mean(1)          # ~78.6 m
            cross[name, side] = np.argmax(band < (band[:20].mean() + band[-20:].mean()) / 2) * STEP
            lab = rec.label[:, side, 805]
            assert np.argmax(lab == MUD) * STEP == pytest.approx(cross[name, side], abs=0.8)
    want = np.sqrt(78.6**2 - 144) * np.tan(np.radians(2.0))
    assert cross["yaw", 1] - cross["zero", 1] == pytest.approx(want, abs=0.7)
    assert cross["yaw", 0] - cross["zero", 0] == pytest.approx(-want, abs=0.7)


def test_roll_needs_a_pattern_and_acts_oppositely():
    t = np.array([-1.0, 20.0])
    a = Attitude(t, roll_deg=np.full(2, 2.0))
    ones, dev = torch.ones(N * 3, 2048), torch.device(CPU)
    assert float((10 * torch.log10(lm(a).combiner(1, 0, N, dev)(ones))).abs().max()) < 0.05
    ang = np.linspace(-90, 90, 721)
    m = lm(a, vertical_pattern=(ang, -12.041 * ((ang - 15) / 40) ** 2))
    k = int(12 / np.sin(np.radians(10)) / 100 * 2048)          # grazing angle 10 deg
    p, s = (float(10 * torch.log10(m.combiner(q, 0, N, dev)(ones))[N // 2, k]) for q in (-1, 1))
    b = lambda x: -12.041 * ((x - 15) / 40) ** 2
    assert s == pytest.approx(2 * (b(8.0) - b(10.0)), abs=0.05) and p == pytest.approx(2 * (b(12.0) - b(10.0)), abs=0.05)


def test_random_yaw_has_the_requested_size_and_cutoff():
    a = random_yaw(2000, 0.14, 10.0, seed=1)
    assert a.yaw_deg.std() == pytest.approx(0.14, rel=0.1)
    f = np.fft.rfftfreq(len(a.yaw_deg), a.time_s[1])
    p = np.abs(np.fft.rfft(a.yaw_deg * np.hanning(len(a.yaw_deg)))) ** 2
    assert p[f > 11].sum() / p.sum() < 1e-3
    lo, hi = (p[(f > c * 0.9) & (f < c * 1.1)].mean() for c in (2.0, 8.0))
    assert lo / hi == pytest.approx((64 + 0.09) / (4 + 0.09), rel=0.3)


def test_random_yaw_makes_opposite_ping_changes():
    n = 400
    x, y, al, hd = line(n)
    y = y - 60
    bed, quiet = Seabed(sediment_slope_deg=0.0), Sonar(gain_common_db=0.0)
    sd = {}
    for name, m in (("still", Motion(DT)), ("yaw", Motion(DT, random_yaw(n * DT + 1, seed=2)))):
        db = simulate(flat(), x, y, al, hd, quiet, bed, device=CPU, motion=m).db[:, :, 700:900].mean(2)
        sd[name] = ((db[:, 0] - db[:, 1]) / 2).std(), ((db[:, 0] + db[:, 1]) / 2).std()
    assert sd["yaw"][0] > 3 * sd["still"][0] and sd["yaw"][0] > 1.5 * sd["yaw"][1]


def test_speckle_memory_matches_theory_and_reaches_the_image():
    m = lm()
    m.spacing = 0.1
    rho = m.speckle_memory(1, NODES_OUT := 128)
    assert rho[0].max() == 0 and rho[5, int(0.5 * NODES_OUT)] == pytest.approx(0.771, abs=0.01)
    m.spacing = 0.3
    assert m.speckle_memory(1, 128)[5, 127] == pytest.approx(0.109, abs=0.01)
    n = 200
    y = 100 + np.arange(n) * 0.1
    got = {}
    for on in (False, True):
        rec = simulate(flat(), np.full(n, 130.0), y, np.full(n, 12.0), np.zeros(n),
                       Sonar(gain_common_db=0.0, noise_margin_db=20.0), Seabed(sediment_slope_deg=0.0), device=CPU,
                       motion=Motion(0.13, correlated_speckle=on))
        p = 10 ** (rec.db[:, 1, 400:600] / 10)
        p = p / p.mean(0)
        got[on] = np.corrcoef(p[1:].ravel(), p[:-1].ravel())[0, 1]
    assert abs(got[False]) < 0.03 and got[True] == pytest.approx(0.594, abs=0.06)


def test_chunks_join_with_motion():
    n = 560
    w = flat(ROCK, 400)
    x, y, al, hd = np.full(n, 200.0), 100 + np.arange(n) * STEP, np.full(n, 12.0), np.zeros(n)
    bed = Seabed(rock_gamma_shape=None, rock_strength_from_depth=False)
    q, att = Sonar(gain_common_db=0.0), random_yaw(n * DT + 1, seed=3)
    a = simulate(w, x, y, al, hd, q, bed, device=CPU, seed=1, motion=Motion(DT, att)).db
    t = np.arange(n) * DT
    k = 480                                                    # the same pings rendered in another chunk
    b = simulate(w, x[k:], y[k:], al[k:], hd[k:], q, bed, device=CPU, seed=2, motion=Motion(t[k:], att)).db
    for s in (slice(505, 520), slice(530, 545)):
        c = np.corrcoef(a[s, 1, 200:900].ravel(), b[s.start - k:s.stop - k, 1, 200:900].ravel())[0, 1]
        assert c > 0.8


@pytest.mark.parametrize("bad", ["times", "short", "large", "nan"])
def test_bad_motion_is_rejected(bad):
    t = np.arange(0, 20, 0.05)
    m = {"times": lambda: Motion(np.zeros(N)), "short": lambda: Motion(DT, Attitude(t[:10], t[:10] * 0)),
         "large": lambda: Motion(DT, Attitude(t, np.full(len(t), 20.0))),
         "nan": lambda: Motion(DT, Attitude(t, np.full(len(t), np.nan)))}[bad]()
    with pytest.raises(ValueError):
        simulate(flat(), *line(), device=CPU, motion=m)


def test_doppler_estimates():
    assert cw_doppler_loss_db(4.41, 445, 100e-6) == pytest.approx(1.0, abs=0.01)
    assert chirp_range_shift_m(0.5, 445, 3e-3, 30e3) == pytest.approx(0.02225)

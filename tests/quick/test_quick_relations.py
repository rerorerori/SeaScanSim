"""Relations that hold without knowing the right answer: change the input in a known way, the output must change in a known way.

The scene is lopsided on purpose: slope, step, three grounds, heading, pitch, roll and an off-centre sonar. A symmetric scene hides
swapped sides and signs. Differences are relative, because echo powers are about 1e-9. The idea of several relations comes from an
external review; the expected values are derived here.
"""
import math

import numpy as np
import pytest

import seascansim as ss

N, ALT = 80, 14.0
ENGINES = ("reference", "fast")
# random relief belongs to a place on the map: it would change when the map is moved
STILL = ss.Seabed(sediment_slope_deg=0.0, rock_strength_db=-200.0, rock_strength_from_depth=False, mixed_rock_fraction=0.0,
                  frequency_slope=(0.0, 0.0, 0.0, 0.0))


class Loss(ss.Water):
    """Water with a given loss, dB/m one way."""
    def __init__(self, db_m):
        super().__init__()
        object.__setattr__(self, "db_m", db_m)

    def absorption(self, f_khz):
        return self.db_m


def lopsided():
    e, s = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5)                 # s grows to the south
    z = -50 + 0.07 * (e - 40) - 0.04 * (s - 40) + 0.6 * np.sin(e / 5 + 0.7) * np.cos(s / 7)
    z[:, 62:] += 1.5
    c = np.zeros((N, N), np.uint8)
    c[:, :25], c[30:48, 50:58], c[:30, 30:36] = ss.ROCK, ss.MUD, ss.MIXED
    return z.astype(np.float32), c


def device(lever=(0.8, -0.45, 0.3), freq=445e3, pulse=60e-6, rmax=40.0, n=100, **receiver):
    receiver.setdefault("snr_db", None)
    return ss.Instrument("r", ss.waveform.ToneBurst(freq, pulse), ss.Beam(0.5, 45.0, 22.0), ss.Receiver(**receiver),
                         ss.Recording(samples=n, max_range_m=rmax), lever)


def track(heading=23.0, pitch=-4.0, roll=7.0, x=40.0, y=40.0, z=-50 + ALT, speed=1.5, dt=0.1):
    h, t = math.radians(heading), np.arange(2) * dt
    return ss.Trajectory(t, x + speed * t * math.sin(h), y + speed * t * math.cos(h), np.full(2, z), np.full(2, heading), pitch, roll)


def run(engine, z, c, tr, ins=None, law=None, cell=1.0, x0=0.0, y1=None, loss=0.1, seed=3, bed=STILL):
    sc = ss.Scene(ss.World(z, c, cell, x0, N * cell if y1 is None else y1), bed, law or ss.Scattering(), Loss(loss), 1500.0)
    return ss.Simulator(ins or device(), numerics=ss.Numerics(11, 4), normalize=False, engine=engine).simulate(sc, tr, seed, 0, "cpu")


def same_power(a, b, tol, share=1.0):
    """Largest relative difference where both see ground; cells seen by one only must be rare."""
    both, one = (a > 0) & (b > 0), (a > 0) ^ (b > 0)
    assert both.sum() > 150 and one.mean() <= 1 - share + 0.01
    d = np.abs(a[both] / b[both] - 1)
    assert np.quantile(d, share) < tol, (float(np.quantile(d, share)), float(d.max()))


@pytest.mark.parametrize("engine", ENGINES)
def test_mirrored_world_swaps_the_sides(engine):
    z, c = lopsided()
    a = run(engine, z, c, track())
    b = run(engine, z[:, ::-1].copy(), c[:, ::-1].copy(), track(-23.0, -4.0, -7.0), device((0.8, 0.45, 0.3)))
    same_power(a.expected_power, b.expected_power[:, ::-1], 2e-3)
    m = np.isfinite(a.x) & np.isfinite(b.x[:, ::-1])
    assert np.abs(a.x + b.x[:, ::-1] - N)[m].max() < 0.02 and np.abs(a.y - b.y[:, ::-1])[m].max() < 0.02
    assert abs(np.log(a.expected_power[:, 0].sum() / a.expected_power[:, 1].sum())) > 0.1          # the sides do differ


@pytest.mark.parametrize("engine", ENGINES)
def test_quarter_turn_and_shift_of_everything_change_nothing(engine):
    z, c = lopsided()
    a = run(engine, z, c, track())
    tr = track()
    turned = ss.Trajectory(tr.t, tr.y + 200, N - tr.x + 300, tr.z - 11, tr.heading + 90, tr.pitch, tr.roll)           # clockwise
    b = run(engine, np.rot90(z, -1).copy() - 11, np.rot90(c, -1).copy(), turned, x0=200.0, y1=300.0 + N)
    same_power(a.expected_power, b.expected_power, 2e-3)
    m = np.isfinite(a.x) & np.isfinite(b.x)
    assert np.abs(b.x - 200 - a.y)[m].max() < 0.02 and np.abs(b.y - 300 - (N - a.x))[m].max() < 0.02


@pytest.mark.parametrize("engine", ENGINES)
def test_lever_arm_equals_a_moved_vehicle(engine):
    """Positions of the sonar worked out here from the written convention: bow up, starboard down, heading clockwise from north."""
    z, c = lopsided()
    tr, (f, s, d) = track(), (0.8, -0.45, 0.3)
    h, p, r = (math.radians(v) for v in (23.0, -4.0, 7.0))
    s, d = s * math.cos(r) - d * math.sin(r), s * math.sin(r) + d * math.cos(r)
    f, d = f * math.cos(p) + d * math.sin(p), -f * math.sin(p) + d * math.cos(p)
    moved = ss.Trajectory(tr.t, tr.x + f * math.sin(h) + s * math.cos(h), tr.y + f * math.cos(h) - s * math.sin(h), tr.z - d, tr.heading, tr.pitch, tr.roll)
    same_power(run(engine, z, c, tr).expected_power, run(engine, z, c, moved, device((0.0, 0.0, 0.0))).expected_power, 2e-3)


@pytest.mark.parametrize("engine", ENGINES)
def test_everything_twice_as_large(engine):
    """Lengths, wavelength and pulse doubled, loss per metre halved: the same picture at a quarter of the power (area x4, r^-4 / 16).
    Without rock: one rock cell makes the engine smooth the whole map by 2.5 m, a length that does not scale."""
    z, c = lopsided()
    c = np.where(c > 0, ss.MUD, 0).astype(np.uint8)
    a = run(engine, z, c, track(), loss=0.1)
    tr = track()
    big = ss.Trajectory(tr.t * 2, tr.x * 2, tr.y * 2, tr.z * 2, tr.heading, tr.pitch, tr.roll)
    b = run(engine, z * 2, c, big, device((1.6, -0.9, 0.6), 222.5e3, 120e-6, 80.0), cell=2.0, loss=0.05)
    same_power(a.expected_power, b.expected_power * 4, 5e-3)
    assert b.first_return == pytest.approx(2 * a.first_return, rel=1e-4)


@pytest.mark.parametrize("engine", ENGINES)
def test_class_strength_enters_linearly_and_by_name(engine):
    z, c = lopsided()
    base = dict(ss.Scattering().level_db)
    p = []
    for gain in (1, 2, 4):
        p.append(run(engine, z, c, track(), law=ss.Scattering(tuple((base | {ss.ROCK: 10 * math.log10(gain)}).items()))).expected_power.astype(float))
    m = p[1] > p[0] * 1.001
    assert m.sum() > 50 and (p[2] - p[0])[m] == pytest.approx(3 * (p[1] - p[0])[m], rel=2e-3, abs=0)
    swap = base | {ss.ROCK: base[ss.MUD], ss.MUD: base[ss.ROCK]}
    c2 = c.copy()
    c2[c == ss.ROCK], c2[c == ss.MUD] = ss.MUD, ss.ROCK
    a, b = run(engine, z, c, track()), run(engine, z, c2, track(), law=ss.Scattering(tuple(swap.items())))
    same_power(a.expected_power, b.expected_power, 1e-5)
    assert ((a.label == ss.ROCK) == (b.label == ss.MUD)).all() and (a.label == ss.ROCK).any()


@pytest.mark.parametrize("engine", ENGINES)
def test_one_more_power_of_the_cosine_is_the_cosine(engine):
    """Tilted plane: the cosine follows from the plane, the sonar position and the reported ground position."""
    e, s = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5)
    z = (-50 + 0.12 * (e - 40) - 0.07 * (40 - s)).astype(np.float32)             # rises to the east, falls to the north
    c, tr = np.zeros((N, N), np.uint8), track(roll=0.0, pitch=0.0, speed=0.0)
    a, b = (run(engine, z, c, tr, device((0.0, 0.0, 0.0)), law=ss.Scattering(exponent=p)) for p in (2.0, 3.0))
    zg = -50 + 0.12 * (a.x - 40) - 0.07 * (a.y - 40)
    dx, dy, dz = 40 - a.x, 40 - a.y, -50 + ALT - zg
    cos = (-0.12 * dx + 0.07 * dy + dz) / np.sqrt(dx**2 + dy**2 + dz**2) / math.sqrt(1 + 0.12**2 + 0.07**2)
    m = (a.expected_power > 0) & (a.slant_range > 1.2 * ALT) & (a.slant_range < 30)
    assert m.sum() > 100 and (b.expected_power / np.where(m, a.expected_power, 1))[m] == pytest.approx(cos[m], rel=0.01)


@pytest.mark.parametrize("engine", ENGINES)
def test_loss_and_receiver_gains_act_by_their_formula(engine):
    z, c = lopsided()
    a, b = (run(engine, z, c, track(), loss=v) for v in (0.05, 0.15))
    m = (a.expected_power > 0) & (a.slant_range > 1.2 * ALT)
    assert 10 * np.log10(a.expected_power[m] / b.expected_power[m]) == pytest.approx((0.2 * np.broadcast_to(a.slant_range, a.expected_power.shape))[m], rel=0.02)
    none, spread, full, slope = (run(engine, z, c, track(), device(**k), loss=0.1).amplitude.astype(float) for k in
                                 (dict(tvg="none"), dict(tvg="spreading"), dict(tvg="full"), dict(tvg="none", gain_slope_db_m=-0.1)))
    r = np.broadcast_to(a.slant_range, none.shape)
    m = (none > 0) & (r > 1.2 * ALT)
    g = lambda q: 20 * np.log10(q[m] / none[m])
    for got, want in ((g(spread), 40 * np.log10(r[m])), (g(full), 40 * np.log10(r[m]) + 0.2 * r[m]), (g(slope), -0.1 * r[m])):
        assert np.ptp(got - want) < 0.05                                          # constant gains are free


@pytest.mark.parametrize("engine", ENGINES)
def test_ground_behind_a_wall_cannot_be_seen(engine):
    z, c = np.full((N, N), -50.0, np.float32), np.zeros((N, N), np.uint8)
    z[:, 52:54] += 7.0
    tr = track(0.0, 0.0, 0.0)
    hidden, lit = c.copy(), c.copy()
    hidden[:, 56:63], lit[:, 20:28] = ss.MUD, ss.MUD                              # wall shadow reaches 7 * 13 / 7 = 13 m behind x = 54
    a, b, d = (run(engine, z, k, tr, device((0.0, 0.0, 0.0)), law=ss.Scattering(tuple((dict(ss.Scattering().level_db) | {ss.MUD: 8.0}).items()))) for k in (c, hidden, lit))
    same_power(a.expected_power, b.expected_power, 1e-5)
    assert not (b.label == ss.MUD).any() and (d.expected_power[:, 0].sum() > 1.5 * a.expected_power[:, 0].sum())

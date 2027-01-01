import numpy as np
import pytest

from seascansim import MUD, ROCK, SEDIMENT, Beam, Instrument, Receiver, Recording, Scene, Simulator, Trajectory, World, waveform
from seascansim.xtf import to_lat_lon, write_xtf

xt = pytest.importorskip("pyxtf")


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    c = np.full((60, 120), SEDIMENT, "u1")
    c[:, 80:], c[:, :30] = ROCK, MUD
    w = World(np.full(c.shape, -30.0, "f4"), c, 1.0, -60.0, 60.0)
    n = 12
    tr = Trajectory.above_bottom(w, np.linspace(0, 1, n), 30 + np.arange(n) * .3, np.full(n, 9.0), np.full(n, -10.0), ping_s=.15, pitch=2.0, roll=-3.0)
    im = Simulator(pulse_us=100.0, max_range_m=50.0, samples=333, snr_db=30.0).simulate(Scene(w), tr, seed=1)
    path = tmp_path_factory.mktemp("xtf") / "a.xtf"
    return im, tr, path, write_xtf(path, im, tr, 1500.0, 445.0, .21)


def test_an_independent_reader_gets_the_record_back(record):
    im, tr, path, factor = record
    head, packets = xt.xtf_read(str(path))
    pings = packets[xt.XTFHeaderType.sonar]
    assert len(pings) == 12 and head.NumberOfSonarChannels == 2 and head.ChanInfo[0].BytesPerSample == 2
    for i, p in enumerate(pings):
        port, star = (np.asarray(q, float) for q in p.data)
        want = np.minimum(im.amplitude[i].astype(float) * factor, 65535)
        assert abs(port[::-1] - want[0]).max() <= .51 and abs(star - want[1]).max() <= .51
        assert p.SensorXcoordinate == pytest.approx(tr.x[i]) and p.SensorYcoordinate == pytest.approx(tr.y[i])
        assert p.SensorHeading == pytest.approx(350) and p.SensorPitch == pytest.approx(2) and p.SensorRoll == pytest.approx(-3)
        assert p.SensorPrimaryAltitude == pytest.approx(9, abs=.01) and p.SensorDepth == pytest.approx(21, abs=.01)
        assert p.ping_chan_headers[1].SlantRange == pytest.approx(50, abs=.2) and p.ping_chan_headers[0].NumSamples == 333
        assert p.SoundVelocity == 750 and p.Second + p.HSeconds / 100 == pytest.approx(.15 * i, abs=.011)
    assert (path.stat().st_size - 1024) % 64 == 0


def test_wrong_input_is_refused(record, tmp_path):
    im, tr, *_ = record
    short = Trajectory(tr.t[:5], tr.x[:5], tr.y[:5], tr.z[:5], tr.heading[:5])
    with pytest.raises(ValueError):
        write_xtf(tmp_path / "b.xtf", im, short, 1500.0, 445.0)


def test_positions_in_degrees(record, tmp_path):
    im, tr, *_ = record
    write_xtf(tmp_path / "c.xtf", im, tr, 1500.0, 445.0, origin_lat_lon=(50.0, -1.0), tilt_deg=15.0)
    head, packets = xt.xtf_read(str(tmp_path / "c.xtf"))
    p = packets[xt.XTFHeaderType.sonar][-1]
    lat, lon = to_lat_lon(tr.x[-1], tr.y[-1], (50.0, -1.0))
    assert head.NavUnits == 3 and head.ChanInfo[1].TiltAngle == pytest.approx(15)
    assert (p.SensorYcoordinate, p.SensorXcoordinate) == pytest.approx((lat, lon), abs=1e-12)


def test_degrees_agree_with_a_geodesic_library():
    pyproj = pytest.importorskip("pyproj")
    x, y = np.array([0.0, 3000.0, -2000.0]), np.array([0.0, 2000.0, -3000.0])
    lat, lon = to_lat_lon(x, y, (50.0, -1.0))
    az, _, d = pyproj.Geod(ellps="WGS84").inv(np.full(3, -1.0), np.full(3, 50.0), lon, lat)
    assert np.hypot(d * np.sin(np.radians(az)) - x, d * np.cos(np.radians(az)) - y).max() < 3.0


def test_bad_origin_is_refused():
    with pytest.raises(ValueError):
        to_lat_lon(0.0, 0.0, (95.0, 0.0))


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_sensor_fields_hold_the_sonar_and_not_the_navigation_point(engine, tmp_path):
    w = World(np.full((100, 100), -30.0, "f4"), np.zeros((100, 100), "u1"), 1.0, 0.0, 100.0)
    n = np.arange(4.0)
    tr = Trajectory(n * .15, 50 + n * .1, 50 + 0 * n, -20 + 0 * n, 90 + 0 * n)                     # eastwards, level
    ins = Instrument("x", waveform.ToneBurst(445e3, 1e-4), Beam(0.5, 50.0, 20.0), Receiver(None), Recording(samples=200, max_range_m=40.0), (1.0, 0.5, 2.0))
    im = Simulator(ins, engine=engine).simulate(Scene(w), tr)
    write_xtf(tmp_path / "s.xtf", im, tr, 1500.0, 445.0)
    p = xt.xtf_read(str(tmp_path / "s.xtf"))[1][xt.XTFHeaderType.sonar][0]
    assert (p.SensorXcoordinate, p.SensorYcoordinate) == pytest.approx((51.0, 49.5)) and (p.ShipXcoordinate, p.ShipYcoordinate) == pytest.approx((50, 50))
    assert p.SensorDepth == pytest.approx(22) and p.SensorPrimaryAltitude == pytest.approx(8, abs=.01)

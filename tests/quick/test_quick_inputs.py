"""A setting that makes no sense stops the run. Before, many of these passed in silence and some changed the picture."""
import numpy as np
import pytest

import seascansim as ss
from seascansim.rock_fine import RockFine

NAN, INF = float("nan"), float("inf")
GOOD = {ss.Trajectory: dict(t=np.arange(3.0), x=np.zeros(3), y=np.zeros(3), z=np.zeros(3), heading=np.zeros(3)),
        RockFine: dict(at_db=-5.0, slope=1.0), ss.Beam: dict(horizontal_deg=0.3), ss.Receiver: dict(snr_db=30.0), ss.Recording: dict(samples=10, max_range_m=10.0),
        ss.waveform.ToneBurst: dict(center_hz=445e3, duration_s=1e-4), ss.waveform.Chirp: dict(f0_hz=1e5, f1_hz=2e5, duration_s=1e-3),
        ss.Instrument: dict(name="x", waveform=None, beam=None, receiver=None, recording=None),
        ss.World: dict(depth=np.zeros((3, 3)), classes=np.zeros((3, 3), "u1"))}
BAD = [
    *[(ss.Seabed, k, v) for k in ("sediment_slope_deg", "rock_outer_scale_m", "mixed_patch_m", "ripple_wavelength_m", "rock_strength_patch_m",
                                  "rock_strength_spread_db", "ripple_steepness") for v in (NAN, INF, -1.0)],
    (ss.Seabed, "mixed_patch_m", 0.0), (ss.Seabed, "rock_outer_scale_m", 0.0), (ss.Seabed, "mixed_rock_fraction", 1.5), (ss.Seabed, "rock_strength_db", NAN),
    (ss.Seabed, "sediment_slope_deg", 50.0), (ss.Seabed, "sediment_slope_deg", "5"), (ss.Seabed, "frequency_slope", (0.1, 0.2, 0.3)),
    (ss.Seabed, "rock_strength_shape", "flat"), (ss.Seabed, "map_detail", "smooth"),
    (ss.Scattering, "exponent", NAN), (ss.Scattering, "exponent", -1.0), (ss.Scattering, "level_db", ((0, 0.0), (2, 8.0))),
    (ss.Scattering, "level_db", ((0, NAN), (1, 3.0), (2, 8.0), (3, -7.0), (255, 0.0))),
    (ss.Beam, "tilt_deg", NAN), (ss.Beam, "tilt_deg", 120.0), (ss.Beam, "vertical_floor_db", 40.0), (ss.Beam, "horizontal_deg", 0.0),
    (ss.Receiver, "snr_db", NAN), (ss.Receiver, "snr_range_m", 0.0), (ss.Receiver, "looks", 1.5), (ss.Receiver, "looks", 0), (ss.Receiver, "gain_slope_db_m", INF),
    (ss.Recording, "samples", 10.5), (ss.Recording, "samples", 0), (ss.Recording, "max_range_m", NAN),
    (ss.waveform.ToneBurst, "duration_s", NAN), (ss.waveform.ToneBurst, "center_hz", INF), (ss.waveform.Chirp, "f1_hz", NAN), (ss.waveform.Chirp, "f1_hz", 1e5),
    (ss.Instrument, "lever_m", (0.0, NAN, 0.0)), (ss.Instrument, "lever_m", (1.0, 2.0)),
    (ss.InPing, "yaw_deg", NAN), (ss.InPing, "time_s", np.array([0.0, 2.0, 1.0])), (ss.InPing, "time_s", np.array([0.0, NAN])),
    (ss.Experimental, "antenna_m", -1.0), (ss.Experimental, "ping_gain_db", (1.0, -1.0)), (ss.Experimental, "ping_gain_db", (1.0,)),
    (ss.Experimental, "ping_gain_db", (NAN, 1.0)), (RockFine, "slope", NAN), (RockFine, "below_m", 0.0),
    (ss.Trajectory, "pitch", 89.0), (ss.Trajectory, "z", NAN), (ss.Trajectory, "t", np.array([0.0, 0.0, 1.0])),
    (ss.World, "x0", NAN), (ss.World, "y1", INF), (ss.World, "cell_m", -1.0), (ss.World, "depth", np.zeros(3)), (ss.World, "objects", 1.0),
]


@pytest.mark.parametrize("cls,name,value", BAD, ids=[f"{c.__name__}.{n}={str(v)[:12]}" for c, n, v in BAD])
def test_bad_setting_is_refused(cls, name, value):
    cls(**GOOD.get(cls, {}))                                      # the rest of the input is fine
    with pytest.raises(ValueError):
        cls(**GOOD.get(cls, {}) | {name: value})


def test_plain_lists_are_accepted_as_maps():
    w = ss.World([[-10.0, -10.0], [-10.0, -10.0]], [[0, 0], [0, 2]])
    assert w.depth.shape == (2, 2) and w.classes[1, 1] == ss.ROCK


@pytest.mark.parametrize("name,value", [("temperature_c", NAN), ("temperature_c", 290.0), ("salinity", -1.0), ("depth_m", -30.0), ("ph", 81.0)])
def test_bad_water_is_refused_by_the_scene(name, value):
    w = ss.World(**GOOD[ss.World])
    ss.Scene(w)
    with pytest.raises(ValueError, match=name):
        ss.Scene(w, water=ss.Water(**{name: value}))

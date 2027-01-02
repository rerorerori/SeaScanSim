"""The names and arguments promised in docs/API.md. Additions at the end are fine; anything else breaks user code."""
import inspect
import pathlib

import pytest

import seascansim as ss
from seascansim import waveform, xtf

STABLE = {
    ss.World: "depth classes cell_m x0 y1 objects",
    ss.Scene: "world seabed scattering water sound_speed",
    ss.Scattering: "level_db exponent",
    ss.Water: "temperature_c salinity depth_m ph",
    ss.Trajectory: "t x y z heading pitch roll",
    ss.Trajectory.above_bottom: "world x y altitude heading ping_s pitch roll",
    ss.Trajectory.from_csv: "path ping_times",
    ss.Scene.from_bathymetry: "path classes kw",
    ss.Beam: "horizontal_deg vertical_deg tilt_deg vertical_floor_db near_field",
    ss.Receiver: "snr_db snr_range_m looks tvg gain_slope_db_m snr_reference",
    ss.Recording: "samples sample_s max_range_m number_format bits uint_median",
    ss.Instrument: "name waveform beam receiver recording lever_m assumptions",
    ss.from_profile: "profile alternative changes",
    waveform.ToneBurst: "center_hz duration_s window",
    waveform.Chirp: "f0_hz f1_hz duration_s window",
    ss.Numerics: "rays sub",
    ss.Simulator: "sensor mode experimental numerics normalize soft_labels engine settings",
    ss.Simulator.simulate: "self scene track seed terrain_seed device",
    ss.Image: "amplitude label shadow x y slant_range first_return altitude expected_power",
    xtf.write_xtf: "path image track sound_speed_m_s frequency_khz beam_deg start top origin_lat_lon tilt_deg",
}


@pytest.mark.parametrize("what", STABLE, ids=lambda w: w.__qualname__)
def test_arguments(what):
    have, want = list(inspect.signature(what).parameters), STABLE[what].split()
    rest = ("settings", "changes", "kw")                          # **keywords may move when an argument is added
    assert [a for a in have if a not in rest][:len([a for a in want if a not in rest])] == [a for a in want if a not in rest]


def test_class_codes_and_seabed():
    assert (ss.SEDIMENT, ss.MIXED, ss.ROCK, ss.MUD, ss.UNKNOWN) == (0, 1, 2, 3, 255)
    for name in "rock_strength_db rock_strength_from_depth rock_outer_scale_m sediment_slope_deg ripple_wavelength_m ripple_steepness \
ripple_heading_deg mixed_rock_fraction frequency_slope map_detail".split():
        assert hasattr(ss.Seabed(), name)


def test_every_public_name_is_in_the_list():
    page = pathlib.Path(__file__).parents[2] / "docs" / "API.md"
    if not page.exists():
        pytest.skip("only in the source tree")
    text = page.read_text(encoding="utf8")
    assert [n for n in ss.__all__ if f"`{n}`" not in text and n not in ("profiles", "waveform")] == []

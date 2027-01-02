"""Settings for training data: random draws on four scales (instrument, line, ping, cell).

Rules: every range is ASSUMED unless its source is named; ranges are wide on purpose and are not a description of any survey.
Quantities that depend on each other are drawn together. A class changes only its echo level and its relief. Speckle, noise,
gain and recorder settings are drawn without looking at the class map, so they cannot give the label away.
"""
from dataclasses import dataclass

import numpy as np

from .config import MIXED, MUD, ROCK, SEDIMENT, UNKNOWN, Seabed
from .instrument import HALF_POWER, Beam, Instrument, Receiver, Recording
from .motion import random_yaw
from .physics import Experimental, InPing
from .scene import Scattering
from .water import Water
from .waveform import ToneBurst


@dataclass(frozen=True)
class Draw:
    instrument: Instrument
    seabed: Seabed
    scattering: Scattering
    water: Water
    experimental: Experimental
    values: dict                             # every drawn number, for the data set's metadata


def draw(survey: int, line: int, duration_s: float, max_range_m=100.0, frequency_khz=445.0, samples=1024, seed=0,
         rock="uniform") -> Draw:
    """survey: one instrument with one set of settings. line: one track of it. The same numbers give the same draw.

    duration_s: time from the first ping to the last reception.
    rock: "uniform" gives all rock of a line one roughness (as before). "varied" puts smooth and rough rock on one line. Its
    centre, spread and patch size span what the 1 m depth maps of 28 lines in three areas show in their 13-33 m waves (within a line
    9 dB, between lines 3 dB, correlation 1/e at about 23 m). That shorter waves vary alike is ASSUMED.
    "organized" keeps the values of "uniform" (-19 to -9 dB) but lets them change from place to place on one line (patch 25 m).
    "bounded" does the same between the two rock types measured by Olson et al. 2016: abraded (-31 dB at 5-6 cm) and plucked (0 dB).
    An even spread between them is ASSUMED. "varied" has no upper limit and makes some rock rougher than either.
    """
    if rock not in ("uniform", "varied", "organized", "bounded"):
        raise ValueError('rock must be "uniform", "varied", "organized" or "bounded"')
    varied, rock_kind = rock == "varied", rock
    a, b = np.random.default_rng([seed, 1, survey]), np.random.default_rng([seed, 2, survey, line])
    v = {}
    # instrument: pulse, aperture and noise belong together: a longer pulse carries more energy at the same power
    v["antenna_m"] = float(np.exp(a.uniform(np.log(0.45), np.log(1.0))))
    v["pulse_us"] = float(np.exp(a.uniform(np.log(25.0), np.log(100.0))))
    v["snr_db"] = float(a.uniform(32.0, 50.0) + 10 * np.log10(v["pulse_us"] / 50.0))
    v["looks"] = int(a.integers(1, 4))
    v["gain_slope_db_m"] = float(a.normal(0.0, 0.06))
    v["tilt_deg"] = float(a.uniform(10.0, 20.0))
    # line: water, bottom, vehicle
    v["temperature_c"], v["depth_m"] = float(b.uniform(4.0, 20.0)), float(b.uniform(10.0, 80.0))
    v["exponent"] = float(b.uniform(1.0, 3.0))
    # level on top of the echo that the roughness itself adds; centre from the calibrated preset (one survey), width assumed
    rock = float(np.clip(b.normal(-1.0, 3.0), -8.0, 6.0))
    v["rock_db"], v["mixed_db"] = rock, float(rock * b.uniform(0.0, 0.9) + b.normal(0.0, 1.0))
    v["mud_db"] = float(np.clip(b.normal(-5.0, 2.5), -11.0, 1.0))
    v["sediment_slope_deg"], v["rock_strength_db"] = float(b.uniform(2.0, 7.0)), float(b.uniform(-19.0, -9.0))
    if varied:                                                    # own stream: every other number stays as in "uniform"
        q = np.random.default_rng([seed, 3, survey, line])
        v["rock_strength_db"], v["rock_spread_db"] = float(q.uniform(-26.0, -12.0)), float(q.uniform(5.0, 12.0))
        v["rock_patch_m"] = float(q.uniform(15.0, 35.0))
    if rock_kind == "organized":
        v["rock_strength_db"], v["rock_spread_db"], v["rock_patch_m"] = -14.0, 10.0 / 12**0.5, 25.0
    if rock_kind == "bounded":
        v["rock_strength_db"], v["rock_spread_db"], v["rock_patch_m"] = -15.5, 31.0 / 12**0.5, 25.0
    v["motion"] = bool(b.random() < 0.5)                          # fading from motion or from a gain, never both
    v["yaw_rms_deg"] = float(b.uniform(0.02, 0.2)) if v["motion"] else 0.0
    v["gain_common_db"] = 0.0 if v["motion"] else float(b.uniform(0.0, 0.8))
    v["gain_opposite_db"] = 0.0 if v["motion"] else float(b.uniform(0.0, 1.2))
    yaw = None
    if v["motion"]:
        v["yaw_corner_hz"], v["yaw_seed"] = float(b.uniform(0.3, 3.0)), int(b.integers(2**31))
        q = random_yaw(duration_s + 2.0, v["yaw_rms_deg"], corner_hz=v["yaw_corner_hz"], seed=v["yaw_seed"])
        yaw = InPing(True, True, True, q.time_s - 0.5, q.yaw_deg)
    water = Water(temperature_c=v["temperature_c"], depth_m=v["depth_m"])
    lam = water.wavelength(frequency_khz)
    ins = Instrument("randomized", ToneBurst(frequency_khz * 1e3, v["pulse_us"] * 1e-6),
                     Beam(float(2 * np.degrees(np.arcsin(HALF_POWER * lam / v["antenna_m"]))), 40.0, v["tilt_deg"], near_field=False),      # exp holds the near field; snr_db was drawn for the far-field level
                     Receiver(v["snr_db"], looks=v["looks"], tvg="full", gain_slope_db_m=v["gain_slope_db_m"]),
                     Recording(samples, max_range_m=max_range_m), assumptions=("all values drawn at random",))
    exp = Experimental(near_field_beam=True, antenna_m=v["antenna_m"], overlap_speckle=True, in_ping=yaw,
                       ping_gain_db=None if v["motion"] else (v["gain_common_db"], v["gain_opposite_db"]))
    law = Scattering(((SEDIMENT, 0.0), (MIXED, v["mixed_db"]), (ROCK, rock), (MUD, v["mud_db"]), (UNKNOWN, 0.0)), v["exponent"])
    bed = Seabed(sediment_slope_deg=v["sediment_slope_deg"], rock_strength_db=v["rock_strength_db"],
                 rock_strength_spread_db=v.get("rock_spread_db", 0.0), rock_strength_patch_m=v.get("rock_patch_m", 25.0),
                 rock_strength_shape="uniform" if rock_kind in ("organized", "bounded") else "normal",
                 rock_strength_from_depth=False,              # otherwise the map overrides the drawn roughness
                 map_detail="replace")                        # the ranges were chosen with it
    return Draw(ins, bed, law, water, exp, v)

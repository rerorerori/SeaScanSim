"""Settings. Every value that was fitted to one instrument is marked as such."""
from dataclasses import dataclass, field

from ._check import number, numbers_of
from .water import Water

SEDIMENT, MIXED, ROCK, MUD, UNKNOWN = 0, 1, 2, 3, 255


@dataclass(frozen=True)
class ReferenceCurve:
    """Median recorded level and noise ceiling against range fraction (dB, arbitrary reference).

    Measured on one ~445 kHz towed sonar. It hides source level, beam pattern and time-varying gain,
    so it is valid for that instrument only; other frequencies are reached by an absorption transfer.
    """
    fraction: tuple = (0, .22, .38, .54, .62, .78, .86, .94, 1.)
    level_db: tuple = ()
    noise_range_m: tuple = ()
    noise_db: tuple = ()
    max_range_m: float = 100.0


REF_100 = ReferenceCurve(
    level_db=(57.5, 56.81, 51.70, 45.89, 43.43, 39.18, 37.43, 36.58, 36.3),
    noise_range_m=(47.5, 52.5, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87.5, 92.5),
    noise_db=(21.34, 19.59, 19.59, 19.59, 22.39, 24.5, 26.66, 29.16, 31.93, 34.62), max_range_m=100.0)
REF_75 = ReferenceCurve(
    level_db=(53.5, 52.66, 50.86, 45.03, 42.73, 38., 35.99, 34.88, 34.6),
    noise_range_m=(47.5, 52.5, 57.5, 62.5, 67.5),
    noise_db=(11.1, 11.1, 11.1, 17.12, 20.64), max_range_m=75.0)


@dataclass(frozen=True)
class Sonar:
    max_range_m: float = 100.0
    samples: int = 1024
    frequency_khz: float = 445.0
    beam_deg: float = 0.3                 # horizontal, at reference frequency
    beam_floor_m: float = 0.5             # near-field width
    receiver_sigma: float = 0.283         # receiver filter, in output samples (fitted)
    noise_margin_db: float = 6.0          # true noise below the measured ceiling (fitted)
    # ping-to-ping level changes, dB per range decile: common to both sides, and opposite on the two sides.
    # Measured statistics; the physical cause is not modelled. (share of slow part, its length in pings)
    gain_common_db: tuple = (.197, .21, .513, .649, .855, 1.073, 1.247, 1.377, 1.34, 1.104)
    gain_opposite_db: tuple = (.225, .211, .584, .939, 1.289, 1.63, 1.839, 1.938, 1.906, 1.491)
    gain_common_memory: tuple = (.92, 3.0)
    gain_opposite_memory: tuple = (.403, 4.012)
    reference: ReferenceCurve = field(default_factory=lambda: REF_100)
    reference_khz: float = 445.0
    reference_water: Water = field(default_factory=Water)


@dataclass(frozen=True)
class Seabed:
    # rock: stepped (plucked) outcrop spectrum of Olson et al. 2016, k^-4.36
    rock_strength_db: float = -13.0       # used where no local value is available
    rock_strength_from_depth: bool = True # local roughness from the 13-33 m waves of the depth map (cells <= 1.5 m)
    # smooth and rough rock on one map (off at 0): the strength in dB varies from place to place as a smooth Gaussian field
    # fixed to the ground, on top of the fixed value or of the one from the map. physics and fast engines only.
    rock_strength_spread_db: float = 0.0  # standard deviation, dB
    rock_strength_shape: str = "normal"   # distribution of the local values in dB: normal, or uniform (centre +- 1.73 spread)
    rock_strength_patch_m: float = 25.0   # distance over which the correlation falls to 1/e
    rock_outer_scale_m: float = 16.0
    rock_gamma_shape: float | None = 0.7  # residual heavy tail (fitted); None switches it off
    # sediment: random slopes after Lyons, Olson & Hansen 2022, k^-3.25
    sediment_slope_deg: float = 5.0       # rms slope in the resolved band (fitted)
    sediment_on_rock: bool = False
    mud_offset_db: float = -6.6           # mud minus sand (fitted, site-specific)
    mixed_rock_fraction: float = 0.03
    mixed_patch_m: float = 2.5
    # frequency dependence of the echo: level changes by 10 * slope * log10(f / reference), for sand, mixed, rock, mud.
    # Slopes above 100 kHz at 45 deg incidence, Fezzani et al. (2025), table 2: medium sand, muddy gravelly fine sand,
    # rough rock, sandy mud. One bay, 100-440 kHz; other frequencies are held at the nearest end of 100-445 kHz.
    frequency_slope: tuple = (0.09, 0.55, 0.18, -0.14)
    # sand ripples (off at 0): straight-crested waves with random bends, on sand only
    ripple_wavelength_m: float = 0.0
    ripple_steepness: float = 0.17        # height / wavelength of orbital ripples, Wiberg & Harris (1994)
    ripple_heading_deg: float = 0.0       # direction across the crests, clockwise from north
    # what happens to the depth map where random relief is added. "keep": the map stays as it is and only relief too fine for its
    # cells is added. "replace": its waves below about 10 m are smoothed away and the relief takes their place, for maps that are
    # too smooth or whose fine detail is noise. Ground without relief always stays as it is. legacy_v4 always replaces.
    map_detail: str = "keep"
    # empirical alternative to sediment slopes: log-normal texture, one value or one per range decile
    texture_db: tuple = (0.0,)
    texture_range_m: float = 0.933
    texture_along_m: float = 0.833

    def __post_init__(self):
        for k in ("rock_strength_db", "mud_offset_db", "ripple_heading_deg"):
            number(self, k)
        for k in ("rock_strength_spread_db", "ripple_wavelength_m", "ripple_steepness"):
            number(self, k, 0)
        for k in ("rock_strength_patch_m", "rock_outer_scale_m", "mixed_patch_m", "texture_range_m", "texture_along_m"):
            number(self, k, above=0)
        number(self, "rock_gamma_shape", above=0, none=True)
        number(self, "sediment_slope_deg", 0, 45)
        number(self, "mixed_rock_fraction", 0, 1)
        numbers_of(self, "frequency_slope", 4)
        numbers_of(self, "texture_db")
        if self.rock_strength_shape not in ("normal", "uniform"):
            raise ValueError("rock_strength_shape must be 'normal' or 'uniform'")
        if self.map_detail not in ("replace", "keep"):
            raise ValueError("map_detail must be 'replace' or 'keep'")

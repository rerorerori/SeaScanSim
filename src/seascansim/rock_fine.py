"""Fine rock relief with its own strength law. Experimental and off by default.

The depth map gives the strength of waves of about 13-33 m only. Without this the engine extends that strength to all shorter waves,
and on rock that looks smooth in the map the image is too smooth below about 1 m. The law gives the waves shorter than
below_m their own strength. It was fitted to image variance on two of three areas and checked on the third: an effective
parameter of that data set, not a measured seabed property. The relief is fixed to the ground."""
from dataclasses import dataclass

import torch

from ._check import number
from .surface import _complement, _field


@dataclass(frozen=True)
class RockFine:
    """Strength (dB, same scale as rock_strength_db) of waves shorter than below_m: at_dB + slope * (map strength in dB + 15)."""
    at_db: float
    slope: float
    below_m: float = 3.0

    def __post_init__(self):
        number(self, "at_db")
        number(self, "slope")
        number(self, "below_m", above=0)

    def tiles(self, seed, outer_m, terrain):
        """Long and short part of the rock relief of this terrain; with equal strengths they add up to it."""
        n, c, cpu = terrain.TILE_N, terrain.TILE_CELL, torch.device("cpu")
        first = torch.randint(2**31, (4,), generator=torch.Generator().manual_seed(seed)).tolist()[0]
        whole = lambda k2: 6.083e-3 * (k2 + 1 / outer_m**2) ** (-4.36 / 2) * _complement(k2)
        high = lambda k2: 1 - 1 / (1 + (k2 * self.below_m**2) ** 4)
        part = lambda f: _field(torch.Generator().manual_seed(first), lambda k2: whole(k2) * f(k2) ** 2, n, n, c, c, cpu)
        return part(lambda k2: 1 - high(k2)), part(high)

    def amplitude(self, amp):
        level = 20 * torch.log10(torch.as_tensor(amp).clamp(min=1e-4))
        return 10 ** ((self.at_db + self.slope * (level + 15)) / 20)


SURVEY = RockFine(-14.94, 0.26)   # all three development areas of one 445 kHz survey together

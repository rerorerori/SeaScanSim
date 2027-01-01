import math

import numpy as np
import pytest
import torch

from seascansim import Seabed, Sonar, Water, World, profiles, render, simulate
from seascansim.profiles import MissingValue, Profile

CPU = "cpu"


@pytest.mark.parametrize("key", profiles.available())
def test_every_shipped_profile_loads_and_names_its_sources(key):
    p = profiles.load(key)
    assert all(v["source"] for v in p.values.values() if v["status"] != "unknown")


def test_legacy_profile_equals_the_old_defaults():
    assert profiles.load("legacy_v4").sonar() == Sonar()


def test_klein_profile_uses_the_documented_beam():
    k = profiles.load("klein_3000h_445")
    assert k.sonar().beam_deg == 0.21 and k.unknown() == ["pulse_us", "tvg", "source_level_db"]


def test_unknown_receiver_is_refused_not_guessed():
    p = profiles.load("imagenex_sportscan_800")
    with pytest.raises(MissingValue, match="Echo levels cannot be simulated"):
        p.sonar()
    s = p.sonar(borrow_receiver_from="legacy_v4")
    assert (s.frequency_khz, s.beam_deg, s.max_range_m, s.samples) == (800.0, 0.7, 30.0, 250)
    assert s.gain_common_db == s.gain_opposite_db == 0.0            # another sonar's ping gain is never borrowed
    assert p.sonar("legacy_v4", alternative=("beam_deg",)).beam_deg == 3.0


@pytest.mark.parametrize("entry", [dict(value=1.0, status="unknown", source="x"), dict(value=None, status="fitted", source="x"),
                                   dict(value=1.0, status="documented", source=""), dict(value=1.0, status="guess", source="x")])
def test_inconsistent_entries_are_rejected(entry):
    with pytest.raises(ValueError):
        Profile("x", "x", "documented", "", dict(beam_deg=entry), {})


def test_shadow_length_follows_geometry():
    """A wall of height h at ground distance x hides the flat bottom up to x * a / (a - h) from a sonar at altitude a."""
    a, h, x = 10.0, 4.0, 20.0
    n = 12
    w = World(np.full((220, 220), -30.0, np.float32), np.zeros((220, 220), np.uint8), 0.25, 0.0, 55.0)
    w.depth[:, int(x / 0.25) + 40:int(x / 0.25) + 42] += h          # track at x = 10 m, wall 20 m to starboard
    s = Sonar(max_range_m=50.0, gain_common_db=0.0, gain_opposite_db=0.0, noise_margin_db=30.0)
    rec = simulate(w, np.full(n, 10.0), 20 + np.arange(n) * 0.3, np.full(n, a), np.zeros(n), s,
                   Seabed(sediment_slope_deg=0.0), device=CPU)
    p = np.median(10 ** (rec.db[:, 1] / 10), 0)
    g = np.sqrt(np.maximum(rec.slant_range**2 - a**2, 0))
    bright = np.median(p[(g > 12) & (g < 18)])
    dark = g[(g > x + 1) & (p < bright / 30)]
    assert dark.max() == pytest.approx(x * a / (a - h), abs=1.0)


def test_level_transfer_between_frequencies_is_absorption_only():
    """800 kHz against 445 kHz with the same receiver: the ratio must be exp(2 r (a1 - a2)), checked at three ranges."""
    w, dev = Water(), torch.device(CPU)
    p = profiles.load("imagenex_sportscan_800").sonar("legacy_v4")
    q = Sonar(**{f: getattr(p, f) for f in ("max_range_m", "samples", "receiver_sigma", "noise_margin_db")},
              reference=p.reference)
    db = 10 * torch.log10(render.snr_curve(p, w, dev) / render.snr_curve(q, w, dev)).numpy()
    r = (np.arange(len(db)) + 0.5) / len(db) * p.max_range_m
    for i in (len(r) // 4, len(r) // 2, len(r) - 1):
        assert db[i] == pytest.approx(-2 * r[i] * (w.absorption(800.0) - w.absorption(445.0)), abs=0.01)


def test_absorption_grows_with_frequency():
    a = [Water().absorption(f) for f in (100, 445, 800, 900)]
    assert all(math.isfinite(v) and v > 0 for v in a) and a == sorted(a)

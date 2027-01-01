import numpy as np
import pytest
import torch

from seascansim import MUD, ROCK, Seabed, Sonar, World, simulate, surface

CPU = "cpu"


def flat(cls=0, size=260):
    return World(np.full((size, size), -30.0, np.float32), np.full((size, size), cls, np.uint8), 1.0, 0.0, size)


def run(cls=0, sonar=None, bed=None, heading=0.0, n=60):
    d = np.arange(n) * 0.3 - n * 0.15
    a = np.radians(heading)
    s = sonar or Sonar(gain_common_db=0.0, gain_opposite_db=0.0)
    return simulate(flat(cls), 130 + d * np.sin(a), 130 + d * np.cos(a), np.full(n, 10.0), np.full(n, heading), s,
                    bed or Seabed(sediment_slope_deg=0.0), device=CPU)


def level(rec, lo=15, hi=25):
    k = (rec.slant_range > lo) & (rec.slant_range < hi)
    return 10 * np.log10((10 ** (rec.db[:, :, k] / 10)).mean())


@pytest.mark.parametrize("cls,slope", [(0, 0.09), (MUD, -0.14), (ROCK, 0.18)])
def test_frequency_slope_is_the_published_one(cls, slope):
    """Same sonar with and without the slope at 100 kHz; the slope alone must explain the difference."""
    q = dict(gain_common_db=0.0, gain_opposite_db=0.0)
    kw = dict(sediment_slope_deg=0.0, rock_strength_from_depth=False)
    a = level(run(cls, Sonar(frequency_khz=100.0, **q), Seabed(**kw)))
    b = level(run(cls, Sonar(frequency_khz=100.0, **q), Seabed(frequency_slope=(0, 0, 0, 0), **kw)))
    assert a - b == pytest.approx(10 * slope * np.log10(100 / 445), abs=0.03)


def test_reference_and_higher_frequencies_do_not_change_scattering():
    a = level(run(bed=Seabed(sediment_slope_deg=0.0, frequency_slope=(3, 3, 3, 3))))
    assert a == pytest.approx(level(run()), abs=1e-4)


def test_ripple_height_wavelength_and_direction():
    t = surface.Terrain(Seabed(ripple_wavelength_m=1.0, ripple_heading_deg=90.0), 0, torch.device(CPU))
    e, n = torch.meshgrid(torch.arange(0, 40, 0.05, dtype=torch.float64), torch.arange(0, 40, 0.5, dtype=torch.float64),
                          indexing="ij")
    h = t.ripples(e, n)
    assert float(h.max() - h.min()) == pytest.approx(0.17, abs=0.005)
    p = (torch.fft.rfft(h - h.mean(0), dim=0).abs() ** 2).mean(1)
    assert int(p.argmax()) / 40 == pytest.approx(1.0, abs=0.11)               # cycles per metre eastwards
    along = (torch.fft.rfft(h - h.mean(1, keepdim=True), dim=1).abs() ** 2).mean(0)
    assert int(along.argmax()) / 40 < 0.4                                      # crests run north


def test_ripples_show_best_when_seen_across_the_crests():
    bed = Seabed(sediment_slope_deg=0.0, ripple_wavelength_m=1.5, ripple_heading_deg=90.0)
    power = {}
    for heading in (0.0, 90.0):                                                # looks along east-west, then north-south
        rec = run(bed=bed, heading=heading, n=200)
        k = (rec.slant_range > 25) & (rec.slant_range < 60)
        v = rec.db[:, :, k] - rec.db[:, :, k].mean()
        f = np.fft.rfftfreq(k.sum(), 100 / 1024)
        p = (np.abs(np.fft.rfft(v, axis=2)) ** 2).mean((0, 1))
        power[heading] = p[(f > 0.5) & (f < 0.85)].mean() / p[(f > 2) & (f < 4)].mean()
    assert power[0.0] > 5 * power[90.0]


def test_ripples_only_on_sand():
    bed = Seabed(sediment_slope_deg=0.0, ripple_wavelength_m=1.0)
    a, b = run(MUD, bed=bed), run(MUD)
    assert np.array_equal(a.db, b.db)


def test_bad_ripples_are_rejected():
    with pytest.raises(ValueError):
        run(bed=Seabed(ripple_wavelength_m=0.05))

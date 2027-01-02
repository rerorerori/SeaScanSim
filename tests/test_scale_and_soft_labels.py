"""Common scale between scenes, soft labels, map checks."""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from seascansim import MUD, ROCK, SEDIMENT, Beam, Instrument, Receiver, Recording, Scattering, Scene, Seabed, Simulator, Trajectory, World
from seascansim.physics import CLASSES, Numerics, render
from seascansim.waveform import ToneBurst

LAM = 1500 / 445e3
FLAT = Seabed(sediment_slope_deg=0.0, rock_strength_db=-200.0, ripple_wavelength_m=0.0)


def instrument(tvg="full", snr=None, **rec):
    return Instrument("t", ToneBurst(445e3, 50e-6), Beam(np.degrees(0.8859 * LAM / 0.815)), Receiver(snr, tvg=tvg),
                      Recording(1024, max_range_m=100.0, **rec))


def scene(port=SEDIMENT, starboard=SEDIMENT, depth=None, **kw):
    c = np.full((60, 260), port, "u1")
    c[:, 130:] = starboard
    z = np.full(c.shape, -20.0, "f4") if depth is None else depth
    return Scene(World(z, c, 1.0, 0.0, 60.0), FLAT, **kw)


def line(n=48, y=20.0):
    return Trajectory(np.arange(n) * 0.14, np.full(n, 130.0), y + np.arange(n) * 0.3, np.full(n, -10.0), np.zeros(n))


def level(im, side, lo=30, hi=80):
    r = im.slant_range
    return 10 * np.log10(np.mean(im.amplitude[:, side][:, (r > lo) & (r < hi)] ** 2))


@pytest.mark.parametrize("rock", [0.0, 3.0, 6.0, 8.0])
def test_rock_minus_sand_equals_the_input(rock):
    law = Scattering(((SEDIMENT, 0.0), (1, 3.0), (ROCK, rock), (MUD, -7.0), (255, 0.0)))
    im = render(scene(SEDIMENT, ROCK, scattering=law), line(), instrument())
    assert abs(level(im, 1) - level(im, 0) - rock) < 0.4


def test_common_scale_keeps_the_difference_between_scenes():
    a, b = (render(scene(c, c), line(), instrument(), normalize=False) for c in (SEDIMENT, MUD))
    assert abs(level(a, 0) - level(b, 0) - 7.0) < 0.1             # same seed, so the speckle cancels
    a, b = (render(scene(c, c), line(), instrument()) for c in (SEDIMENT, MUD))
    assert abs(level(a, 0) - level(b, 0)) < 0.01                  # the default removes it


@pytest.mark.parametrize("tvg", ["none", "spreading", "full"])
def test_common_scale_is_the_echo_of_the_reference_ground(tvg):
    z = 50 / 2**0.5                                               # 45 degrees at 50 m
    s = scene(depth=np.full((60, 260), -z, "f4"), scattering=Scattering(exponent=0.0))
    t = replace(line(), z=np.zeros(48))
    im = render(s, t, instrument(tvg), normalize=False)
    loss = 0.0 if tvg == "full" else 2 * 50 * s.water.absorption(445.0)
    assert abs(level(im, 0, 47, 53) + loss) < 0.6


def test_common_scale_reaches_the_integer_recorder():
    ins = instrument(number_format="uint")
    a, b = (render(scene(c, c), line(), ins, normalize=False) for c in (SEDIMENT, MUD))
    ratio = np.median(a.amplitude[..., 300:800]) / np.median(b.amplitude[..., 300:800])
    assert abs(20 * np.log10(ratio) - 7.0) < 0.3


def test_empty_record_is_zero_and_not_nan():
    assert (Recording(8, max_range_m=1.0, number_format="uint").store(np.zeros((2, 2, 8))) == 0).all()


def test_soft_labels_agree_with_the_hard_label():
    im = render(scene(SEDIMENT, ROCK), line(8), instrument(), soft_labels=True)
    back = np.isfinite(im.x)
    assert np.allclose(im.class_share.sum(-1)[back], 1, atol=1e-5) and (im.class_share.sum(-1)[~back] == 0).all()
    known = im.label != 255
    assert (np.array(CLASSES)[im.class_share.argmax(-1)][known] == im.label[known]).all()


def test_shares_mix_at_a_border_and_visibility_falls_behind_a_wall():
    z = np.full((60, 260), -20.0, "f4")
    z[:, 160:162] = -14.0
    im = render(scene(depth=z), line(8), instrument(), soft_labels=True)
    assert np.nanmax(abs(im.visible_share[:, 0, 200:] - 1)) < 1e-6
    v = im.visible_share[im.shadow]
    assert im.shadow[:, 1].sum() > 100 and np.nanmax(v) == 0
    assert np.nanmin(im.visible_share) >= 0 and np.nanmax(im.visible_share) <= 1 + 1e-6
    c = np.zeros((60, 260), "u1")
    c[30:] = ROCK
    im = render(Scene(World(np.full(c.shape, -20.0, "f4"), c, 1.0, 0.0, 60.0), FLAT), line(3, y=29.7), instrument(), soft_labels=True, numerics=Numerics(31))
    mid = im.class_share[1, :, 300:]                              # the second ping stands on the border
    bright = 10**0.8                                              # rock returns 8 dB more, and the share is one of power
    assert abs(mid[..., CLASSES.index(ROCK)] - bright / (1 + bright)).max() < 0.05 and abs(mid.sum(-1) - 1).max() < 1e-5


def test_new_outputs_do_not_change_the_image():
    a = render(scene(SEDIMENT, ROCK), line(8), instrument(snr=30.0))
    b = render(scene(SEDIMENT, ROCK), line(8), instrument(snr=30.0), soft_labels=True)
    assert (a.amplitude == b.amplitude).all() and a.class_share is None


def test_track_outside_the_map_warns():
    with pytest.warns(UserWarning, match="outside the map"):
        render(scene(), line(8, y=140.0), instrument())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(scene(), line(8), instrument())


def test_legacy_engine_refuses_the_new_options():
    with pytest.raises(ValueError):
        Simulator("klein_3000h_445", "legacy_v4", soft_labels=True)

import pytest

from seascansim import Water


def test_sound_speed_reference_value():
    assert Water(25, 35, 1000).sound_speed() == pytest.approx(1550.744, abs=0.01)


def test_absorption_against_ainslie_mccolm():
    # Ainslie & McColm (1998), evaluated independently at 10 C, 35, 0 m, pH 8 (dB/km)
    w = Water(10, 35, 0, 8.0)
    for f, ref in ((380, 95.6), (400, 101.1), (445, 114.2), (500, 132.1)):
        assert w.absorption(f) * 1e3 == pytest.approx(ref, rel=0.08)


def test_absorption_increases_with_frequency():
    a = [Water().absorption(f) for f in (100, 200, 400, 900)]
    assert a == sorted(a)

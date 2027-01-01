"""The fast engine must give the echo of the reference engine, and must not ignore any setting."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from seascansim import MIXED, MUD, ROCK, SEDIMENT, UNKNOWN, Scattering, Scene, Seabed, Simulator, Trajectory, Water, World, fast
from seascansim.instrument import from_profile
from seascansim.physics import Experimental, InPing, Numerics, render
from seascansim.rock_fine import RockFine

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics card"))]
N = 6


def world():
    rng = np.random.default_rng(4)
    z = np.kron(rng.normal(0, .12, (30, 40)), np.ones((4, 4))).astype("f4")
    c = np.zeros(z.shape, "u1")
    c[:, 40:75], c[:, 75:95], c[:, 95:120], c[:50, 120:] = ROCK, MUD, MIXED, UNKNOWN
    return World(z, c, 1.0, -80.0, 60.0)


def path(w, **kw):
    return Trajectory.above_bottom(w, np.zeros(N), np.arange(N) * .3, np.full(N, 9.0), np.zeros(N), ping_s=.1, **kw)


def base():
    ins = from_profile("klein_3000h_445", pulse_us=100.0, max_range_m=50.0, samples=128, snr_db=30.0)
    return dict(ins=ins, sb=Seabed(sediment_slope_deg=2.0), exp=Experimental(), num=Numerics(5), water=Water(), sc=Scattering(), track={})


def run(engine, q, seed=1, terrain_seed=2, **kw):
    w = world()
    scene, track = Scene(w, q["sb"], q["sc"], water=q["water"]), path(w, **q["track"])
    args = dict(seed=seed, terrain_seed=terrain_seed, experimental=q["exp"], numerics=q["num"], **kw)
    return (render if engine == "reference" else fast.render)(scene, track, q["ins"], **args)


def same(a, b):
    assert abs(a.expected_power.astype("f8") - b.expected_power).sum() < 1e-5 * a.expected_power.astype("f8").sum()
    assert (a.label == b.label).mean() > .999 and (a.shadow == b.shadow).mean() > .999
    assert np.array_equal(np.isnan(a.x), np.isnan(b.x)) and np.allclose(a.first_return, b.first_return, atol=1e-3)


yaw = InPing(True, True, True, np.linspace(-1, 3, 200), .2 * np.sin(np.linspace(-1, 3, 200) * 20))
# name: (part, change). Every one must change the reference echo and must change the fast one in the same way.
ECHO = {
    "sediment_on_rock": ("sb", dict(sediment_on_rock=True)), "sediment_slope": ("sb", dict(sediment_slope_deg=4.0)),
    "rock_strength": ("sb", dict(rock_strength_from_depth=False)), "ripple": ("sb", dict(ripple_wavelength_m=1.0)),
    "smoothed_map": ("sb", dict(map_detail="replace")),
    "mixed_rock": ("sb", dict(mixed_rock_fraction=.5)), "outer_scale": ("sb", dict(rock_outer_scale_m=6.0)),
    "rock_shape": ("sb", dict(rock_strength_spread_db=2.9, rock_strength_patch_m=8.0, rock_strength_shape="uniform")),
    "rock_spread": ("sb", dict(rock_strength_spread_db=8.0, rock_strength_patch_m=8.0)),
    "rock_fine": ("exp", dict(rock_fine=RockFine(-5.0, 1.0))), "near_field": ("exp", dict(near_field_beam=True, antenna_m=.8)),
    "taper": ("exp", dict(near_field_beam=True, antenna_m=.8, taper="hann")), "in_ping": ("exp", dict(in_ping=yaw)),
    "rays": ("num", dict(rays=9)), "attitude": ("track", dict(pitch=np.full(N, 2.0), roll=np.full(N, 4.0))),
    "levels": ("sc", dict(level_db=((SEDIMENT, 0.0), (MIXED, 1.0), (ROCK, -2.0), (MUD, -9.0), (UNKNOWN, 0.0)))),
    "lever": ("ins", dict(lever_m=(1.0, .3, .2))),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["none", *ECHO])
def test_echo_equals_reference(name, device):
    q = base()
    plain = run("reference", q)
    if name != "none":
        part, change = ECHO[name]
        q[part] = {**q[part], **change} if part == "track" else replace(q[part], **change)
    a = run("reference", q)
    if name != "none":
        assert abs(a.expected_power - plain.expected_power).sum() > 1e-4 * plain.expected_power.sum(), "this setting does nothing here"
    same(a, run("fast", q, device=device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("change", [{}, dict(gain_slope_db_m=-.3), dict(tvg="spreading"), dict(tvg="full"), dict(looks=4), dict(snr_db=0.0)])
def test_record_level_and_spread(change, device):
    """Seeds differ between the engines, so compare the mean level per range and the spread over many draws."""
    q = base()
    q["ins"] = replace(q["ins"], receiver=replace(q["ins"].receiver, **change))
    seeds = range(12)
    a, b = (np.array([run(e, q, seed=s, normalize=False, **kw).amplitude for s in seeds]).astype("f8") ** 2
            for e, kw in (("reference", {}), ("fast", dict(device=device))))
    level = [10 * np.log10(v[..., 30:].mean((0, 1, 2)).reshape(-1, 14).mean(1)) for v in (a, b)]
    assert abs(level[0] - level[1]).max() < 1.2 and abs(np.mean(level[0] - level[1])) < .4
    spread = [np.log(v[..., 30:].clip(1e-30)).std(0).mean() for v in (a, b)]
    assert abs(spread[0] / spread[1] - 1) < .06


@pytest.mark.parametrize("device", DEVICES)
def test_soft_labels_and_repeat(device):
    a, b = run("reference", base(), soft_labels=True), run("fast", base(), soft_labels=True, device=device)
    assert np.allclose(a.class_share, b.class_share, atol=1e-3)
    assert (abs(np.nan_to_num(a.visible_share) - np.nan_to_num(b.visible_share)) < 1e-3).mean() > .999
    again = run("fast", base(), soft_labels=True, device=device).amplitude       # a graphics card sums in changing order
    assert np.array_equal(b.amplitude, again) if device == "cpu" else np.allclose(b.amplitude, again, rtol=1e-3, atol=1e-5)
    assert not np.array_equal(b.amplitude, run("fast", base(), seed=5, device=device).amplitude)


def test_all_settings_are_covered():
    """A new option of the seabed or of Experimental must be added above, or here with a reason."""
    seen = {k for part in ("sb", "exp") for p, c in ECHO.values() if p == part for k in c}
    elsewhere = {"residual_gain", "ping_gain_db", "overlap_speckle", "range_ambiguity",      # act on the record, not the echo of one ping
                 "rock_strength_db", "ripple_steepness", "ripple_heading_deg", "mixed_patch_m", "frequency_slope",  # variants of a tested option
                 "rock_gamma_shape", "mud_offset_db", "texture_db", "texture_along_m", "texture_range_m"}  # legacy_v4 only
    from dataclasses import fields
    assert {f.name for f in fields(Seabed)} | {f.name for f in fields(Experimental)} == seen | elsewhere


def test_simulator_chooses_the_engine():
    w = world()
    kw = dict(pulse_us=100.0, max_range_m=50.0, samples=128, snr_db=30.0, numerics=Numerics(5))
    a, b = (Simulator(engine=e, **kw).simulate(Scene(w), path(w), seed=1) for e in ("reference", "fast"))
    same(a, b)
    with pytest.raises(ValueError):
        Simulator(engine="quick", **kw)
    with pytest.raises(ValueError):
        Simulator(engine="fast", mode="legacy_v4")

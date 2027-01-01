"""Moving line antenna, element by element with spherical waves and exact travel times, against the engine.

The engine uses a Fresnel beam at the pose halfway between transmission and reception. Here nothing of that is used: every
antenna element sends at t = 0, every element receives at its own moved and turned place, and the delay solves
c tau = |p - T(0)| + |p - R(tau)|. Compared: the change of the echo energy caused by the movement.
"""
import numpy as np
import pytest

from seascansim import Beam, Experimental, InPing, Instrument, Numerics, Receiver, Recording, Scene, Seabed, Trajectory, World
from seascansim.physics import render
from seascansim.waveform import ToneBurst

C, F, H = 1500.0, 445e3, 10.0
K = 2 * np.pi * F / C


def _far(p, centre, yaw, pitch, length, n=500):
    """Sum over the elements at every point p (m x 3: east, north, up); the line points north and moves north."""
    s = ((np.arange(n) + 0.5) / n - 0.5) * length
    ax = np.stack([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)], -1)
    d = p[:, None] - centre[:, None] - s[:, None] * ax[:, None]
    r = np.sqrt((d**2).sum(-1))
    return np.exp(1j * K * (r - r.mean(1, keepdims=True))).mean(1)


def element_energy(R, side, length, speed=0.0, yaw_rate=0.0, pitch_rate=0.0):
    """Energy and centre (m along-track) of the two-way beam on flat ground at closest slant range R. Rates in deg/s."""
    x = np.linspace(-3, 3, 801)
    p = np.stack([np.full_like(x, side * np.sqrt(R**2 - H**2)), x, np.full_like(x, -H)], 1)
    zero = np.zeros_like(x)
    out = np.linalg.norm(p, axis=1)
    tau = 2 * out / C
    for _ in range(6):
        tau = (out + np.linalg.norm(p - np.stack([zero, speed * tau, zero], 1), axis=1)) / C
    tx = _far(p, np.zeros((len(x), 3)), zero, zero, length)
    rx = _far(p, np.stack([zero, speed * tau, zero], 1), np.radians(yaw_rate) * tau, np.radians(pitch_rate) * tau, length)
    e = abs(tx * rx) ** 2
    return e.sum(), (e * x).sum() / e.sum()


def engine_change(length, speed, yaw_rate=0.0, pitch_rate=0.0):
    n, dt = 4, 0.15
    w = World(np.full((400, 260), -20.0, "f4"), np.zeros((400, 260), "u1"), 1.0, 0.0, 400.0)
    s = Scene(w, Seabed(sediment_slope_deg=0.0, ripple_wavelength_m=0.0))
    tr = Trajectory(np.arange(n) * dt, np.full(n, 130.0), 100 + np.arange(n) * dt * speed, np.full(n, -H), np.zeros(n))
    ins = Instrument("t", ToneBurst(F, 50e-6), Beam(np.degrees(0.8859 * C / F / length)), Receiver(None, tvg="full"),
                     Recording(1024, max_range_m=105.0))
    t = np.linspace(-1, 3, 401)
    # fast angles are zero at each transmission only for the first ping; the energy depends on the rate, so use ping 1
    mv = InPing(time_s=t, yaw_deg=yaw_rate * (t - dt), pitch_deg=pitch_rate * (t - dt))
    ex = dict(near_field_beam=True, antenna_m=length)
    a, b = (render(s, tr, ins, experimental=Experimental(**ex, **m), numerics=Numerics(41, 1)) for m in ({}, dict(in_ping=mv)))
    return a.slant_range, 10 * np.log10(b.expected_power[1] / a.expected_power[1])


@pytest.mark.parametrize("length", [0.815, 0.45])
@pytest.mark.parametrize("speed,yaw,pitch", [(2.5, 0, 0), (2.5, 0.5, 0), (2.5, -1.0, 0), (2.5, 0, 1.0), (1.0, 2.0, 0)])
def test_engine_loss_equals_element_sum(length, speed, yaw, pitch):
    r, got = engine_change(length, speed, yaw, pitch)
    for R in (20.0, 75.0, 100.0):
        for k, side in enumerate((-1, 1)):
            want = 10 * np.log10(element_energy(R, side, length, speed, yaw, pitch)[0] / element_energy(R, side, length)[0])
            here = got[k, np.argsort(abs(r - R))[:5]].mean()
            print(f"L={length} v={speed} yaw={yaw} pitch={pitch} R={R:.0f} side={side:+d} eleman={want:+.3f} motor={here:+.3f} fark={here - want:+.3f}")
            assert abs(here - want) < 0.15

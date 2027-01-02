"""Batched engine for the graphics card. Same equations as physics.render, checked against it in tests/test_fast.py.

The echo power, labels and shadows agree with the reference engine (echo within 1e-5). The random numbers do not: every ping has
its own stream, so one seed gives another speckle pattern than the reference engine, with the same statistics.
On a graphics card two runs with one seed agree to about 1e-5, not bit for bit.
Not checked: streaming, several vehicles, output to files on disk.
"""
import sys


def render(scene, track, ins, seed=0, terrain_seed=0, device="cuda", experimental=None, numerics=None, normalize=True, soft_labels=False):
    from .engine import render_fast
    return render_fast(sys.modules[__package__.rsplit(".", 1)[0]], scene, track, ins, seed=seed, terrain_seed=terrain_seed, device=device,
                      experimental=experimental, numerics=numerics, normalize=normalize, soft_labels=soft_labels)

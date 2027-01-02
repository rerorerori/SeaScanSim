"""Random numbers keyed by seed, purpose, side, look and ping number, so the result does not depend on the size of a batch.
"""
from __future__ import annotations

import math

import numpy as np
import torch

COMP_SPECKLE = 101
COMP_NOISE = 202
COMP_PING_GAIN = 303
COMP_MOTION = 404


def draw_complex_gaussian_pings(
    global_seed: int,
    ping_indices: np.ndarray,
    channel_id: int,
    look_id: int,
    n_samples: int,
    component_id: int = COMP_SPECKLE,
    dtype=np.complex64,
) -> np.ndarray:
    """
    Draw unit-variance circular complex Gaussian array of shape (len(ping_indices), n_samples)
    where row i depends ONLY on (global_seed, component_id, channel_id, look_id, ping_indices[i]).
    """
    n_p = len(ping_indices)
    out = np.empty((n_p, n_samples), dtype=dtype)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i, pidx in enumerate(ping_indices):
        ss = np.random.SeedSequence([int(global_seed), int(component_id), int(channel_id), int(look_id), int(pidx)])
        rng = np.random.default_rng(ss)
        # Always draw in float64 then cast -> complex64 & complex128 share one realization
        g = rng.standard_normal((n_samples, 2)) * inv_s2
        out[i] = (g[:, 0] + 1j * g[:, 1]).astype(dtype)
    return out


def draw_on_device(seed, pings, side, look, n_samples, component, dev, dtype):
    """The same keys with the generator of the device: faster, other numbers."""
    out = torch.empty((len(pings), n_samples, 2), device=dev, dtype=dtype)
    gen = torch.Generator(device=dev)
    for i, ping in enumerate(pings):
        key = np.random.SeedSequence([int(seed), int(component), int(side), int(look), int(ping)])
        gen.manual_seed(int(key.generate_state(1, np.uint64)[0] >> np.uint64(1)))
        out[i].normal_(generator=gen)
    return torch.view_as_complex(out * 0.5**0.5)


def draw_ping_gain_db(
    global_seed: int,
    ping_indices: np.ndarray,
    both_db: float,
    opposite_db: float,
    sides=(-1, 1),
) -> np.ndarray:
    """Chunk-independent (len(ping_indices), len(sides)) ping gain in dB."""
    n_p = len(ping_indices)
    sides_arr = np.asarray(sides, dtype=np.float64)
    out = np.zeros((n_p, len(sides)), dtype=np.float64)
    for i, pidx in enumerate(ping_indices):
        ss = np.random.SeedSequence([int(global_seed), COMP_PING_GAIN, int(pidx)])
        rng = np.random.default_rng(ss)
        b_v = rng.standard_normal() * both_db
        o_v = rng.standard_normal() * opposite_db
        out[i] = b_v + o_v * sides_arr
    return out

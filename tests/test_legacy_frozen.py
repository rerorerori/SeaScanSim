"""The code behind legacy_v4 is that of version 0.1, byte for byte. If one of these files has to change, copy it first."""
import hashlib
from pathlib import Path

import pytest

import seascansim

FROZEN = {
    "motion.py": "6964abd376d093712bf5d75513328e0eef6d2afa333e21c390e5f6f2baebbf6d",
    "render.py": "54bda6c5027465014c0a3af8bacd40595bd7252c4965710ff052a9c2cd9cd22d",
    "water.py": "1ad032f3357a79b45ace30a6dde9987135a0fa9eba1cfbd0c3f298652ffd8503",
    "demo.py": "d662e147c0e7afeabc8f30c6225105abbbcfb919a8ae3786369620c1c4432ba9",
}


@pytest.mark.parametrize("name", FROZEN)
def test_file_is_unchanged(name):
    data = (Path(seascansim.__file__).parent / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == FROZEN[name]


def test_output_is_unchanged():
    """config, simulate and surface got additions that are off by default. The numbers must stay those of the first release (0.1.0),
    from which the reference file was made. On the same machine they were identical.
    Linux rounds differently: 2 of 3072 values differed by more than 0.01 dB, the largest by 0.03 dB."""
    import numpy as np
    assert seascansim.Seabed().map_detail == "keep"                # the reference was made with "replace": the old engine ignores it
    world = seascansim.demo_world(300, seed=3)
    out = seascansim.simulate(world, *seascansim.demo_track(world, pings=6))
    want = np.load(Path(__file__).with_name("legacy_v4_reference.npz"))
    db, seen = np.asarray(out.db)[:, :, ::4], np.isfinite(want["db"])
    assert np.array_equal(np.isfinite(db), seen)
    off = np.abs(db[seen] - want["db"][seen])
    assert off.max() < 0.1 and np.mean(off > 0.01) < 0.005
    assert np.mean(np.asarray(out.label)[:, :, ::4] != want["label"]) < 0.001

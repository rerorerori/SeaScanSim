"""Write labelled training lines over random synthetic seabeds: python examples/segmentation_dataset.py out_dir [surveys] [lines] [pings]

Every survey is one randomly drawn sonar, every line has its own seabed, water, vehicle motion and class levels, see
seascansim/randomized.py. Split into training and validation by survey, never by tile of one line.
Each .npz holds one line: image (dB, the rms of the line is 0), label, shadow, ground coordinates, and the drawn values as JSON.
Rock is easier to recognise here than in recordings, and no benefit for a network has been shown. Test on real labels.

On a computer with a graphics card supported by PyTorch the fast engine is used. On a processor a line of 256 pings
takes about seven minutes; for a first try use a short one: python examples/segmentation_dataset.py try 1 1 16
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from seascansim import Numerics, Scene, Simulator, Trajectory, demo_track, demo_world, randomized
from seascansim.physics import rays_needed

PING_S = 0.14


def line(survey, number, pings=256, max_range_m=100.0):
    if not 0 <= number < 1000:
        raise ValueError("a survey holds at most 1000 lines, otherwise two lines share a seed")
    seed = 1000 * survey + number
    d = randomized.draw(survey, number, pings * PING_S + 1, max_range_m)
    world = demo_world(300, seed=seed)
    altitude = float(np.random.default_rng([3, seed]).uniform(8, 15))
    track = Trajectory.above_bottom(world, *demo_track(world, pings, altitude=altitude), ping_s=PING_S)
    rays = rays_needed(0.7 * altitude, d.values["antenna_m"], d.water.wavelength(445.0))
    card = torch.cuda.is_available()
    sonar = Simulator(d.instrument, mode="experimental", experimental=d.experimental, numerics=Numerics(rays), engine="fast" if card else "reference")
    image = sonar.simulate(Scene(world, d.seabed, d.scattering, water=d.water), track, seed=seed, terrain_seed=seed, device="cuda" if card else "cpu")
    return image, {**d.values, "altitude_m": altitude, "rays": rays, "seed": seed, "survey": survey, "line": number}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python examples/segmentation_dataset.py OUTPUT_FOLDER [surveys=2] [lines=2] [pings=256]")
    out = Path(sys.argv[1])
    surveys, lines, pings = (int(a) for a in (sys.argv[2:] + ["2", "2", "256"][len(sys.argv) - 2:])[:3])
    out.mkdir(parents=True, exist_ok=True)
    for s in range(surveys):
        for k in range(lines):
            t = time.time()
            im, values = line(s, k, pings)
            np.savez_compressed(out / f"survey_{s:03d}_line_{k:03d}.npz", image=im.db.astype("f4"), label=im.label, shadow=im.shadow,
                                x=im.x, y=im.y, slant_range=im.slant_range, altitude=im.altitude, values=json.dumps(values))
            print(s, k, "classes", np.unique(im.label).tolist(), f"rays {values['rays']}, {time.time() - t:.0f} s", flush=True)

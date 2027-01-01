"""Your first sonar image: python examples/quickstart.py [out.png]. About 15 seconds on a processor."""
import numpy as np

from _plot import depth, labels, output, plt, save, sonar
from seascansim import Scene, Simulator, Trajectory, demo_track, demo_world

world = demo_world(300, seed=3)                                                     # depth map and seabed classes, 1 m cells
track = Trajectory.above_bottom(world, *demo_track(world, 250, spacing=0.4), ping_s=0.14)   # 100 m line, 10 m above the bottom
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=75.0, engine="fast")
image = simulator.simulate(Scene(world), track, seed=1, terrain_seed=1)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
depth(ax[0], world, track)
sonar(ax[1], image, 100, "Simulated sidescan record")
labels(ax[2], image, 100)
path = output("quickstart.png")
save(fig, path)
np.savez_compressed(path.rsplit(".", 1)[0] + ".npz", db=image.db, label=image.label, shadow=image.shadow, x=image.x, y=image.y)

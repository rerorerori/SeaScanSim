"""Your own depth map: python examples/own_bathymetry.py [map.asc | map.tif | map.npz] [out.png]

Without a map, a small one is written first, so that the example runs as it is. Elevation in metres, positive upwards, no gaps, north up,
metre coordinates. GeoTIFF needs rasterio. The track runs north through the middle; change it to yours or use Trajectory.from_csv.
"""
import sys

import numpy as np

from _plot import depth, plt, save, sonar
from seascansim import Scene, Seabed, Simulator, Trajectory

if len(sys.argv) > 1 and not sys.argv[1].endswith(".png"):
    path, out = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "own_bathymetry.png"
else:
    path, out = "example_map.asc", sys.argv[1] if len(sys.argv) > 1 else "own_bathymetry.png"
    x, y = np.meshgrid(np.arange(200), np.arange(200))
    channel = 4 * np.exp(-(((x - 130 - 15 * np.sin(y / 30)) / 9) ** 2))
    with open(path, "w") as f:
        f.write("ncols 200\nnrows 200\nxllcorner 500000\nyllcorner 4500000\ncellsize 1\nNODATA_value -9999\n")
        np.savetxt(f, -28 + 0.01 * x - channel + 0.3 * np.sin(x / 7) * np.cos(y / 11), fmt="%.3f")

# classes=... takes a raster of class codes with the shape of the map, or one code for all of it (0 sand)
scene = Scene.from_bathymetry(path, seabed=Seabed(sediment_slope_deg=0.0))
world = scene.world
height, width = (k * world.cell_m for k in world.depth.shape)
pings = min(300, int(0.6 * height / 0.4))
y = world.y1 - 0.8 * height + 0.4 * np.arange(pings)
track = Trajectory.above_bottom(world, np.full(pings, world.x0 + width / 2), y, 12.0, 0.0, ping_s=0.14)
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=min(75.0, 0.45 * width), engine="fast")
image = simulator.simulate(scene, track, seed=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
fig.colorbar(depth(ax[0], world, track, f"{path}"), ax=ax[0], label="Elevation (m)")
sonar(ax[1], image, 0.4 * pings, "Simulated record")
save(fig, out)

"""Objects of known height and the shadows they cast: python examples/acoustic_shadows.py [out.png]

The height of an object follows from its shadow: height = shadow length x sonar altitude / range of the shadow's far end.
"""
import numpy as np

from _plot import output, plt, save, sonar
from seascansim import Scene, Seabed, Simulator, Trajectory, World

CELL, ALTITUDE = 0.25, 10.0
n = int(120 / CELL)
east, north = np.meshgrid((np.arange(n) + 0.5) * CELL, 120 - (np.arange(n) + 0.5) * CELL)
z = np.full((n, n), -30.0)
objects = {"boulder, 1 m": ((east - 82) ** 2 + (north - 45) ** 2 < 1.5**2, 1.0),
           "wall, 2 m": ((abs(east - 85) < 0.5) & (abs(north - 62) < 5), 2.0),
           "hull, 2.5 m": (((east - 32) / 2.5) ** 2 + ((north - 55) / 10) ** 2 < 1, 2.5)}
for where, height in objects.values():
    z[where] += height
world = World(z.astype(np.float32), np.zeros((n, n), np.uint8), CELL, 0.0, 120.0).with_objects(z > -29.9)
track = Trajectory.above_bottom(World(np.full((n, n), -30.0, np.float32), world.classes, CELL, 0.0, 120.0),
                                np.full(200, 60.0), 35 + 0.2 * np.arange(200), ALTITUDE, 0.0, ping_s=0.1)
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=50.0, engine="fast")
image = simulator.simulate(Scene(world, Seabed(sediment_slope_deg=2.0)), track, seed=3)

ping = int((62 - 35) / 0.2)                                                         # the ping that crosses the middle of the wall
dark = np.flatnonzero(image.shadow[ping, 1] & (image.slant_range > 20))
ground = lambda s: np.sqrt(s**2 - ALTITUDE**2)
far = ground(image.slant_range[dark[-1]])
print(f"shadow of the 2 m wall ends {far:.2f} m from the track; geometry gives {25.5 * ALTITUDE / (ALTITUDE - 2):.2f} m")

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
sonar(ax[0], image, 40, "Simulated record")
shadow = np.concatenate([image.shadow[:, 0, ::-1], image.shadow[:, 1]], 1)
ax[1].imshow(shadow, cmap="gray_r", extent=(-50, 50, 0, 40), origin="lower", aspect="auto", interpolation="nearest")
ax[1].set(title="Shadow mask (black; the middle is the water column)", xlabel="Slant range, port to starboard (m)")
for text, (x, y) in {"boulder, 1 m": (28, 5.5), "wall, 2 m": (34, 34), "hull, 2.5 m": (-43, 33)}.items():
    ax[0].text(x, y, text, color="white", fontsize=9)
save(fig, output("acoustic_shadows.png"))

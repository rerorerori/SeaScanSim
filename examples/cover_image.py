"""The picture at the top of the README: python examples/cover_image.py [out.png]. About a minute on a processor.

Everything in it is invented and computed here: rock outcrops, rippled sand, a mud basin, a wreck-like hull and a few boulders.
"""
import numpy as np
from matplotlib.colors import LightSource

from _plot import CLASSES, NAMES, output, plt, save, sonar, whole
from seascansim import MIXED, MUD, ROCK, Scene, Seabed, Simulator, Trajectory, World

CELL, WIDTH, LENGTH = 0.5, 200, 200
rng, n = np.random.default_rng(11), int(WIDTH / CELL)
east, north = np.meshgrid((np.arange(n) + 0.5) * CELL, LENGTH - (np.arange(n) + 0.5) * CELL)


def noise(scale_m):
    f = np.fft.fftfreq(n, CELL)
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-2 * (np.pi * scale_m) ** 2 * (f[:, None] ** 2 + f[None] ** 2))).real
    return z / z.std()


shape = 1.5 * np.exp(-(((east - 45) / 26) ** 2 + ((north - 128) / 30) ** 2)) + 1.2 * np.exp(-(((east - 168) / 16) ** 2 + ((north - 62) / 20) ** 2)) \
    + 0.13 * noise(7)
rock = np.clip(shape - 0.55, 0, 1)
z = -32 + 0.3 * noise(35) + 2.6 * rock + 0.4 * noise(2.5) * np.clip(rock / 0.2, 0, 1)
classes = np.zeros((n, n), np.uint8)
classes[((east - 150) / 34) ** 2 + ((north - 158) / 24) ** 2 + 0.25 * noise(9) < 1] = MUD
classes[shape > 0.5], classes[shape > 0.65] = MIXED, ROCK

a = np.radians(25)
along, across = (east - 136) * np.sin(a) + (north - 104) * np.cos(a), (east - 136) * np.cos(a) - (north - 104) * np.sin(a)
hull = (along / 13) ** 2 + (across / 2.6) ** 2
things = np.where(hull < 1, 2.2 * np.sqrt(np.clip(1 - 0.75 * hull, 0, 1)), 0) + 1.3 * ((abs(along + 3) < 2.2) & (abs(across) < 1.4))
for x, y, size in ((62, 62, 1.2), (70, 55, 0.9), (55, 50, 1.5), (74, 72, 0.8), (120, 36, 1.0)):
    things = np.maximum(things, 1.1 * size * np.sqrt(np.clip(1 - ((east - x) ** 2 + (north - y) ** 2) / size**2, 0, 1)))
world = World((z + things).astype(np.float32), classes, CELL, 0.0, float(LENGTH)).with_objects(things > 0)
pings = 440
track = Trajectory.above_bottom(World(z.astype(np.float32), classes, CELL, 0.0, float(LENGTH)), np.full(pings, 100.0),
                                20 + 0.36 * np.arange(pings), 11.0, 0.0, ping_s=0.14)
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=38.0, tvg="full", max_range_m=85.0, engine="fast")
scene = Scene(world, Seabed(sediment_slope_deg=3.0, ripple_wavelength_m=1.6, ripple_steepness=0.025, ripple_heading_deg=70.0))
image = simulator.simulate(scene, track, seed=5, terrain_seed=5)

fig, ax = plt.subplots(1, 3, figsize=(16, 7.2), constrained_layout=True, gridspec_kw=dict(width_ratios=(1, 1.25, 1)), facecolor="#0f1318")
rows = slice(int((LENGTH - 20 - 0.36 * pings) / CELL), int((LENGTH - 20) / CELL))
columns = slice(int(15 / CELL), int(185 / CELL))
lit = LightSource(315, 35).shade((z + things)[rows, columns], plt.get_cmap("viridis"), vert_exag=3, dx=CELL, dy=CELL, blend_mode="soft")
ax[0].imshow(lit, extent=(-85, 85, 0, 158), aspect="auto")
ax[0].plot([0, 0], [0, 155], color="white", lw=1.4)
ax[0].annotate("", (0, 158), (0, 148), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4))
sonar(ax[1], image, 158, columns=900)
label = whole(image.label).astype(float)
label[label == 255] = np.nan
ax[2].imshow(label, cmap=CLASSES, vmin=-0.5, vmax=3.5, extent=(-85, 85, 0, 158), origin="lower", aspect="auto", interpolation="nearest")
ax[2].set_facecolor("#05070a")
for p, text in zip(ax, ("Input: depth map and vehicle track", "Output: simulated sidescan record", "Output: label of every pixel")):
    p.set_title(text, color="white", fontsize=14, pad=10)
    p.set(xticks=[], yticks=[], xlabel="", ylabel="")
    for s in p.spines.values():
        s.set_visible(False)
for k, name in enumerate([*NAMES, "shadow, water"]):
    colour = "#05070a" if k == 4 else CLASSES(k)
    ax[2].plot([], [], "s", ms=11, color=colour, markeredgecolor="#8a93a0", markeredgewidth=0.6, label=name)
fig.legend(loc="outside lower right", ncols=5, frameon=False, labelcolor="white", fontsize=11, handletextpad=0.2)
save(fig, output("cover.png"), 120)

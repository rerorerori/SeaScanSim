"""Broken rock, a mixed fringe and sand: python examples/rocky_terrain.py [out.png]"""
import numpy as np

from _plot import depth, labels, output, plt, save, sonar
from seascansim import MIXED, ROCK, Scene, Simulator, Trajectory, World

rng, N = np.random.default_rng(4), 240


def noise(scale):
    f = np.fft.fftfreq(N)
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.exp(-2 * (np.pi * scale) ** 2 * (f[:, None] ** 2 + f[None] ** 2))).real
    return z / z.std()


shape, blocks, ground = noise(16), noise(3.0), noise(40)
outcrop = np.clip(shape - 0.3, 0, 1.2)
z = -30 + 0.4 * ground + 2.2 * outcrop + 0.45 * blocks * np.clip(outcrop / 0.3, 0, 1)
classes = np.zeros((N, N), np.uint8)
classes[shape > 0.3], classes[shape > 0.5] = MIXED, ROCK
world = World(z.astype(np.float32), classes, 1.0, 0.0, float(N))
track = Trajectory.above_bottom(world, np.full(300, 120.0), 60 + 0.4 * np.arange(300), 9.0, 0.0, ping_s=0.14)
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=75.0, engine="fast")
image = simulator.simulate(Scene(world), track, seed=2, terrain_seed=2)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), constrained_layout=True)
depth(ax[0], world, track)
sonar(ax[1], image, 120, "Rock outcrops with their shadows")
labels(ax[2], image, 120)
save(fig, output("rocky_terrain.png"))

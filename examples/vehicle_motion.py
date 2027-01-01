"""The same ground from a steady and from a moving vehicle: python examples/vehicle_motion.py [out.png]"""
import numpy as np

from _plot import output, plt, save, sonar
from seascansim import Scene, Simulator, Trajectory, demo_world

world = demo_world(300, seed=3)
n = 250
t, y = np.arange(n) * 0.14, 100 + 0.4 * np.arange(n)
steady = Trajectory.above_bottom(world, np.full(n, 150.0), y, 10.0, 0.0, 0.14)
wave = lambda period, size, phase=0.0: size * np.sin(2 * np.pi * t / period + phase)
turning = Trajectory.above_bottom(world, 150 + wave(30, 4.0), y, 10.0, wave(12, 5.0), 0.14)
rolling = Trajectory.above_bottom(world, np.full(n, 150.0), y, 10.0, 0.0, 0.14, pitch=wave(9, 3.0), roll=wave(6, 8.0))
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=75.0, engine="fast")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True, constrained_layout=True)
for a, (name, track) in zip(ax, {"Steady": steady, "Weaving: 4 m sideways, 5° of yaw": turning, "8° of roll, 3° of pitch": rolling}.items()):
    sonar(a, simulator.simulate(Scene(world), track, seed=1, terrain_seed=1), 100, name)
save(fig, output("vehicle_motion.png"))

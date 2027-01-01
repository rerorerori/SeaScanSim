"""Sand ripples seen across and along their crests: python examples/sand_ripples.py [out.png]"""
import numpy as np

from _plot import output, plt, save, sonar
from seascansim import Scene, Seabed, Simulator, Trajectory, World

N = 140
world = World(np.full((N, N), -25.0, np.float32), np.zeros((N, N), np.uint8), 1.0, 0.0, float(N))
track = Trajectory.above_bottom(world, np.full(200, 70.0), 40 + 0.3 * np.arange(200), 7.0, 0.0, ping_s=0.1)
simulator = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=40.0, engine="fast")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True, constrained_layout=True)
cases = {"No ripples": {}, "Crests along the track": dict(ripple_wavelength_m=1.5, ripple_steepness=0.08, ripple_heading_deg=90.0),
         "Crests across the track": dict(ripple_wavelength_m=1.5, ripple_steepness=0.08, ripple_heading_deg=0.0)}
for a, (name, bed) in zip(ax, cases.items()):
    sonar(a, simulator.simulate(Scene(world, Seabed(sediment_slope_deg=2.0, **bed)), track, seed=1, terrain_seed=1), 60, name)
save(fig, output("sand_ripples.png"))

"""Flat sand, compared with the closed form: python examples/flat_seabed.py [out.png]

On a flat bottom the mean echo of a far-field beam can be written down. The thin line is that formula, without any fitted number.
"""
import numpy as np

from _plot import output, plt, save, sonar
from seascansim import Beam, Instrument, Receiver, Recording, Scene, Seabed, Simulator, Trajectory, World, waveform

H, N = 12.0, 200
world = World(np.full((N, N), -40.0, np.float32), np.zeros((N, N), np.uint8), 1.0, 0.0, float(N))
track = Trajectory.above_bottom(world, np.full(200, 100.0), 60 + 0.3 * np.arange(200), H, 0.0, ping_s=0.14)
instrument = Instrument("example", waveform.ToneBurst(400e3, 50e-6), Beam(0.5, 60.0, 25.0, near_field=False),
                        Receiver(snr_db=40.0, tvg="full"), Recording(samples=1000, max_range_m=75.0))
scene = Scene(world, Seabed(sediment_slope_deg=0.0))
image = Simulator(instrument, normalize=False, engine="fast").simulate(scene, track, seed=1)

r = image.slant_range
use = r > 1.15 * H
mean = image.expected_power.mean((0, 1))[use]
r = r[use]
down = np.degrees(np.arcsin(H / r))
beam_db = np.maximum(-12 * ((down - 25.0) / 60.0) ** 2, -40) * 2
loss = scene.water.absorption(400.0)
# Lambert (H/r)^2, area of a range cell on the ground r/sqrt(r^2 - H^2), footprint width ~ r, spreading r^-4
theory = (H / r) ** 2 * r / np.sqrt(r**2 - H**2) * r * r**-4.0 * 10 ** ((beam_db - 2 * loss * r) / 10)
shift = np.median(10 * np.log10(mean / theory))                                     # one constant: the absolute level
error = 10 * np.log10(mean / theory) - shift
print(f"largest difference from the closed form, {r[0]:.0f}-{r[-1]:.0f} m: {abs(error).max():.3f} dB")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
sonar(ax[0], image, 60, "Flat sand, 12 m above the bottom")
ax[1].plot(r, 10 * np.log10(mean) - shift, lw=6, color="#e3c98f", label="simulator, before speckle")
ax[1].plot(r, 10 * np.log10(theory), lw=1.3, color="#20242c", label="closed form")
ax[1].set(title="Mean echo against slant range", xlabel="Slant range (m)", ylabel="Echo level (dB, arbitrary reference)")
ax[1].legend(frameon=False)
save(fig, output("flat_seabed.png"))

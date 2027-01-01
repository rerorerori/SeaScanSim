"""Save a record as XTF, the exchange format of sidescan programs: python examples/xtf_export.py [out.xtf]"""
import os

from _plot import output
from seascansim import Scene, Simulator, Trajectory, demo_track, demo_world
from seascansim.xtf import write_xtf

world = demo_world(300, seed=3)
track = Trajectory.above_bottom(world, *demo_track(world, 100, spacing=0.4), ping_s=0.14)
scene = Scene(world)
image = Simulator("klein_3000h_445", alternative=("pulse_us",), snr_db=40.0, tvg="full", max_range_m=75.0, engine="fast").simulate(scene, track)
path = output("line.xtf")
# many programs expect degrees; the origin is the place of the world point (0, 0). This one is in the open Atlantic.
factor = write_xtf(path, image, track, sound_speed_m_s=scene.speed(), frequency_khz=445.0, origin_lat_lon=(30.0, -40.0))
print(f"saved {path}, {os.path.getsize(path) / 1e6:.1f} MB; stored number = {factor:.4g} x amplitude")
try:
    import pyxtf
except ImportError:
    print("pip install pyxtf to read it back here")
else:
    _, packets = pyxtf.xtf_read(path)
    pings = packets[pyxtf.XTFHeaderType.sonar]
    print(f"read back with pyxtf: {len(pings)} pings, {len(pings[0].data[0])} samples a side, first position "
          f"{pings[0].SensorYcoordinate:.5f} N {pings[0].SensorXcoordinate:.5f} E")

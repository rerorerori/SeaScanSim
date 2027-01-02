"""Save a simulated record as XTF, so that sidescan programs can open it. Two channels, 16-bit unsigned amplitude.

Not carried over: labels, shadows and the floating point values (keep them in .npz). Positions are the metres of the world unless
`origin_lat_lon` is given; NavUnits says which. Some programs read every position as degrees, whatever NavUnits says.
"""
import math
import struct
from datetime import datetime, timedelta

import numpy as np

KNOT = 0.514444


def to_lat_lon(x, y, origin_lat_lon):
    """World metres to degrees on WGS 84, on the plane that touches it at the origin (x = 0, y = 0). For maps of a few km."""
    lat, lon = map(float, origin_lat_lon)
    if not (abs(lat) <= 85 and abs(lon) <= 180):
        raise ValueError("origin_lat_lon is (latitude, longitude) in degrees, latitude within 85")
    e2, s = 0.00669437999014, math.sin(math.radians(lat))
    v = 6378137.0 / math.sqrt(1 - e2 * s * s)
    m = v * (1 - e2) / (1 - e2 * s * s)
    return lat + np.degrees(np.asarray(y, float) / m), lon + np.degrees(np.asarray(x, float) / (v * math.cos(math.radians(lat))))


def sonar_position(track, lever_m=(0.0, 0.0, 0.0)):
    """x, y, z of the sonar: the track carries the navigation point, lever_m is (forward, starboard, down) from there to the sonar."""
    f, s, d = map(float, lever_m)
    h, p, r = (np.radians(np.asarray(a, float)) for a in (track.heading, track.pitch, track.roll))
    right, down = s * np.cos(r) - d * np.sin(r), s * np.sin(r) + d * np.cos(r)          # roll, then pitch, then heading
    ahead, down = f * np.cos(p) + down * np.sin(p), -f * np.sin(p) + down * np.cos(p)
    return track.x + ahead * np.sin(h) + right * np.cos(h), track.y + ahead * np.cos(h) - right * np.sin(h), track.z - down


def write_xtf(path, image, track, sound_speed_m_s, frequency_khz, beam_deg=0.0, start=datetime(2000, 1, 1), top=99.99,
              origin_lat_lon=None, tilt_deg=0.0):
    """The sensor fields hold the position of the sonar, the ship fields the navigation point of the track.

    image: what Simulator.simulate returned for this track. The percentile `top` of the amplitude becomes 65535, above it is cut.
    origin_lat_lon: (latitude, longitude) of the world point (0, 0); tilt_deg: beam axis below the horizontal, for the header only.

    Returns the factor stored = factor * amplitude. It is also in the note of the file header.
    """
    a = np.asarray(image.amplitude, float)
    n, sides, ns = a.shape
    if sides != 2 or n != len(track.x):
        raise ValueError("needs a two-sided record and its own track")
    r = np.asarray(image.slant_range, float)
    step = np.diff(r) if ns > 1 else 2 * r                        # one sample: the middle of a cell that starts at the sonar
    if not np.isfinite(r).all() or not step[0] > 0 or not np.allclose(step, step[0], rtol=1e-3) or not 0 <= r[0] <= 1.01 * step[0]:
        raise ValueError("XTF needs equal range steps from the sonar outwards")
    if not np.isfinite(a).all():
        raise ValueError("the amplitude has gaps")
    reach = float(step[0] * ns)
    factor = 65535.0 / max(float(np.percentile(a, top)), 1e-30)
    raw = np.clip(np.rint(a * factor), 0, 65535).astype("<u2")
    raw[:, 0] = raw[:, 0, ::-1].copy()                            # port is stored from far to near

    meta = getattr(image, "meta", {})
    sonar_x, sonar_y, sonar_z = sonar_position(track, meta.get("lever_m", (0.0, 0.0, 0.0)))
    heading, pitch, roll = track.heading, track.pitch, track.roll
    if meta.get("sonar_pose") is not None:                        # movement within the ping was added to that of the track
        sonar_x, sonar_y, sonar_z, heading, pitch, roll = meta["sonar_pose"]
    place = lambda x, y: (x, y) if origin_lat_lon is None else to_lat_lon(x, y, origin_lat_lon)[::-1]
    (east, north), (sonar_east, sonar_north) = place(track.x, track.y), place(sonar_x, sonar_y)
    head = bytearray(1024)
    head[0], head[1] = 123, 1
    struct.pack_into("<8s8s16sH64s", head, 2, b"seascan", b"0.9", b"simulated", 0, f"SIMULATED. stored = {factor:.6g} x amplitude".encode())
    struct.pack_into("<HH", head, 164, 0 if origin_lat_lon is None else 3, 2)   # metres or degrees, two sonar channels
    for k, name in enumerate((b"port", b"starboard")):
        struct.pack_into("<BBHHHI16sfffff", head, 256 + 128 * k, k + 1, k, 0, 1, 2, 0, name, 0.0, frequency_khz, beam_deg, tilt_deg, 0.0)

    per = 14 + 242 + 2 * (64 + 2 * ns)
    size = math.ceil(per / 64) * 64
    t = np.asarray(track.t, float)
    travel = np.hypot(np.gradient(track.x), np.gradient(track.y)) / np.gradient(t) / KNOT if n > 1 else np.zeros(n)
    with open(path, "wb") as f:
        f.write(head)
        for i in range(n):
            b = bytearray(size)
            struct.pack_into("<HBBHHHI", b, 0, 0xFACE, 0, 0, 2, 0, 0, size)
            when = start + timedelta(seconds=float(t[i] - t[0]), microseconds=5000)     # cut to hundredths below: rounded
            struct.pack_into("<HBBBBBBH", b, 14, when.year, when.month, when.day, when.hour, when.minute, when.second,
                             when.microsecond // 10000, when.timetuple().tm_yday)
            struct.pack_into("<IIf", b, 24, i, i, sound_speed_m_s / 2)   # the format stores half the sound speed
            struct.pack_into("<ff", b, 120, travel[i], track.heading[i] % 360)
            struct.pack_into("<dd", b, 128, north[i], east[i])
            struct.pack_into("<f", b, 152, travel[i])
            struct.pack_into("<dd", b, 160, sonar_north[i], sonar_east[i])
            struct.pack_into("<ff", b, 192, -sonar_z[i], float(np.ravel(image.altitude[i])[0]))
            struct.pack_into("<fff", b, 204, pitch[i], roll[i], heading[i] % 360)
            gap = float(t[min(i + 1, n - 1)] - t[min(i, n - 2)]) if n > 1 else 0.0
            for k in range(2):
                o = 256 + k * (64 + 2 * ns)
                struct.pack_into("<HHfffff", b, o, k, 0, reach, 0.0, 0.0, 2 * reach / sound_speed_m_s, gap)
                struct.pack_into("<H", b, o + 26, round(frequency_khz))
                struct.pack_into("<I", b, o + 42, ns)
                b[o + 64:o + 64 + 2 * ns] = raw[i, k].tobytes()
            f.write(b)
    return factor

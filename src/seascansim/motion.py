"""Vehicle motion inside and between pings: yaw and pitch footprint, transmit/receive overlap, roll, speckle memory.

Signs: yaw is positive clockwise, pitch is positive nose-up, roll is positive starboard-down. Angles are small
deviations; slow turns belong in heading_deg. The antenna is a uniform line, unfocused, with the same aperture for
transmission and reception.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

NODES, HALF_WINDOW_M, MAX_DEVIATION_DEG = 128, 1.2, 5.0


@dataclass(frozen=True)
class Attitude:
    """Fast attitude record, deg against s, on the same clock as Motion.ping_time_s. Sample it well above the ping rate."""
    time_s: np.ndarray
    yaw_deg: np.ndarray | float = 0.0       # deviation from heading_deg
    pitch_deg: np.ndarray | float = 0.0
    roll_deg: np.ndarray | float = 0.0


@dataclass(frozen=True)
class Motion:
    """ping_time_s: transmission time of each ping, or one constant interval in s."""
    ping_time_s: np.ndarray | float = 0.13
    attitude: Attitude | None = None
    antenna_m: float = 0.48
    # one-way vertical pattern: (angle below the horizontal in deg, increasing; dB). None: roll has no effect
    vertical_pattern: tuple | None = None
    correlated_speckle: bool = False        # needed when the advance per ping is below about half the antenna
    keep_fitted_opposite_gain: bool = False # Sonar.gain_opposite_db describes the same effect; adding both counts it twice
    _cache: dict = field(default_factory=dict, repr=False, compare=False)


def random_yaw(duration_s, rms_deg=0.14, cutoff_hz=10.0, corner_hz=0.3, seed=0):
    """Random yaw with a 1/(f^2 + corner^2) spectrum up to cutoff_hz.

    An effective description of one towed sonar (exploratory fit to its images, no fast attitude sensor), not a
    universal towfish spectrum.
    """
    if min(duration_s, rms_deg, cutoff_hz, corner_hz) <= 0:
        raise ValueError("duration_s, rms_deg, cutoff_hz and corner_hz must be positive")
    dt = 1 / (10 * cutoff_hz)
    n = int(math.ceil(duration_s / dt)) + 2
    m = n + int(5 / corner_hz / dt)          # longer than needed, so that the ends do not wrap around
    f = np.fft.rfftfreq(m, dt)
    s = np.where((f > 0) & (f <= cutoff_hz), 1 / (f**2 + corner_hz**2), 0.0)
    k = np.r_[0.0, np.full(len(f) - 1, 2.0)]
    if m % 2 == 0:
        k[-1] = 1.0
    white = np.random.default_rng(seed).standard_normal(m)
    y = np.fft.irfft(np.fft.rfft(white) * np.sqrt(s), m) * rms_deg / math.sqrt((s * k).sum() / m)
    return Attitude(np.arange(n) * dt, y[:n])


def line_field(r, x, wavelength, antenna):
    """Complex one-way field of a uniform line of length antenna at range r, along-track offsets x (Fresnel)."""
    u = (np.arange(600) + 0.5) / 600 * antenna - antenna / 2
    return np.exp(1j * np.pi / (wavelength * r) * (np.asarray(x)[:, None] - u[None]) ** 2).mean(1)


def doppler_shift_hz(radial_speed, frequency_khz, sound_speed=1500.0):
    return 2 * radial_speed * frequency_khz * 1e3 / sound_speed


def cw_doppler_loss_db(radial_speed, frequency_khz, pulse_s, sound_speed=1500.0):
    """Matched-filter loss of a rectangular CW pulse. Estimate only: the simulator does not apply it."""
    return -20 * np.log10(np.abs(np.sinc(doppler_shift_hz(radial_speed, frequency_khz, sound_speed) * pulse_s)))


def chirp_range_shift_m(radial_speed, frequency_khz, pulse_s, bandwidth_hz):
    """Range shift of a linear chirp (size only). Estimate only: the simulator does not apply it."""
    return frequency_khz * 1e3 * np.abs(radial_speed) * pulse_s / bandwidth_hz


class LineMotion:
    """Motion of one survey line, evaluated on ping x range-node grids."""

    def __init__(self, motion: Motion, altitude, spacing, sonar, sound_speed, subpings):
        n = len(altitude)
        t = np.asarray(motion.ping_time_s, float)
        t = np.arange(n) * float(t) if t.ndim == 0 else t
        if t.shape != (n,) or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError("ping_time_s must be a positive interval or one increasing time per ping")
        self.m, self.spacing, self.cell = motion, spacing, spacing / subpings
        self.subpings, self.wavelength = subpings, sound_speed / (sonar.frequency_khz * 1e3)
        self.r = np.maximum((np.arange(NODES) + 0.5) / NODES * sonar.max_range_m, 0.5)
        self.tau = 2 * self.r / sound_speed
        y = np.sqrt(np.maximum(self.r[None] ** 2 - altitude[:, None] ** 2, 0))
        later = t[:, None] + self.tau[None]
        idx = np.interp(later, t, np.arange(n))
        idx += np.maximum(later - t[-1], 0) / np.median(np.diff(t))              # after the last ping: constant speed
        self.advance = (idx - np.arange(n)[:, None]) * spacing                    # m travelled while the sound was away
        self.nominal = self.tau * spacing / np.median(np.diff(t))
        a = motion.attitude
        if a is None:
            yaw = pitch = roll = (np.zeros((n, 1)), np.zeros((n, NODES)))
        else:
            ta = np.asarray(a.time_s, float)
            if ta.ndim != 1 or len(ta) < 2 or not np.isfinite(ta).all() or (np.diff(ta) <= 0).any():
                raise ValueError("attitude.time_s must be increasing")
            if ta[0] > t[0] or ta[-1] < t[-1]:
                raise ValueError("the attitude record does not cover all pings")

            def at(v, name):
                v = np.broadcast_to(np.asarray(v, float), ta.shape)
                if not np.isfinite(v).all():
                    raise ValueError(f"{name} contains NaN or infinite values")
                if name != "roll_deg" and np.abs(v).max() > MAX_DEVIATION_DEG:
                    raise ValueError(f"{name} exceeds {MAX_DEVIATION_DEG:g} deg; put slow turns into heading_deg")
                v = np.radians(v)
                return np.interp(t, ta, v)[:, None], np.interp(later, ta, v)

            yaw, pitch, roll = at(a.yaw_deg, "yaw_deg"), at(a.pitch_deg, "pitch_deg"), at(a.roll_deg, "roll_deg")
        self.graze = np.degrees(np.arcsin(np.clip(altitude[:, None] / self.r[None], 0, 1)))
        self.tx, self.rx, self.roll = {}, {}, roll
        for s in (-1, 1):                                                        # port, starboard: metres along track
            self.tx[s] = altitude[:, None] * np.tan(pitch[0]) - s * y * np.tan(yaw[0])
            self.rx[s] = self.advance + altitude[:, None] * np.tan(pitch[1]) - s * y * np.tan(yaw[1])
        self.margin = int(math.ceil(max(np.abs(v).max() for d in (self.tx, self.rx) for v in d.values()) / spacing
                                    + HALF_WINDOW_M / spacing)) + 2
        self.grid = np.arange(-3.0, 3.0001, 0.01)
        self._pattern()

    def _pattern(self):
        key = (self.wavelength, self.m.antenna_m, self.r[-1])
        if key not in self.m._cache:
            self.m._cache[key] = np.stack([line_field(max(r, 3.0), self.grid, self.wavelength, self.m.antenna_m)
                                           for r in self.r])
        self.field = self.m._cache[key]
        self.power = np.abs(self.field) ** 2

    def centre(self, side, slant_range):
        """Along-track position of the echo centre, m from the ping position; pings x samples."""
        c = (self.tx[side] + self.rx[side]) / 2
        return np.stack([np.interp(slant_range, self.r, v) for v in c]).astype(np.float32)

    def combiner(self, side, lo, hi, dev):
        """Function that turns sub-ping echo power (rows x range) into pings lo..hi, two-way overlap loss included."""
        k = int(math.ceil(HALF_WINDOW_M / self.cell))
        p = torch.tensor(self.power, device=dev, dtype=torch.float32)
        put = lambda v: torch.tensor(np.asarray(v), device=dev, dtype=torch.float32)
        tx, rx = put(self.tx[side][lo:hi]), put(self.rx[side][lo:hi])
        node = torch.arange(NODES, device=dev)[None]
        sub = [((q + 0.5) / 8 - 0.5) * self.cell for q in range(8)]              # near-field ripples are ~2 cm

        def one_way(x):
            q = ((x - self.grid[0]) / 0.01).clamp(0, len(self.grid) - 1.001)
            i = q.long()
            u = q - i
            return p[node.expand_as(i), i] * (1 - u) + p[node.expand_as(i), i + 1] * u

        first = torch.round((tx + rx) / 2 / self.cell).long()                    # window centre, in cells
        pos = lambda c: (first + c) * self.cell
        w = [sum(one_way(pos(c) + d - tx) * one_way(pos(c) + d - rx) for d in sub) for c in range(-k, k + 1)]
        nom = put(self.nominal)[None]
        mid = torch.round(nom / 2 / self.cell)
        ref = sum(one_way((mid + c) * self.cell + d) * one_way((mid + c) * self.cell + d - nom)
                  for c in range(-k, k + 1) for d in sub)
        gain = 1.0
        if self.m.vertical_pattern is not None:
            ang, db = (np.asarray(v, float) for v in self.m.vertical_pattern)
            b, g = lambda x: np.interp(x, ang, db), self.graze[lo:hi]
            rt, rr = (np.degrees(v[lo:hi]) for v in self.roll)
            gain = put(10 ** ((b(g - side * rt) + b(g - side * rr) - 2 * b(g)) / 10))
        w = [v / ref * gain for v in w]

        def combine(x):
            rows, ne = x.shape
            rep = ne // NODES
            base = torch.arange(hi - lo, device=dev)[:, None] * self.subpings + self.subpings // 2 + first
            cols = torch.arange(ne, device=dev)[None]
            out = torch.zeros(hi - lo, ne, device=dev)
            for j, c in enumerate(range(-k, k + 1)):
                i = (base + c).clamp(0, rows - 1).repeat_interleave(rep, 1)
                out += w[j].repeat_interleave(rep, 1) * x[i, cols.expand_as(i)]
            return out

        return combine

    def speckle_memory(self, side, n_out):
        """Correlation of the complex speckle with the previous ping, pings x n_out (first ping: 0)."""
        c = (self.tx[side] + self.rx[side]) / 2
        step = np.abs(np.diff(c, axis=0) + self.spacing)
        out = np.zeros_like(c)
        for j in range(NODES):
            h = self.field[j] ** 2
            full = np.abs(np.fft.ifft(np.abs(np.fft.fft(h, 2 * len(h))) ** 2))[:len(h)]
            out[1:, j] = np.interp(step[:, j], np.arange(len(h)) * 0.01, full / full[0])
        return np.repeat(np.clip(out, 0, 0.999), n_out // NODES, 1).astype(np.float32)

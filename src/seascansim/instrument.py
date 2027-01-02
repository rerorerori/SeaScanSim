"""Instruments of the physics engine: beam, receiver, recording. Built from the profiles in devices/."""
import math
from dataclasses import dataclass, field

import numpy as np

from . import profiles
from ._check import number, numbers_of
from .profiles import MissingValue
from .waveform import Chirp, ToneBurst

HALF_POWER = 0.44294647                      # sinc(HALF_POWER)^2 = 1/2


@dataclass(frozen=True)
class Beam:
    """Same uniform line for transmission and reception. vertical_deg=None: no vertical pattern.

    near_field: nearer than about L^2 / wavelength (L: length of the antenna, here derived from the beam width) the beam is wider and
    weaker than its far-field shape. False uses the far-field shape at every range: faster for short lines, too strong close by.
    """
    horizontal_deg: float                    # one way, between the -3 dB points
    vertical_deg: float | None = None        # one way, Gaussian
    tilt_deg: float = 0.0                    # axis below the horizontal
    vertical_floor_db: float = -40.0         # two way; assumed level of the side lobes, a Gaussian has none
    near_field: bool = True

    def __post_init__(self):
        for k in ("horizontal_deg", "vertical_deg"):
            v = getattr(self, k)
            if v is not None and not 0 < v < 180:
                raise ValueError(f"{k} must lie between 0 and 180 degrees")
        number(self, "tilt_deg", -90, 90)
        number(self, "vertical_floor_db", high=0)
        if not isinstance(self.near_field, (bool, np.bool_)):
            raise ValueError("near_field must be True or False")

    def aperture(self, wavelength):
        """Length of an unshaded line with this beam width. Shaded antennas are longer."""
        return HALF_POWER * wavelength / math.sin(math.radians(self.horizontal_deg) / 2)

    def has_near_field(self, wavelength):
        """False too where L^2 / wavelength is below 0.1 m: from 0.3 m on, where the engine starts, both shapes then agree to 0.05 dB."""
        return bool(self.near_field) and self.aperture(wavelength) ** 2 / wavelength > 0.1

    def horizontal_power(self, sin_angle, wavelength):
        return np.sinc(self.aperture(wavelength) / wavelength * sin_angle) ** 4

    def vertical_db(self, down_deg):
        """Two way, dB. A number, an array or a tensor."""
        down_deg = np.float64(down_deg) if isinstance(down_deg, (int, float)) else down_deg
        if self.vertical_deg is None:
            return 0.0 * down_deg
        return (-6.0 * ((down_deg - self.tilt_deg) / (self.vertical_deg / 2)) ** 2).clip(min=self.vertical_floor_db)


@dataclass(frozen=True)
class Receiver:
    """snr_db: mean echo power over mean noise power in one signal sample, for flat ground of the sand level seen at 45 degrees
    from snr_range_m, on the beam axis, with spreading and absorption. Both are taken after the receive filter, whose shape
    is that of the pulse (noise bandwidth about 1 / pulse length: 20 kHz for 50 us), and before envelope, looks, gain and
    normalisation. Power ratio, not amplitude. No default: give a value, or None for a receiver without noise.
    snr_reference "fixed" (default): the reference sand and water are the default ones of the package, so the noise does not change
    with the ground or the water of the scene. "scene": they are taken from the scene; brighter
    sand then brings more noise. The value belongs to one pulse: with the same transmit power and noise density, a pulse n times as
    long needs snr_db + 10 log10(n).

    looks: independent looks averaged in power (effective value for processed recordings).
    tvg: "none", "spreading" (removes 40 log r) or "full" (removes absorption too).
    gain_slope_db_m: extra receiver gain per metre, applied to echo and noise. An effective calibration, not a device value.
    """
    snr_db: float | None
    snr_range_m: float = 50.0
    looks: int = 1
    tvg: str = "none"
    gain_slope_db_m: float = 0.0
    snr_reference: str = "fixed"

    def __post_init__(self):
        if self.snr_reference not in ("fixed", "scene"):
            raise ValueError("snr_reference must be 'fixed' or 'scene'")
        if self.tvg not in ("none", "spreading", "full"):
            raise ValueError("tvg must be 'none', 'spreading' or 'full'")
        number(self, "snr_db", none=True)
        number(self, "snr_range_m", above=0)
        number(self, "gain_slope_db_m")
        number(self, "looks", 1, whole=True)


@dataclass(frozen=True)
class Recording:
    """sample_s=None: the sample interval follows from max_range_m and the sound speed (range-scaled recorders).

    number_format: "float", "block" (integers with one binary scale per ping and side) or "uint" (truncated, clipped integers;
    uint_median sets the scale).
    """
    samples: int
    sample_s: float | None = None
    max_range_m: float | None = None
    number_format: str = "float"
    bits: int = 16
    uint_median: float = 300.0

    def __post_init__(self):
        if (self.sample_s is None) == (self.max_range_m is None):
            raise ValueError("give either sample_s or max_range_m")
        number(self, "samples", 1, whole=True)
        for k in ("sample_s", "max_range_m"):
            v = getattr(self, k)
            if v is not None and not (np.isfinite(v) and v > 0):
                raise ValueError(f"{k} must be positive")
        if self.number_format not in ("float", "block", "uint"):
            raise ValueError("number_format must be 'float', 'block' or 'uint'")
        if not (self.bits == int(self.bits) and 2 <= self.bits <= 32):
            raise ValueError("bits must be a whole number from 2 to 32")
        if self.number_format == "uint" and not 0 < self.uint_median < 2**self.bits - 1:
            raise ValueError(f"uint_median {self.uint_median:g} does not fit into {self.bits} bits (largest number {2**self.bits - 1}): "
                             "at least half of the image would be clipped")

    def interval(self, sound_speed):
        return self.sample_s if self.sample_s is not None else 2 * self.max_range_m / sound_speed / self.samples

    def store(self, a, fixed=False):
        """a: pings x sides x samples, amplitude. fixed: amplitude 1 becomes uint_median, instead of the median of a."""
        if self.number_format == "float":
            return a
        if self.number_format == "block":
            top = np.maximum(a.max(-1, keepdims=True), 1e-30)
            n = np.floor(np.log2((2 ** (self.bits - 1) - 1) / top))
            return np.floor(a * 2.0**n) * 2.0**-n
        top = 2**self.bits - 1
        middle = 1.0 if fixed or not (a > 0).any() else np.median(a[a > 0])
        return np.clip(np.floor(a * self.uint_median / middle), 0, top)


@dataclass(frozen=True)
class Instrument:
    name: str
    waveform: Chirp | ToneBurst
    beam: Beam
    receiver: Receiver
    recording: Recording
    lever_m: tuple = (0.0, 0.0, 0.0)         # sonar minus navigation point: forward, starboard, down
    assumptions: tuple = field(default=())   # what is not known about this instrument, in words

    def __post_init__(self):
        numbers_of(self, "lever_m", 3)


def from_profile(profile, alternative=(), **changes) -> Instrument:
    """Instrument for the physics engine. Values that the profile does not know must come from its alternatives
    (named in alternative) or from changes; the result lists every one of them in assumptions.

    changes: frequency_khz, bandwidth_khz, pulse_us, window, beam_deg, vertical_beam_deg, tilt_deg, max_range_m, samples,
    sample_us, looks, tvg, gain_slope_db_m, snr_db, snr_range_m, number_format, bits, lever_m, near_field.
    """
    p = profile if isinstance(profile, profiles.Profile) else profiles.load(profile)
    known = {"bandwidth_khz", "window", "sample_us", "looks", "tvg", "gain_slope_db_m", "snr_db", "snr_range_m", "number_format", "bits", "lever_m", "near_field",
             "frequency_khz", "pulse_us", "beam_deg", "vertical_beam_deg", "tilt_deg", "max_range_m", "samples"}
    if set(changes) - known:
        raise TypeError(f"unknown settings: {sorted(set(changes) - known)}")
    if set(alternative) - set(p.alternatives):
        raise KeyError(f"{p.name} has no alternative {sorted(set(alternative) - set(p.alternatives))}")
    v = {k: q["value"] for k, q in p.values.items()}
    notes = [f"{k} = {p.values[k]['value']} ({p.values[k]['status']})" for k in p.values
             if k in known and p.values[k]["status"] in ("assumed", "fitted") and k not in changes and k not in alternative]
    for k in alternative:
        q = p.alternatives[k]
        v[k] = q["value"]
        notes.append(f"{k} = {q['value']} ({q['status']}: {q['source']})")
    for k, x in changes.items():
        v[k] = x
        notes.append(f"{k} = {x} (set by the user)")
    need = ["frequency_khz", "beam_deg", "pulse_us", "samples"]
    lacking = [k for k in need if v.get(k) is None]
    if lacking:
        hint = [k for k in lacking if k in p.alternatives]
        raise MissingValue(f"{p.name}: {', '.join(lacking)} not known. Give a value"
                           + (f" or accept the assumption with alternative={tuple(hint)}" if hint else ""))
    given = lambda k, default: default if v.get(k) is None else v[k]                  # only None stands for "not known"
    f, t = v["frequency_khz"] * 1e3, v["pulse_us"] * 1e-6
    if v.get("bandwidth_khz") is not None:
        b = v["bandwidth_khz"] * 1e3
        w = given("window", "hann")
        if v.get("window") is None:
            notes.append("window = hann (default: the receive filter of this instrument is not known)")
        wave = Chirp(f - b / 2, f + b / 2, t, w)
    else:
        wave = ToneBurst(f, t, given("window", "rect"))
        if v.get("window") is None:
            notes.append("window = rect (default: the pulse shape is not known)")
    if v.get("vertical_beam_deg") is None:
        notes.append("no vertical beam pattern (not known); echo below the vehicle is then too strong and too sharp")
    else:
        notes.append("vertical beam: Gaussian main lobe with side lobes at -40 dB two way (assumed shape)")
    notes.append("horizontal beam: unfocused line antenna without shading, its length from the beam width (assumed)")
    if v.get("tvg") is None:
        notes.append("tvg = none (not known)")
    if "snr_db" not in changes and v.get("snr_db") is None:
        raise MissingValue(f"{p.name}: receiver noise not known. Give snr_db (None: no noise)"
                           + (" or accept the assumption with alternative=('snr_db',)" if "snr_db" in p.alternatives else ""))
    if v["snr_db"] is None:
        notes.append("no receiver noise (chosen by the user)")
    if v.get("looks") is None:
        notes.append("looks = 1 (ideal single-look receiver)")
    dt = v.get("sample_us")
    if dt is not None and changes.get("max_range_m") is not None:
        raise ValueError(f"max_range_m does not fit a fixed sample interval ({dt:g} us): change samples, or give sample_us=None as well")
    rec = Recording(v["samples"], None if dt is None else dt * 1e-6, None if dt is not None else v["max_range_m"],
                    given("number_format", "float"), given("bits", 16))
    return Instrument(p.name, wave, Beam(v["beam_deg"], v.get("vertical_beam_deg"), given("tilt_deg", 0.0), near_field=given("near_field", True)),
                      Receiver(v["snr_db"], v.get("snr_range_m", 50.0), given("looks", 1),
                               given("tvg", "none"), given("gain_slope_db_m", 0.0)),
                      rec, tuple(given("lever_m", (0.0, 0.0, 0.0))), tuple(notes))

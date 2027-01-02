"""Transmitted pulses and the receive filter. Complex baseband, two-way delay in seconds."""
import math
from dataclasses import dataclass

import numpy as np

from ._check import number

WINDOWS = {
    "rect": lambda u: np.ones_like(u),
    "hann": lambda u: np.cos(np.pi * u) ** 2,
    "blackman": lambda u: 0.42 + 0.5 * np.cos(2 * np.pi * u) + 0.08 * np.cos(4 * np.pi * u),
    # Harris (1978), 4 terms. An equivalent receiver, not a statement about any maker's processing.
    "blackman-harris": lambda u: (0.35875 + 0.48829 * np.cos(2 * np.pi * u) + 0.14128 * np.cos(4 * np.pi * u)
                                  + 0.01168 * np.cos(6 * np.pi * u)),
}


def _grid(duration_s, fs):
    """Sample steps that touch the pulse: place inside the pulse (-0.5 to 0.5) and amplitude weight. The last step is usually
    covered in part; its weight keeps the energy, so the pulse has its true length at every sample rate."""
    a = np.arange(max(1, math.ceil(duration_s * fs - 1e-9)))
    b = np.minimum(a + 1, duration_s * fs)
    return (a + b) / 2 / (duration_s * fs) - 0.5, np.sqrt(b - a)


@dataclass(frozen=True)
class Chirp:
    """Linear FM pulse of constant amplitude; the matched filter carries the window."""
    f0_hz: float
    f1_hz: float
    duration_s: float
    window: str = "hann"

    def __post_init__(self):
        if self.window not in WINDOWS:
            raise ValueError(f"unknown window {self.window!r}; available: {sorted(WINDOWS)}")
        for k in ("f0_hz", "f1_hz", "duration_s"):
            number(self, k, above=0)
        if self.f0_hz == self.f1_hz:
            raise ValueError("a chirp needs two different frequencies")

    center_hz = property(lambda s: (s.f0_hz + s.f1_hz) / 2)
    bandwidth_hz = property(lambda s: abs(s.f1_hz - s.f0_hz))

    def transmit(self, fs):
        u, part = _grid(self.duration_s, fs)
        t = u * self.duration_s
        return part * np.exp(1j * np.pi * (self.f1_hz - self.f0_hz) / self.duration_s * t**2)

    def receive_filter(self, fs):
        return np.conj(self.transmit(fs) * WINDOWS[self.window](_grid(self.duration_s, fs)[0]))[::-1]

    def response(self, fs):
        """(delay, response) of a point target; zero delay is the true two-way travel time. Unit energy."""
        s, h = self.transmit(fs), self.receive_filter(fs)
        n = 2 * len(s) - 1
        m = 1 << int(np.ceil(np.log2(n)))
        p = np.fft.ifft(np.fft.fft(s, m) * np.fft.fft(h, m))[:n]
        return (np.arange(n) - (len(s) - 1)) / fs, p / np.sqrt((abs(p) ** 2).sum())


@dataclass(frozen=True)
class ToneBurst:
    """Pulse of one frequency, envelope detected. The echo of a point lasts for the pulse length after its arrival."""
    center_hz: float
    duration_s: float
    window: str = "rect"

    def __post_init__(self):
        if self.window not in WINDOWS:
            raise ValueError(f"unknown window {self.window!r}; available: {sorted(WINDOWS)}")
        for k in ("center_hz", "duration_s"):
            number(self, k, above=0)

    bandwidth_hz = property(lambda s: 1 / s.duration_s)

    def receive_filter(self, fs):
        """Used for noise only: receiver bandwidth taken as that of the pulse."""
        u, part = _grid(self.duration_s, fs)
        return (part * WINDOWS[self.window](u)).astype(complex)

    def response(self, fs):
        p = self.receive_filter(fs)
        return np.arange(len(p)) / fs, p / np.sqrt((abs(p) ** 2).sum())


def range_correlation(waveform, sample_s, lags=20, oversample=16):
    """Correlation of echo power between output samples over a rough, even bottom: |autocorrelation of the response|^2."""
    fs = oversample / sample_s
    p = waveform.response(fs)[1]
    m = 1 << int(np.ceil(np.log2(2 * len(p) + lags * oversample)))
    r = np.fft.ifft(abs(np.fft.fft(p, m)) ** 2)
    return abs(r[: lags * oversample + 1 : oversample] / r[0]) ** 2

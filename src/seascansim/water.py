"""Sound speed and absorption in sea water. Frequencies in kHz, absorption in dB/m."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Water:
    temperature_c: float = 14.0
    salinity: float = 38.0
    depth_m: float = 30.0
    ph: float = 8.1

    def sound_speed(self) -> float:
        """Mackenzie (1981), nine-term equation, m/s."""
        t, s, d = self.temperature_c, self.salinity - 35, self.depth_m
        return (1448.96 + 4.591 * t - 5.304e-2 * t**2 + 2.374e-4 * t**3 + 1.340 * s
                + 1.630e-2 * d + 1.675e-7 * d**2 - 1.025e-2 * t * s - 7.139e-13 * t * d**3)

    def wavelength(self, f_khz: float) -> float:
        return self.sound_speed() / (f_khz * 1e3)

    def absorption(self, f_khz: float) -> float:
        """Francois & Garrison (1982), dB/m, one way."""
        t, s, d, f2 = self.temperature_c, self.salinity, self.depth_m, f_khz**2
        c, k = 1412 + 3.21 * t + 1.19 * s + 0.0167 * d, t + 273.0
        fb = 2.8 * math.sqrt(s / 35) * 10 ** (4 - 1245 / k)
        fm = 8.17 * 10 ** (8 - 1990 / k) / (1 + 0.0018 * (s - 35))
        a1 = 8.86 / c * 10 ** (0.78 * self.ph - 5)
        a2 = 21.44 * s / c * (1 + 0.025 * t) * (1 - 1.37e-4 * d + 6.2e-9 * d**2)
        if t <= 20:
            a3 = 4.937e-4 - 2.59e-5 * t + 9.11e-7 * t**2 - 1.5e-8 * t**3
        else:
            a3 = 3.964e-4 - 1.146e-5 * t + 1.45e-7 * t**2 - 6.5e-10 * t**3
        a3 *= 1 - 3.83e-5 * d + 4.9e-10 * d**2
        return (a1 * fb * f2 / (fb**2 + f2) + a2 * fm * f2 / (fm**2 + f2) + a3 * f2) / 1e3

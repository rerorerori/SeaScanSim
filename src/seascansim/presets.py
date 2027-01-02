"""Ready settings. "calibrated" holds effective parameters fitted to one survey; it does not describe the device."""
import numpy as np

from .config import MIXED, MUD, ROCK, SEDIMENT, UNKNOWN
from .physics import Experimental, InPing, Numerics
from .scene import Scattering
from .simulator import Simulator

# Medians over 26 development lines of one processed 445 kHz survey. snr_db: from the darkest areas, so an upper bound for
# the noise. gain_slope: unknown time-varying gain, angle response and absorption together. looks: effective.
KLEIN = dict(snr_db=50.9, looks=2, gain_slope_db_m=-0.27, levels=((SEDIMENT, 0.0), (MIXED, 0.0), (ROCK, -2.0), (MUD, -9.3), (UNKNOWN, 0.0)),
             antenna_m=0.815, yaw_rms_deg=0.164, yaw_hz=3.5, yaw_half_band_hz=0.4)


def narrow_yaw(duration_s, rms_deg, centre_hz, half_band_hz, seed=0):
    """Band-limited random yaw, time from -1 s. An assumed cause of the fading; its spectrum is narrower than in the records."""
    t = np.arange(-1.0, duration_s + 1.0, 0.005)
    f = np.fft.rfft(np.random.default_rng([35, seed]).standard_normal(len(t)))
    f[abs(np.fft.rfftfreq(len(t), 0.005) - centre_hz) > half_band_hz] = 0
    y = np.fft.irfft(f, len(t))
    return t, y * rms_deg / y.std()


def calibrated(duration_s, max_range_m=100.0, seed=0, motion=True, **kw) -> tuple[Simulator, Scattering]:
    """Simulator and scattering law. duration_s: first ping to last reception. Valid for sand, rock and mud at 445 kHz,
    75 or 100 m range, about 8 to 13 m above the bottom; not tested elsewhere.
    The values were fitted with Seabed(map_detail="replace"); use that seabed to repeat them.
    They were also fitted with 25 rays, for which the engine gives a warning. On flat ground, 8 and 13 m below the sonar, the echo differs
    from that with enough rays by less than 0.05 dB (rms); rough ground was not compared."""
    k = KLEIN
    move = InPing(True, True, True, *narrow_yaw(duration_s, k["yaw_rms_deg"], k["yaw_hz"], k["yaw_half_band_hz"], seed)) if motion else None
    exp = Experimental(near_field_beam=True, antenna_m=k["antenna_m"], overlap_speckle=True, in_ping=move)
    kw.setdefault("numerics", Numerics(25))
    # near_field=False: exp holds the near field, and the noise was set for the far-field level
    sim = Simulator("klein_3000h_445", mode="experimental", experimental=exp, alternative=("pulse_us",), tvg="full",
                    near_field=False, max_range_m=max_range_m, snr_db=k["snr_db"], looks=k["looks"], gain_slope_db_m=k["gain_slope_db_m"], **kw)
    return sim, Scattering(k["levels"])

"""Instrument profiles: every value says where it comes from, and missing values are never filled in silently."""
import json
from dataclasses import dataclass, replace
from importlib import resources

from .config import REF_75, REF_100, Sonar

STATUS = ("documented", "measured", "fitted", "assumed", "unknown")
SUPPORT = ("documented", "configurable", "implemented", "calibrated in part", "calibrated", "validated")
_REFERENCE = {"REF_100": REF_100, "REF_75": REF_75}
_NO_GAIN = {"gain_common_db": 0.0, "gain_opposite_db": 0.0}
_NEEDED = ("frequency_khz", "beam_deg", "max_range_m", "samples")
_RECEIVER = ("reference", "receiver_sigma", "noise_margin_db", "ping_gain")


class MissingValue(ValueError):
    """The profile does not know a value that the simulation needs."""


@dataclass(frozen=True)
class Profile:
    key: str
    name: str
    support: str
    note: str
    values: dict
    alternatives: dict

    def __post_init__(self):
        if self.support not in SUPPORT:
            raise ValueError(f"unknown support level {self.support!r}")
        for part in (self.values, self.alternatives):
            for k, v in part.items():
                if v["status"] not in STATUS:
                    raise ValueError(f"{k}: unknown status {v['status']!r}")
                if (v["value"] is None) != (v["status"] == "unknown"):
                    raise ValueError(f"{k}: a value is missing exactly when its status is 'unknown'")
                if v["status"] != "unknown" and not v["source"]:
                    raise ValueError(f"{k}: a value needs a source")

    def unknown(self) -> list:
        return [k for k, v in self.values.items() if v["value"] is None]

    def sonar(self, borrow_receiver_from: "str | Profile | None" = None, alternative: tuple = ()) -> Sonar:
        """Settings for simulate(). Raises MissingValue when the receiver of this instrument is not known.

        borrow_receiver_from: name of a profile whose level curve, noise and ping gain are used instead. Geometry is then
        that of this instrument, but echo levels are not; do not compare them with recordings.
        alternative: names of values to take from the profile's alternatives, for tests of sensitivity.
        """
        v = {k: q["value"] for k, q in self.values.items()} | {k: self.alternatives[k]["value"] for k in alternative}
        missing = [k for k in _NEEDED if v.get(k) is None]
        if missing:
            raise MissingValue(f"{self.name}: {', '.join(missing)} not known")
        lacking = [k for k in _RECEIVER if v.get(k) is None]
        if lacking and borrow_receiver_from is None:
            raise MissingValue(f"{self.name}: {', '.join(lacking)} not known. Echo levels cannot be simulated for this "
                               "instrument. For geometry only, name a profile in borrow_receiver_from.")
        if borrow_receiver_from is not None:
            other = borrow_receiver_from if isinstance(borrow_receiver_from, Profile) else load(borrow_receiver_from)
            v |= {k: other.values[k]["value"] for k in _RECEIVER}
            if any(v[k] is None for k in _RECEIVER):
                raise MissingValue(f"{other.name} has no receiver values to borrow")
        s = Sonar(**{k: v[k] for k in _NEEDED}, receiver_sigma=v["receiver_sigma"], noise_margin_db=v["noise_margin_db"],
                  reference=_REFERENCE[v["reference"]])
        return s if v["ping_gain"] == "KLEIN_FIT" and borrow_receiver_from is None else replace(s, **_NO_GAIN)


def available() -> list:
    return sorted(p.name[:-5] for p in resources.files(__package__).joinpath("devices").iterdir() if p.name.endswith(".json"))


def load(key: str) -> Profile:
    if key not in available():
        raise KeyError(f"no profile {key!r}; available: {available()}")
    d = json.loads(resources.files(__package__).joinpath("devices", key + ".json").read_text(encoding="utf8"))
    return Profile(key, d["name"], d["support"], d["note"], d["values"], d.get("alternatives", {}))

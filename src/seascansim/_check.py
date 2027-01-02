"""Input checks. A wrong setting must stop the run, not change the picture."""
import math
import numbers


def number(owner, name, low=-math.inf, high=math.inf, above=None, none=False, whole=False):
    """owner.name must be a finite number in [low, high], and greater than `above` if that is given."""
    v = getattr(owner, name)
    if none and v is None:
        return
    if not isinstance(v, numbers.Real) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number, got {v!r}")
    if not low <= v <= high or (above is not None and v <= above) or (whole and v != int(v)):
        limits = [f"greater than {above:g}"] if above is not None else [f"at least {low:g}"] if low > -math.inf else []
        limits += [f"at most {high:g}"] if high < math.inf else []
        raise ValueError(f"{name} must be {'a whole number ' if whole else ''}{' and '.join(limits)}, got {v!r}")
    if whole:
        object.__setattr__(owner, name, int(v))                  # 2.0 is taken as 2


def numbers_of(owner, name, count=None):
    """owner.name must be a sequence of finite numbers, `count` of them if that is given."""
    v = tuple(getattr(owner, name))
    if (count is not None and len(v) != count) or not v or not all(isinstance(a, numbers.Real) and math.isfinite(a) for a in v):
        raise ValueError(f"{name} must hold {count or 'some'} finite numbers, got {v!r}")

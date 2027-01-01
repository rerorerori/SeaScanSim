"""Sidescan sonar simulator driven by a depth map, a seabed class map and a vehicle track."""
from . import profiles, waveform
from .config import MIXED, MUD, REF_75, REF_100, ROCK, SEDIMENT, UNKNOWN, Seabed, Sonar
from .demo import demo_track, demo_world
from .instrument import Beam, Instrument, Receiver, Recording, from_profile
from .motion import Attitude, Motion, random_yaw
from .physics import Experimental, Image, InPing, Numerics
from .scene import Scattering, Scene, Trajectory
from .simulate import Record, World, normalise, simulate
from .simulator import Simulator
from .water import Water

__version__ = "0.9.0b0"
__all__ = [
    "MIXED", "MUD", "REF_75", "REF_100", "ROCK", "SEDIMENT", "UNKNOWN", "Attitude", "Beam",
    "Experimental", "Image", "InPing", "Instrument", "Motion", "Numerics", "Receiver",
    "Recording", "Scattering", "Scene", "Simulator", "Trajectory", "Record", "Seabed", "Sonar",
    "Water", "World", "demo_track", "demo_world", "from_profile", "normalise", "profiles", "random_yaw", "simulate", "waveform",
]

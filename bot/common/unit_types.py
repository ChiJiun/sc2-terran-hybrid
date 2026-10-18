"""Unit classification and a minimal unit interface.

Design note
-----------
Nothing in this module imports ``sc2``. The micro encoder operates on the
``UnitView`` protocol below, which real ``sc2.unit.Unit`` objects satisfy
structurally. That keeps the entire observation/action pipeline unit-testable
on a machine with no StarCraft II installation, which is exactly our situation:
training and full-game simulation happen on Colab, but the encoder -- the piece
most likely to contain silent indexing bugs -- is verified locally.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, Sequence, runtime_checkable

# --------------------------------------------------------------------------
# Functional unit buckets
# --------------------------------------------------------------------------
# We deliberately use *functional* roles rather than concrete unit ids. The same
# one-hot has to describe both our own army and any of the three enemy races, so
# "Marine / Marauder / ..." would not generalise. Four buckets keep the
# observation small while preserving the distinctions micro actually turns on:
# can I shoot it, does it out-range me, is it a threat at all.


class UnitBucket(IntEnum):
    GROUND_LIGHT = 0  # Marine, Zergling, Zealot, Hydralisk ...
    GROUND_ARMORED = 1  # Marauder, Roach, Stalker, Siege Tank ...
    AIR = 2  # Viking, Mutalisk, Phoenix ...
    WORKER_OTHER = 3  # SCV/Drone/Probe, overlords, buildings, unknown


NUM_BUCKETS = len(UnitBucket)

# Concrete SC2 ``UnitTypeId`` *names* (strings, so we need no sc2 import) that
# map onto each bucket. Anything unlisted falls back to WORKER_OTHER, which is
# the safe default: the policy learns to largely ignore that bucket.
_ARMORED_GROUND_NAMES = frozenset(
    {
        "MARAUDER", "SIEGETANK", "SIEGETANKSIEGED", "THOR", "THORAP", "HELLIONTANK",
        "CYCLONE", "WIDOWMINE", "WIDOWMINEBURROWED",
        "ROACH", "ROACHBURROWED", "RAVAGER", "ULTRALISK", "LURKERMP", "LURKERMPBURROWED",
        "STALKER", "IMMORTAL", "COLOSSUS", "ARCHON", "DISRUPTOR",
    }
)

_LIGHT_GROUND_NAMES = frozenset(
    {
        "MARINE", "REAPER", "GHOST", "HELLION", "SCV_COMBAT",
        "ZERGLING", "BANELING", "HYDRALISK", "INFESTOR", "SWARMHOSTMP", "QUEEN",
        "ZEALOT", "SENTRY", "ADEPT", "HIGHTEMPLAR", "DARKTEMPLAR", "PROBE_COMBAT",
    }
)

_AIR_NAMES = frozenset(
    {
        "VIKINGFIGHTER", "VIKINGASSAULT", "MEDIVAC", "LIBERATOR", "LIBERATORAG",
        "BANSHEE", "BATTLECRUISER", "RAVEN",
        "MUTALISK", "CORRUPTOR", "BROODLORD", "VIPER",
        "PHOENIX", "VOIDRAY", "ORACLE", "CARRIER", "TEMPEST", "INTERCEPTOR",
    }
)

_WORKER_NAMES = frozenset({"SCV", "DRONE", "PROBE", "MULE", "OVERLORD", "OVERSEER", "LARVA", "EGG"})


def classify(type_name: str, *, is_flying: bool = False) -> UnitBucket:
    """Map a unit type name onto a functional bucket.

    ``is_flying`` wins over the name table so that morphed/unknown flyers are
    still classified correctly (e.g. a lifted Viking, or a unit type added by a
    future patch that we have no entry for).
    """
    name = (type_name or "").upper()
    if name in _WORKER_NAMES:
        return UnitBucket.WORKER_OTHER
    if is_flying or name in _AIR_NAMES:
        return UnitBucket.AIR
    if name in _ARMORED_GROUND_NAMES:
        return UnitBucket.GROUND_ARMORED
    if name in _LIGHT_GROUND_NAMES:
        return UnitBucket.GROUND_LIGHT
    return UnitBucket.WORKER_OTHER


def bucket_one_hot(bucket: UnitBucket) -> list[float]:
    vec = [0.0] * NUM_BUCKETS
    vec[int(bucket)] = 1.0
    return vec


# --------------------------------------------------------------------------
# Minimal unit interface
# --------------------------------------------------------------------------


@runtime_checkable
class UnitView(Protocol):
    """Structural subset of ``sc2.unit.Unit`` that the encoder relies on.

    Every attribute here was checked against the real ``Unit`` by
    ``scripts/audit_unit_interface.py``. Read the type name through
    ``unit_type_name`` rather than off the object directly -- python-sc2 spells it
    ``name``, not ``type_name``, and assuming otherwise is what broke the first
    real game after the whole offline suite had passed.
    """

    tag: int
    position: "Point2Like"
    health: float
    health_max: float
    shield: float
    shield_max: float
    weapon_cooldown: float
    is_flying: bool


@runtime_checkable
class Point2Like(Protocol):
    x: float
    y: float


def unit_type_name(unit) -> str:
    """Best available type name for a unit, across three spellings.

    * ``type_name`` -- what ``FakeUnit`` and the tests use.
    * ``name`` -- what python-sc2's ``Unit`` actually provides.
    * ``type_id.name`` -- the ``UnitTypeId`` enum, as a last resort.

    Returns an empty string if none is available, which ``classify`` maps to
    ``WORKER_OTHER``. Degrading to a harmless bucket is much better than raising
    from inside the observation encoder, which runs on every unit every step and
    would end the match.
    """
    for attr in ("type_name", "name"):
        value = getattr(unit, attr, None)
        if isinstance(value, str) and value:
            return value
    type_id = getattr(unit, "type_id", None)
    name = getattr(type_id, "name", None)
    if isinstance(name, str) and name:
        return name
    return ""


@dataclass(frozen=True)
class Vec2:
    """Tiny 2D vector used by tests and by scenario definitions."""

    x: float
    y: float

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, k: float) -> "Vec2":
        return Vec2(self.x * k, self.y * k)

    @property
    def length(self) -> float:
        return (self.x * self.x + self.y * self.y) ** 0.5

    def normalized(self) -> "Vec2":
        n = self.length
        return Vec2(0.0, 0.0) if n == 0.0 else Vec2(self.x / n, self.y / n)


@dataclass
class FakeUnit:
    """Concrete ``UnitView`` for tests and for the offline scenario generator."""

    tag: int
    position: Vec2
    health: float = 45.0
    health_max: float = 45.0
    shield: float = 0.0
    shield_max: float = 0.0
    weapon_cooldown: float = 0.0
    is_flying: bool = False
    _type_name: str = "MARINE"
    has_buff_stim: bool = False

    @property
    def type_name(self) -> str:
        return self._type_name


def centroid(units: Sequence[UnitView]) -> Vec2:
    """Arithmetic mean position. Returns origin for an empty sequence."""
    if not units:
        return Vec2(0.0, 0.0)
    sx = sum(float(u.position.x) for u in units)
    sy = sum(float(u.position.y) for u in units)
    n = float(len(units))
    return Vec2(sx / n, sy / n)

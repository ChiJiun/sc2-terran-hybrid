"""Scripted micro baseline: the control group for the RL policy.

This is not a strawman. It implements the three techniques that carry most of
the value in real Terran micro, so that "RL beat the baseline" is a claim worth
making:

* **stutter-stepping** -- retreat while the weapon is on cooldown, close and
  shoot when it is ready. This is what makes Marines trade well against melee.
* **focus fire** -- concentrate on one target so it dies and stops dealing
  damage, rather than spreading damage across a whole enemy group.
* **conditional Stim** -- stim when a fight is genuinely joined and the unit can
  afford the 10 HP, not on sight of a single scout.

It emits the same ``MicroAction`` ids as the policy, so both paths run through
one dispatcher and an A/B test compares like with like. It is also completely
free of ``sc2`` imports, so it is unit-tested offline alongside the encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from bot.common.unit_types import UnitBucket, UnitView, Vec2, classify
from bot.micro.actions import ACTION_DIM, MicroAction
from bot.micro.encoder import health_fraction

# Squared distances are compared throughout to avoid needless square roots in
# what is a per-unit, per-step hot path.


@dataclass
class ScriptedMicroConfig:
    engage_range: float = 5.0
    """Game units. Inside this we are in a fight and should be shooting."""

    kite_range: float = 3.5
    """Retreat when a melee threat is closer than this and we cannot shoot."""

    stim_enemy_threshold: int = 2
    """Minimum nearby enemies before Stim is worth 10 HP."""

    stim_min_hp_fraction: float = 0.5
    """Never stim below this; the HP cost becomes a real risk of dying."""

    focus_fire_hp_fraction: float = 0.6
    """Switch to finishing a target once it drops below this."""


class ScriptedMicro:
    """Rule-based micro controller producing ``MicroAction`` ids."""

    def __init__(self, config: Optional[ScriptedMicroConfig] = None):
        self.cfg = config or ScriptedMicroConfig()

    # ------------------------------------------------------------------

    def act(
        self,
        unit: UnitView,
        allies: Sequence[UnitView],
        enemies: Sequence[UnitView],
        *,
        can_stim: bool = False,
    ) -> int:
        """Decide one action for ``unit``.

        Order of precedence matters and is deliberate: survival (retreat) is
        considered before damage (attack), because a dead Marine deals no damage
        for the rest of the fight. Stim is evaluated first only because it is
        free -- it costs no action in StarCraft, and the dispatcher issues it
        alongside movement.
        """
        cfg = self.cfg
        if not enemies:
            # Nothing to fight: regroup rather than stand still, so stragglers
            # rejoin the army instead of being picked off alone.
            return int(MicroAction.RETREAT) if allies else int(MicroAction.HOLD)

        pos = _pos(unit)
        hp = health_fraction(unit)
        nearest_foe = min(enemies, key=lambda e: (_sq_dist(pos, _pos(e)), e.tag))
        nearest_sq = _sq_dist(pos, _pos(nearest_foe))
        in_range = nearest_sq <= cfg.engage_range**2
        on_cooldown = float(getattr(unit, "weapon_cooldown", 0.0)) > 0.0

        if self._should_stim(unit, enemies, hp, can_stim=can_stim, in_range=in_range):
            return int(MicroAction.STIM)

        # Stutter-step: while reloading, back away from a threat that is close
        # enough to hurt us. Standing still during cooldown is free damage taken.
        if on_cooldown and nearest_sq <= cfg.kite_range**2:
            return self._retreat_direction(pos, _pos(nearest_foe))

        if in_range:
            # Focus fire: finish a wounded target, otherwise hit the nearest.
            weakest = min(enemies, key=lambda e: (health_fraction(e), e.tag))
            if health_fraction(weakest) < cfg.focus_fire_hp_fraction:
                return int(MicroAction.ATTACK_WEAKEST)
            return int(MicroAction.ATTACK_NEAREST)

        # Out of range: close the distance.
        return self._approach_direction(pos, _pos(nearest_foe))

    def act_group(
        self,
        units: Sequence[UnitView],
        allies: Sequence[UnitView],
        enemies: Sequence[UnitView],
        *,
        can_stim: bool = False,
    ) -> list[int]:
        """Actions for a whole squad, mirroring the policy's batch interface."""
        return [self.act(u, allies, enemies, can_stim=can_stim) for u in units]

    # ------------------------------------------------------------------

    def _should_stim(
        self,
        unit: UnitView,
        enemies: Sequence[UnitView],
        hp: float,
        *,
        can_stim: bool,
        in_range: bool,
    ) -> bool:
        cfg = self.cfg
        if not can_stim or not in_range:
            return False
        if hp < cfg.stim_min_hp_fraction:
            return False
        if _is_stimmed(unit):
            return False
        pos = _pos(unit)
        nearby = sum(
            1 for e in enemies if _sq_dist(pos, _pos(e)) <= (cfg.engage_range * 1.5) ** 2
        )
        return nearby >= cfg.stim_enemy_threshold

    @staticmethod
    def _approach_direction(origin: Vec2, target: Vec2) -> int:
        return _compass(target.x - origin.x, target.y - origin.y)

    @staticmethod
    def _retreat_direction(origin: Vec2, threat: Vec2) -> int:
        return _compass(origin.x - threat.x, origin.y - threat.y)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _pos(unit: UnitView) -> Vec2:
    p = unit.position
    return Vec2(float(p.x), float(p.y))


def _sq_dist(a: Vec2, b: Vec2) -> float:
    dx, dy = a.x - b.x, a.y - b.y
    return dx * dx + dy * dy


def _is_stimmed(unit: UnitView) -> bool:
    flag = getattr(unit, "has_buff_stim", None)
    if flag is not None:
        return bool(flag)
    buffs = getattr(unit, "buffs", None) or ()
    return any("STIM" in str(getattr(b, "name", b)).upper() for b in buffs)


# Compass sectors, ordered to match MicroAction.MOVE_*. Each move action covers
# a 45-degree sector; we pick the one whose centre is closest to the desired
# heading. Doing this with comparisons rather than atan2 keeps it exact at the
# axis-aligned cases that come up most often.
_SECTORS: tuple[tuple[float, float, int], ...] = (
    (0.0, 1.0, int(MicroAction.MOVE_N)),
    (0.7071067811865476, 0.7071067811865476, int(MicroAction.MOVE_NE)),
    (1.0, 0.0, int(MicroAction.MOVE_E)),
    (0.7071067811865476, -0.7071067811865476, int(MicroAction.MOVE_SE)),
    (0.0, -1.0, int(MicroAction.MOVE_S)),
    (-0.7071067811865476, -0.7071067811865476, int(MicroAction.MOVE_SW)),
    (-1.0, 0.0, int(MicroAction.MOVE_W)),
    (-0.7071067811865476, 0.7071067811865476, int(MicroAction.MOVE_NW)),
)


def _compass(dx: float, dy: float) -> int:
    """Nearest of the eight move actions to the heading ``(dx, dy)``.

    A zero vector -- two units occupying the same point, which the engine does
    allow briefly -- falls back to HOLD rather than picking an arbitrary
    direction.
    """
    norm = (dx * dx + dy * dy) ** 0.5
    if norm == 0.0:
        return int(MicroAction.HOLD)
    ux, uy = dx / norm, dy / norm
    best, best_dot = int(MicroAction.HOLD), -2.0
    for sx, sy, action in _SECTORS:
        dot = ux * sx + uy * sy
        if dot > best_dot:
            best, best_dot = action, dot
    return best

"""Translate ``MicroAction`` ids into StarCraft II orders.

This is the only micro-side module that imports ``sc2``, and it is deliberately
mechanical: no decisions are made here. Both the scripted baseline and the RL
policy emit the same action ids and both are executed by this dispatcher, which
is what makes the A/B comparison in ``evaluation/`` a fair one -- any difference
in results comes from the decisions, not from two different implementations of
"attack".
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

from sc2.ids.ability_id import AbilityId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.micro.actions import MOVE_STEP, MicroAction, direction_of, is_move
from bot.micro.encoder import health_fraction
from bot.micro.targeting import best_target

STIM_ABILITIES = {
    "MARINE": AbilityId.EFFECT_STIM_MARINE,
    "MARAUDER": AbilityId.EFFECT_STIM_MARAUDER,
}


class MicroDispatcher:
    """Issues the game orders described by a batch of action ids."""

    def __init__(self, bot):
        self.bot = bot
        self.orders_issued = 0
        self.orders_skipped = 0

    def dispatch(
        self,
        units: Sequence[Unit],
        actions: Sequence[int],
        enemies: Units | Sequence[Unit],
        *,
        rally_point: Optional[Point2] = None,
    ) -> None:
        """Apply one action per unit.

        Length mismatches are treated as a bug in the caller rather than
        silently truncated, because a misalignment would have every unit
        executing another unit's decision -- which looks like a bad policy
        rather than a bug and could waste a lot of training time.
        """
        if len(units) != len(actions):
            raise ValueError(
                f"{len(units)} units but {len(actions)} actions -- "
                "the policy output is misaligned with the army"
            )
        enemy_list = list(enemies)
        for unit, action in zip(units, actions):
            self._dispatch_one(unit, int(action), enemy_list, rally_point)

    # ------------------------------------------------------------------

    def _dispatch_one(
        self,
        unit: Unit,
        action: int,
        enemies: list[Unit],
        rally_point: Optional[Point2],
    ) -> None:
        if is_move(action):
            self._move(unit, action)
            return

        if action == MicroAction.ATTACK_NEAREST:
            target = self._nearest(unit, enemies)
            self._attack(unit, target)
        elif action == MicroAction.ATTACK_WEAKEST:
            target = self._weakest(unit, enemies)
            self._attack(unit, target)
        elif action == MicroAction.ATTACK_BEST:
            self._attack(unit, best_target(unit, enemies))
        elif action == MicroAction.STIM:
            self._stim(unit)
        elif action == MicroAction.RETREAT:
            self._retreat(unit, rally_point)
        elif action == MicroAction.HOLD:
            unit.hold_position()
            self.orders_issued += 1
        elif action == MicroAction.NO_OP:
            # Continue current engine order untouched (preserves attack windup
            # and movement momentum at 2-frame / 11.2 Hz decision rates).
            self.orders_skipped += 1
        else:
            self.orders_skipped += 1

    def _move(self, unit: Unit, action: int) -> None:
        d = direction_of(action)
        target = Point2((unit.position.x + d.x * MOVE_STEP, unit.position.y + d.y * MOVE_STEP))
        # Clamp inside the playable area: an order to walk off the map is
        # silently dropped by the engine, which would look to the policy like an
        # action with no effect and slow learning at map edges.
        unit.move(self._clamp_to_map(target))
        self.orders_issued += 1

    def _attack(self, unit: Unit, target: Optional[Unit]) -> None:
        if target is None:
            # No visible enemy despite the mask permitting an attack. Move to
            # where we last expected one rather than standing idle.
            self.orders_skipped += 1
            return
        target_tag = getattr(target, "tag", None)
        if target_tag is not None and getattr(unit, "order_target", None) == target_tag:
            # Already attacking this exact target: skip re-issuing to avoid
            # resetting attack windup at high decision frequencies.
            self.orders_skipped += 1
            return
        unit.attack(target)
        self.orders_issued += 1

    def _stim(self, unit: Unit) -> None:
        ability = STIM_ABILITIES.get(unit.type_id.name)
        if ability is None:
            self.orders_skipped += 1
            return
        unit(ability)
        self.orders_issued += 1

    def _retreat(self, unit: Unit, rally_point: Optional[Point2]) -> None:
        target = rally_point
        if target is None:
            townhalls = getattr(self.bot, "townhalls", None)
            target = townhalls.first.position if townhalls else self.bot.start_location
        unit.move(target)
        self.orders_issued += 1

    # ------------------------------------------------------------------

    @staticmethod
    def _attackable(unit: Unit, enemies: Iterable[Unit]) -> list[Unit]:
        all_e = list(enemies)
        uname = getattr(getattr(unit, "type_id", None), "name", "").upper()
        if uname == "VIKINGFIGHTER":
            air_or_col = [
                e for e in all_e
                if getattr(e, "is_flying", False)
                or getattr(getattr(e, "type_id", None), "name", "").upper() == "COLOSSUS"
            ]
            if air_or_col:
                return air_or_col
        if not getattr(unit, "can_attack_air", True):
            ground = [e for e in all_e if not getattr(e, "is_flying", False)]
            if ground:
                return ground
        return all_e

    @classmethod
    def _nearest(cls, unit: Unit, enemies: Iterable[Unit]) -> Optional[Unit]:
        best, best_d = None, float("inf")
        for e in cls._attackable(unit, enemies):
            d = unit.position.distance_to(e.position)
            # Tag tie-break keeps target selection reproducible across runs.
            if d < best_d or (d == best_d and best is not None and e.tag < best.tag):
                best, best_d = e, d
        return best

    @classmethod
    def _weakest(cls, unit: Unit, enemies: Iterable[Unit]) -> Optional[Unit]:
        best, best_hp = None, float("inf")
        for e in cls._attackable(unit, enemies):
            hp = health_fraction(e)
            if hp < best_hp or (hp == best_hp and best is not None and e.tag < best.tag):
                best, best_hp = e, hp
        return best

    def _clamp_to_map(self, point: Point2) -> Point2:
        area = self.bot.game_info.playable_area
        x = min(max(point.x, area.x + 1), area.x + area.width - 1)
        y = min(max(point.y, area.y + 1), area.y + area.height - 1)
        return Point2((x, y))

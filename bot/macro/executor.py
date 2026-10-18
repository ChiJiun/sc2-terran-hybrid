"""Execute macro intents against the StarCraft II API.

Mechanical counterpart to ``build_order.py``. All decisions were already made
there; this module only knows how to spend resources and where to put buildings.
Keeping it decision-free is what lets the build order be tested without a game.
"""

from __future__ import annotations

from typing import Optional

from sc2.bot_ai import BotAI
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from bot.macro.build_order import Intent, MacroState


class MacroExecutor:
    """Reads game state into a ``MacroState`` and carries out intents."""

    def __init__(self, bot: BotAI):
        self.bot = bot
        self._depot_positions: list[Point2] = []

    # ------------------------------------------------------------------
    # state capture
    # ------------------------------------------------------------------

    def snapshot(self) -> MacroState:
        """Read the current game into the planner's input dataclass."""
        b = self.bot
        barracks = b.structures(UnitTypeId.BARRACKS)
        techlabs = b.structures(UnitTypeId.BARRACKSTECHLAB)
        return MacroState(
            minerals=b.minerals,
            vespene=b.vespene,
            supply_used=int(b.supply_used),
            supply_cap=int(b.supply_cap),
            supply_left=int(b.supply_left),
            workers=b.workers.amount,
            # ``ideal_harvesters`` already accounts for which patches and geysers
            # are actually saturated, so it beats any per-base estimate.
            ideal_workers=sum(t.ideal_harvesters for t in b.townhalls)
            + sum(g.ideal_harvesters for g in b.gas_buildings),
            bases=b.townhalls.amount,
            barracks=barracks.ready.amount,
            barracks_pending=int(b.already_pending(UnitTypeId.BARRACKS)),
            refineries=b.gas_buildings.amount,
            factories=b.structures(UnitTypeId.FACTORY).ready.amount,
            techlabs=techlabs.ready.amount,
            supply_depots_pending=int(b.already_pending(UnitTypeId.SUPPLYDEPOT)),
            bases_pending=int(b.already_pending(UnitTypeId.COMMANDCENTER)),
            army_supply=float(self.army_supply()),
            enemy_army_supply_seen=float(self.enemy_army_supply()),
            marines=b.units(UnitTypeId.MARINE).amount,
            marauders=b.units(UnitTypeId.MARAUDER).amount,
            has_orbital=b.structures(UnitTypeId.ORBITALCOMMAND).amount > 0,
            stimpack_done=UpgradeId.STIMPACK in b.state.upgrades,
            stimpack_pending=b.already_pending_upgrade(UpgradeId.STIMPACK) > 0,
            combat_shield_done=UpgradeId.SHIELDWALL in b.state.upgrades,
            combat_shield_pending=b.already_pending_upgrade(UpgradeId.SHIELDWALL) > 0,
            enemy_in_our_base=self.enemy_in_our_base(),
            enemy_base_known=bool(b.enemy_structures),
            game_seconds=float(b.time),
        )

    def army_supply(self) -> float:
        b = self.bot
        return b.units(UnitTypeId.MARINE).amount * 1.0 + b.units(UnitTypeId.MARAUDER).amount * 2.0

    def enemy_army_supply(self) -> float:
        """Supply cost of the enemy combat units we can currently see.

        This feeds the encoder's relative-strength feature, so it has to be
        populated here: during training the environment supplies a real value,
        and leaving it at its default would make that feature constant on the
        ladder while varying in training -- a train/deploy distribution mismatch
        in the very observation the shared encoder exists to keep identical.

        Snapshots (fog-of-war memories) are excluded because a remembered unit
        may be long dead, and stale strength estimates are worse than a smaller
        accurate one.
        """
        b = self.bot
        if not b.enemy_units:
            return 0.0
        total = 0.0
        for unit in b.enemy_units:
            if unit.is_structure or unit.is_snapshot:
                continue
            total += self._supply_cost(unit)
        return total

    def _supply_cost(self, unit) -> float:
        """Supply cost of one unit, falling back to a flat estimate.

        ``calculate_supply_cost`` needs the game data table, which is absent for
        unit types the API does not know about. One supply is the right fallback:
        it is the most common cost, and a slightly wrong strength ratio is far
        better than an exception inside the observation encoder.
        """
        try:
            return float(self.bot.calculate_supply_cost(unit.type_id))
        except Exception:
            return 1.0

    def enemy_in_our_base(self, radius: float = 25.0) -> bool:
        """Any enemy combat unit near one of our townhalls."""
        b = self.bot
        if not b.townhalls or not b.enemy_units:
            return False
        threats = b.enemy_units.filter(lambda u: not u.is_structure and u.can_attack)
        return any(
            th.position.distance_to(e.position) < radius for th in b.townhalls for e in threats
        )

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------

    async def execute(self, intents: list[Intent], state: MacroState) -> None:
        """Attempt each intent in priority order.

        Failures are silent by design: an intent that cannot be afforded or
        placed this frame will simply be re-proposed next frame. Raising here
        would end the match over a transient condition like a blocked build site.
        """
        for intent in intents:
            try:
                await self._execute_one(intent, state)
            except Exception:
                # A single failed order must never forfeit the game.
                continue

    async def _execute_one(self, intent: Intent, state: MacroState) -> None:
        b = self.bot

        if intent is Intent.TRAIN_WORKER:
            for th in b.townhalls.idle:
                if b.can_afford(UnitTypeId.SCV):
                    th.train(UnitTypeId.SCV)

        elif intent is Intent.BUILD_SUPPLY:
            if b.can_afford(UnitTypeId.SUPPLYDEPOT):
                await b.build(UnitTypeId.SUPPLYDEPOT, near=self._depot_site())

        elif intent is Intent.BUILD_BARRACKS:
            if b.can_afford(UnitTypeId.BARRACKS):
                await b.build(UnitTypeId.BARRACKS, near=self._production_site())

        elif intent is Intent.BUILD_REFINERY:
            for th in b.townhalls.ready:
                for geyser in b.vespene_geyser.closer_than(10.0, th):
                    if b.can_afford(UnitTypeId.REFINERY) and not b.gas_buildings.closer_than(
                        1.0, geyser
                    ):
                        worker = b.select_build_worker(geyser.position)
                        if worker:
                            worker.build_gas(geyser)
                            return

        elif intent is Intent.EXPAND:
            if b.can_afford(UnitTypeId.COMMANDCENTER):
                await b.expand_now()

        elif intent is Intent.UPGRADE_ORBITAL:
            for cc in b.townhalls(UnitTypeId.COMMANDCENTER).idle:
                if b.can_afford(UnitTypeId.ORBITALCOMMAND):
                    cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND)
                    return

        elif intent is Intent.BUILD_TECHLAB:
            for rax in b.structures(UnitTypeId.BARRACKS).ready.idle:
                if rax.add_on_tag == 0 and b.can_afford(UnitTypeId.BARRACKSTECHLAB):
                    rax.build(UnitTypeId.BARRACKSTECHLAB)
                    return

        elif intent is Intent.RESEARCH_COMBAT_SHIELD:
            await self._research(UpgradeId.SHIELDWALL)

        elif intent is Intent.RESEARCH_STIMPACK:
            await self._research(UpgradeId.STIMPACK)

        elif intent is Intent.TRAIN_MARINE:
            for rax in b.structures(UnitTypeId.BARRACKS).ready.idle:
                if b.can_afford(UnitTypeId.MARINE):
                    rax.train(UnitTypeId.MARINE)

        elif intent is Intent.TRAIN_MARAUDER:
            for rax in b.structures(UnitTypeId.BARRACKS).ready.idle:
                if rax.add_on_tag != 0 and b.can_afford(UnitTypeId.MARAUDER):
                    rax.train(UnitTypeId.MARAUDER)
                    return

        elif intent is Intent.SCOUT:
            await self._scout()

    async def _research(self, upgrade: UpgradeId) -> None:
        b = self.bot
        if b.can_afford(upgrade):
            for lab in b.structures(UnitTypeId.BARRACKSTECHLAB).ready.idle:
                lab.research(upgrade)
                return

    async def _scout(self) -> None:
        """Send one worker to look for the enemy base.

        A worker rather than a Marine: the army is more valuable than 50 minerals
        of mining time, and Marines are needed at home for defence.
        """
        b = self.bot
        if not b.workers or not b.enemy_start_locations:
            return
        scout = b.workers.random
        scout.move(b.enemy_start_locations[0])

    # ------------------------------------------------------------------
    # placement
    # ------------------------------------------------------------------

    def _depot_site(self) -> Point2:
        """Prefer the main ramp so Depots can wall it, then fall back to the base.

        Walling the ramp with Depots is disproportionately valuable against early
        aggression, which is where a simple macro bot most often loses outright.
        """
        b = self.bot
        ramp = getattr(b, "main_base_ramp", None)
        if ramp is not None:
            try:
                for pos in ramp.corner_depots:
                    if not b.structures.closer_than(1.0, pos):
                        return pos
            except Exception:
                pass
        return b.townhalls.first.position.towards(b.game_info.map_center, 8)

    def _production_site(self) -> Point2:
        """Place Barracks between the base and the map centre.

        Behind the townhall would be safer but blocks worker paths and makes
        newly produced units walk around the base before reaching the rally point.
        """
        b = self.bot
        return b.townhalls.first.position.towards(b.game_info.map_center, 10)

"""The ladder bot: scripted macro plus switchable micro.

``MICRO_MODE`` selects the micro controller:

* ``rl`` (default) -- the trained ONNX policy, falling back to scripted micro if
  the model is missing or fails to load,
* ``scripted`` -- the rule-based baseline.

Both paths emit the same action ids and are executed by the same dispatcher, so
running the ladder twice with the flag flipped is a clean A/B test: the only
difference is the decision function.
"""

from __future__ import annotations

import os
from typing import Optional

from sc2.bot_ai import BotAI
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from bot.macro.build_order import Intent, MacroConfig, MacroPlanner
from bot.macro.executor import MacroExecutor
from bot.micro.actions import ACTION_DIM
from bot.micro.dispatcher import MicroDispatcher
from bot.micro.encoder import encode_group, health_fraction
from bot.micro.actions import legal_mask
from bot.micro.scripted import ScriptedMicro

COMBAT_UNITS = (UnitTypeId.MARINE, UnitTypeId.MARAUDER)

MICRO_EVERY_N_STEPS = 2
"""Re-issue micro orders every other step.

Every step is wasteful -- orders take time to execute and re-issuing cancels the
previous one, which in the worst case leaves a unit vibrating in place instead of
shooting. Every other step is responsive enough for Marine micro while halving
both the API traffic and the inference cost.
"""


class TerranHybridBot(BotAI):
    NAME = "TerranHybrid"
    RACE = "Terran"

    def __init__(
        self,
        *,
        micro_mode: Optional[str] = None,
        macro_config: Optional[MacroConfig] = None,
        model_path: Optional[str] = None,
    ):
        super().__init__()
        self.planner = MacroPlanner(macro_config)
        self.scripted_micro = ScriptedMicro()
        self.micro_mode = (micro_mode or os.environ.get("MICRO_MODE", "rl")).lower()
        self.model_path = model_path or os.environ.get("MICRO_MODEL_PATH")
        self.policy = None
        self.executor: Optional[MacroExecutor] = None
        self.dispatcher: Optional[MicroDispatcher] = None
        self._stance: Intent = Intent.RALLY
        self._engagement_start: Optional[float] = None
        self._policy_failures = 0

    # ------------------------------------------------------------------

    async def on_start(self) -> None:
        self.executor = MacroExecutor(self)
        self.dispatcher = MicroDispatcher(self)

        if self.micro_mode == "rl":
            from bot.micro.rl_policy import try_load

            self.policy = try_load(self.model_path)
            if self.policy is None:
                # Degrade rather than forfeit. A game played with the baseline
                # still scores; a crashed bot loses and teaches us nothing.
                print("MICRO: no policy found, falling back to scripted micro")
                self.micro_mode = "scripted"
            else:
                print(f"MICRO: rl policy loaded ({self.policy.size_bytes / 1024:.0f} KiB)")
        else:
            print("MICRO: scripted")

    async def on_step(self, iteration: int) -> None:
        if self.executor is None or self.dispatcher is None:
            return

        state = self.executor.snapshot()
        intents = self.planner.plan(state)
        self._stance = intents[-1]

        await self.executor.execute(intents, state)
        await self.distribute_workers()

        if iteration % MICRO_EVERY_N_STEPS == 0:
            self._run_micro(state)

    # ------------------------------------------------------------------
    # micro
    # ------------------------------------------------------------------

    def _run_micro(self, state) -> None:
        army = self.units.of_type(COMBAT_UNITS).ready
        if not army:
            self._engagement_start = None
            return

        target = self._stance_target()
        enemies = self._relevant_enemies(army)

        if not enemies:
            # Nothing to fight: walk the army at its objective in one order
            # rather than paying for per-unit inference on a march.
            for unit in army:
                unit.attack(target)
            self._engagement_start = None
            return

        if self._engagement_start is None:
            self._engagement_start = float(self.time)

        actions = self._decide(army, enemies, state)
        self.dispatcher.dispatch(
            list(army), actions, enemies, rally_point=self._rally_point()
        )

    def _decide(self, army, enemies, state) -> list[int]:
        can_stim = state.stimpack_done
        if self.micro_mode != "rl" or self.policy is None:
            return self.scripted_micro.act_group(
                list(army), list(army), list(enemies), can_stim=can_stim
            )

        units = list(army)
        obs = encode_group(
            units,
            units,
            list(enemies),
            own_supply=state.army_supply,
            enemy_supply=state.enemy_army_supply_seen,
            engagement_seconds=float(self.time) - (self._engagement_start or float(self.time)),
        )
        masks = [
            legal_mask(
                has_enemies=True,
                can_stim=can_stim and u.type_id in COMBAT_UNITS,
                is_stimmed=self._is_stimmed(u),
                hp_fraction=health_fraction(u),
            )
            for u in units
        ]
        import numpy as np

        try:
            return self.policy.act(obs, np.asarray(masks, dtype=bool)).tolist()
        except Exception:
            # One bad inference should not end the match. After repeated
            # failures stop retrying and stay on the baseline for the rest of
            # the game, so we do not pay the exception cost every step.
            self._policy_failures += 1
            if self._policy_failures >= 3:
                print("MICRO: policy failed repeatedly, switching to scripted")
                self.micro_mode = "scripted"
            return self.scripted_micro.act_group(
                units, units, list(enemies), can_stim=can_stim
            )

    @staticmethod
    def _is_stimmed(unit) -> bool:
        from sc2.ids.buff_id import BuffId

        return BuffId.STIMPACK in unit.buffs or BuffId.STIMPACKMARAUDER in unit.buffs

    # ------------------------------------------------------------------
    # targeting
    # ------------------------------------------------------------------

    def _relevant_enemies(self, army):
        """Visible enemies near our army.

        Restricted to a radius because the encoder only describes local
        surroundings; feeding it a unit on the far side of the map would waste
        neighbour slots on something irrelevant to this fight.
        """
        if not self.enemy_units and not self.enemy_structures:
            return []
        centre = army.center
        threats = self.enemy_units.filter(lambda u: not u.is_snapshot)
        near = [u for u in threats if centre.distance_to(u.position) < 20.0]
        if near:
            return near
        return [u for u in self.enemy_structures if centre.distance_to(u.position) < 20.0]

    def _stance_target(self) -> Point2:
        if self._stance is Intent.ATTACK:
            if self.enemy_structures:
                return self.enemy_structures.closest_to(self.units.center).position
            return self.enemy_start_locations[0]
        if self._stance is Intent.DEFEND:
            if self.townhalls:
                return self.townhalls.closest_to(self.game_info.map_center).position
        return self._rally_point()

    def _rally_point(self) -> Point2:
        """Just outside the main, so reinforcements gather somewhere useful
        instead of clumping on top of the townhall."""
        if not self.townhalls:
            return self.game_info.map_center
        return self.townhalls.first.position.towards(self.game_info.map_center, 7)

    # ------------------------------------------------------------------

    async def on_end(self, result) -> None:
        orders = self.dispatcher.orders_issued if self.dispatcher else 0
        skipped = self.dispatcher.orders_skipped if self.dispatcher else 0
        print(
            f"Result: {result} | micro={self.micro_mode} "
            f"orders={orders} skipped={skipped} time={self.time_formatted}"
        )

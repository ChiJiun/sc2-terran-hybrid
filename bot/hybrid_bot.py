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

import numpy as np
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
from bot.tactics.army import Hunt, Regroup, Role, Squads, as_xy, centre_and_spread, engaged_masks

COMBAT_UNITS = (UnitTypeId.MARINE, UnitTypeId.MARAUDER)

NOT_A_TARGET = frozenset(
    {UnitTypeId.LARVA, UnitTypeId.EGG, UnitTypeId.ADEPTPHASESHIFT}
)
"""Enemy units that are never worth handing to micro: they cannot be killed
usefully, and each one would take a neighbour slot from a real threat."""

ARMED_STRUCTURES = frozenset(
    {
        UnitTypeId.PHOTONCANNON,
        UnitTypeId.SPINECRAWLER,
        UnitTypeId.BUNKER,
        UnitTypeId.PLANETARYFORTRESS,
    }
)
"""Buildings that shoot ground units, so walking past them is a fight. Every
other building is razed by a plain attack-move, without micro."""

HOME_RADIUS = 30.0
"""A unit within this distance of one of our townhalls is "at home"."""

MARCH_REISSUE_SECONDS = 5.0
"""A marching unit keeps its order this long before it is sent again."""

MARCH_ARRIVED = 8.0
"""An idle unit this close to its destination has arrived: a big army cannot
all stand on one point, and re-ordering the outer ranks every step would only
make them shuffle."""

MICRO_EVERY_N_STEPS = 2
"""Re-issue micro orders every other step.

Every step is wasteful -- orders take time to execute and re-issuing cancels the
previous one, which in the worst case leaves a unit vibrating in place instead of
shooting. Every other step is responsive enough for Marine micro while halving
both the API traffic and the inference cost.

Macro runs on the steps in between. Reading the game state and moving the army
are the two expensive halves of ``on_step``, and with 150 supply on the map
doing both in one step is what the ladder's per-step time limit punishes; a
build decision loses nothing by being 0.18 s older.
"""

CHORES_EVERY_N_STEPS = 8
"""Worker distribution and upkeep run every eighth step (~1.4 s of game time).

``distribute_workers`` walks every worker and every base; nothing it corrects
changes faster than that, and it was the largest single cost in ``on_step``.
Must be a multiple of four so both chores land on macro steps.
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
        self._state = None
        self.squads = Squads()
        self.regroup = Regroup()
        self.hunt = Hunt()
        self._marching: dict[int, tuple[bool, float, float, float]] = {}
        self._expansions: Optional[list[tuple[float, float]]] = None
        self._engagement_start: Optional[float] = None
        self._policy_failures = 0

    # ------------------------------------------------------------------

    async def on_start(self) -> None:
        self.executor = MacroExecutor(self)
        self.dispatcher = MicroDispatcher(self)
        # The expansion list is computed on first use and takes over 100 ms;
        # pay for it here, where no step is being timed.
        self._expansions = [(p.x, p.y) for p in self.expansion_locations_list]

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

        if iteration % MICRO_EVERY_N_STEPS == 1 and self._state is not None:
            # Micro step. It works from the macro state of the step before:
            # the stance and the upgrade flags do not change that fast.
            self._run_micro(self._state)
            return

        state = self.executor.snapshot()
        intents = self.planner.plan(state)
        self._stance = intents[-1]
        self._state = state

        await self.executor.execute(intents, state)
        if iteration % CHORES_EVERY_N_STEPS == 0:
            await self.distribute_workers()
        elif iteration % CHORES_EVERY_N_STEPS == CHORES_EVERY_N_STEPS // 2:
            self.executor.upkeep()

    # ------------------------------------------------------------------
    # micro
    # ------------------------------------------------------------------

    def _run_micro(self, state) -> None:
        """Micro for the units in a fight, marching orders for everyone else.

        Only Marines and Marauders within reach of an enemy go through the
        micro controller (scripted or RL -- the policy was trained on exactly
        that situation). The rest are moved by the rules in ``bot/tactics``.
        """
        army = self.units.of_type(COMBAT_UNITS).ready
        if not army:
            self._engagement_start = None
            self.squads.reset()
            self.regroup.reset()
            return

        units = list(army)
        xy = as_xy([(u.position.x, u.position.y) for u in units])
        stance = self._stance
        rally = self._rally_point()

        # Falling back: units still out on the map break off and come home
        # instead of finishing a fight that has already been judged lost.
        at_home = self._at_home(xy)
        eligible = at_home if stance is Intent.RALLY else np.ones(len(units), dtype=bool)

        threats = self._threats()
        enemy_xy = as_xy([(e.position.x, e.position.y) for e in threats])
        fighting = np.zeros(len(units), dtype=bool)
        in_fight, seen = engaged_masks(xy[eligible], enemy_xy)
        fighting[eligible] = in_fight

        fighters = [u for u, f in zip(units, fighting) if f]
        if fighters:
            enemies = [e for e, m in zip(threats, seen) if m]
            if self._engagement_start is None:
                self._engagement_start = float(self.time)
            actions = self._decide(fighters, enemies, state)
            self.dispatcher.dispatch(fighters, actions, enemies, rally_point=rally)
            for unit in fighters:
                # Micro has replaced whatever marching order the unit had.
                self._marching.pop(unit.tag, None)
        else:
            self._engagement_start = None

        self._march_army(units, xy, fighting, at_home, rally)

    def _march_army(self, units, xy, fighting, at_home, rally: Point2) -> None:
        stance = self._stance
        roles, _ = self.squads.update(
            [u.tag for u in units], xy, attacking=stance is Intent.ATTACK
        )
        threat = self.executor.threat_position if self.executor else None

        if stance is not Intent.ATTACK:
            self.regroup.reset()
            for i, unit in enumerate(units):
                if fighting[i]:
                    continue
                if stance is Intent.DEFEND:
                    self._march(unit, threat or rally, attack=True)
                else:
                    # Attack-move around home, but a plain move for a unit
                    # running back from a lost attack: attack-moving away from
                    # an enemy just turns it round to shoot.
                    self._march(unit, rally, attack=bool(at_home[i]))
            return

        main = np.fromiter((r is Role.MAIN for r in roles), dtype=bool, count=len(units))
        centre, spread = centre_and_spread(xy[main])
        centre_point = Point2(centre)
        main_fighting = fighting & main
        if main_fighting.any():
            # Part of the main body is in a fight: the rest closes on it
            # rather than walking past towards the objective.
            self.regroup.reset()
            battle, _ = centre_and_spread(xy[main_fighting])
            main_goal = Point2(battle)
        elif self.regroup.update(spread, float(self.time)):
            main_goal = centre_point
        else:
            main_goal = self._attack_target(centre)

        for i, unit in enumerate(units):
            if fighting[i]:
                continue
            role = roles[i]
            if role is Role.MAIN:
                self._march(unit, main_goal, attack=True)
            elif threat is not None:
                # A raid too small to recall the army for: reinforcements
                # that have not left yet deal with it.
                self._march(unit, threat, attack=True)
            elif role is Role.CONVOY:
                self._march(unit, centre_point, attack=True)
            else:
                self._march(unit, rally, attack=True)

    def _march(self, unit, dest: Point2, *, attack: bool) -> None:
        """Order ``unit`` to ``dest`` unless it is already on its way there."""
        now = float(self.time)
        if unit.is_idle:
            if unit.distance_to(dest) < MARCH_ARRIVED:
                return
        else:
            last = self._marching.get(unit.tag)
            if (
                last is not None
                and last[0] == attack
                and now - last[3] < MARCH_REISSUE_SECONDS
                and abs(last[1] - dest.x) + abs(last[2] - dest.y) < 3.0
            ):
                return
        if attack:
            unit.attack(dest)
        else:
            unit.move(dest)
        self._marching[unit.tag] = (attack, dest.x, dest.y, now)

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

    def _threats(self) -> list:
        """Enemies worth a fight: visible, targetable units and armed buildings.

        Cloaked or burrowed units that nothing of ours detects are left out.
        They cannot be shot, and handing them to micro makes the army stand
        still "attacking" something it cannot hit.
        """
        threats = [
            u
            for u in self.enemy_units
            if not u.is_snapshot and u.can_be_attacked and u.type_id not in NOT_A_TARGET
        ]
        threats.extend(
            s
            for s in self.enemy_structures
            if s.type_id in ARMED_STRUCTURES and not s.is_snapshot
        )
        return threats

    def _at_home(self, xy: np.ndarray) -> np.ndarray:
        """Which of the positions are near one of our townhalls."""
        if not self.townhalls:
            return np.ones(len(xy), dtype=bool)
        halls = as_xy([(t.position.x, t.position.y) for t in self.townhalls])
        delta = xy[:, None, :] - halls[None, :, :]
        return np.hypot(delta[..., 0], delta[..., 1]).min(axis=1) < HOME_RADIUS

    def _attack_target(self, army_centre: tuple[float, float]) -> Point2:
        """Nearest known enemy building; once none is left, tour the bases."""
        if self._expansions is None:
            self._expansions = [(p.x, p.y) for p in self.expansion_locations_list]
        start = self.enemy_start_locations[0]
        structures = [(s.position.x, s.position.y) for s in self.enemy_structures]
        return Point2(
            self.hunt.target(army_centre, structures, (start.x, start.y), self._expansions)
        )

    def _rally_point(self) -> Point2:
        """In front of our base nearest the enemy, so the army gathers where
        an attack will arrive rather than on top of the main townhall."""
        if not self.townhalls:
            return self.game_info.map_center
        enemy = self.enemy_start_locations[0]
        halls = self.townhalls.ready or self.townhalls
        front = min(halls, key=lambda t: (t.position.distance_to(enemy), t.tag))
        return front.position.towards(self.game_info.map_center, 8)

    async def on_unit_destroyed(self, unit_tag: int) -> None:
        self._marching.pop(unit_tag, None)
        if self.executor is not None:
            self.executor.forget_enemy(unit_tag)

    # ------------------------------------------------------------------

    async def on_end(self, result) -> None:
        orders = self.dispatcher.orders_issued if self.dispatcher else 0
        skipped = self.dispatcher.orders_skipped if self.dispatcher else 0
        print(
            f"Result: {result} | micro={self.micro_mode} "
            f"orders={orders} skipped={skipped} time={self.time_formatted}"
        )

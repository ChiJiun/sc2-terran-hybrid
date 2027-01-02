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

import asyncio
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
from sc2.bot_ai import BotAI
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.protocol import ConnectionAlreadyClosedError, ProtocolError

from bot.common.guard import StepGuard
from bot.macro.build_order import (
    OPENINGS,
    Intent,
    MacroConfig,
    MacroPlanner,
    MacroState,
    choose_opening,
)
from bot.macro.executor import VEHICLES, MacroExecutor
from bot.macro.scouting import VIKING_PREY, Opening, clear_spot
from bot.macro.strategy import RULES, Strategist, StrategyNet, features
from bot.macro.surrender import Surrender
from bot.macro.tool_policy import MacroToolNet, ToolPicker
from bot.macro.winrate import WinRate
from bot.micro import craft
from bot.micro.actions import ACTION_DIM, group_masks
from bot.micro.dispatcher import STIM_ABILITIES, MicroDispatcher
from bot.micro.encoder import army_supply, encode_group
from bot.micro.scripted import ScriptedMicro
from bot.raider import Raider
from bot.tactics.army import (
    Guns,
    Hunt,
    Lookout,
    Regroup,
    Role,
    Squads,
    Sweep,
    as_xy,
    centre_and_spread,
    engaged_masks,
    home_guard,
    search_spots,
    ahead_of_tanks,
    support_point,
    unopposed,
)
from bot.tactics.dodge import escape
from bot.tactics.raven import MISSILE_LASTS, Foe, choose_spell
from bot.tactics import battle
from bot.tactics.siege import Assault, Dig, GUN_REACH, SiegeControl

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
WIN_RATE_MODEL = (
    _MODELS_DIR / "winrate.onnx"
    if (_MODELS_DIR / "winrate.onnx").exists()
    else _MODELS_DIR / "winrate.npz"
)
_DISABLE_VALUES = frozenset({"0", "off", "none", "false"})


def _resolve_model(env_var: str, default_name: str) -> Optional[str]:
    """Resolve an ONNX model path from env override or shipped ``models/<default_name>``."""
    raw = os.environ.get(env_var)
    if raw is not None:
        if raw.strip().lower() in _DISABLE_VALUES or not raw.strip():
            return None
        return raw
    candidate = _MODELS_DIR / default_name
    return str(candidate) if candidate.exists() else None
COMBAT_UNITS = (UnitTypeId.MARINE, UnitTypeId.MARAUDER)
"""What the micro policy controls: the only units it was trained on."""

TANKS = (UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED)
TANKS_TO_WAIT_FOR = 3
ARMY_UNITS = (*COMBAT_UNITS, *VEHICLES)
DODGERS = tuple(
    {*ARMY_UNITS, UnitTypeId.MEDIVAC, UnitTypeId.VIKINGFIGHTER, UnitTypeId.RAVEN, UnitTypeId.SCV}
    - {UnitTypeId.SIEGETANKSIEGED}
)
RAVEN_SPELLS = {
    "matrix": AbilityId.EFFECT_INTERFERENCEMATRIX,
    "missile": AbilityId.EFFECT_ANTIARMORMISSILE,
}
SWEEPERS = (*COMBAT_UNITS, UnitTypeId.HELLION, UnitTypeId.HELLIONTANK)
STORM_STIM_HEALTH = 25.0
"""Below this a unit storming Siege Tanks does not pay the health for Stimpack."""
ASSAULT_RADIUS = 30.0
"""Our Tanks this near to an enemy one take part in the fight over it."""
TANK_ESCORT = 4.0
TANK_POST_RADIUS = 9.0
"""A Tank this close to the rally point digs in there while the army waits."""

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

ENEMY_MAIN_RADIUS = 15.0
"""An army whose middle is this close to the enemy start stands in their main."""

LEAVE_SECONDS = 5.0
"""Time the winner's game gets to finish after we have given up."""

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

BUNKER_BOARDING_SECONDS = 12.0
"""A Marine sent into a Bunker is left alone this long to get there."""

BUNKER_REACH = 30.0

MEDIVAC_ARRIVED = 3.0
MEDIVAC_RETREAT_HEALTH = 0.35
SPELLS = {
    EffectId.PSISTORMPERSISTENT: (1.75, True),
    EffectId.RAVAGERCORROSIVEBILECP: (1.1, True),
    EffectId.NUKEPERSISTENT: (8.5, True),
    EffectId.LURKERMP: (1.0, False),
    EffectId.BLINDINGCLOUDCP: (2.2, False),
    EffectId.LIBERATORTARGETMORPHPERSISTENT: (5.0, False),
    EffectId.LIBERATORTARGETMORPHDELAYPERSISTENT: (5.0, False),
}
"""Radius of each spell worth running from, and whether it hits flyers."""
PURIFICATION_NOVA = (2.0, False)
KD8_CHARGE = (2.2, False)
"""The same for the ball a Disruptor sends out and Reaper KD8 charges."""
STEP_FRAMES = 4
"""Frames from one step to the next, python-sc2's own default."""
CRAFT_SIGHT = 16.0
SAME_SPOT = 0.5
"""A unit already on its way this near to where it should go is not told again."""
VIKING_REACH = 16.0
"""Vikings leave the army for a target this close, their range being nine."""

CHORES_EVERY_N_STEPS = 8
"""Worker distribution and upkeep run every eighth step (~1.4 s of game time).

``distribute_workers`` walks every worker and every base; nothing it corrects
changes faster than that, and it was the largest single cost in ``on_step``.
Must be a multiple of four so both chores land on macro steps.
"""


def _game_is_gone(exc: Exception) -> bool:
    return isinstance(exc, ConnectionAlreadyClosedError) or (
        isinstance(exc, ProtocolError) and exc.is_game_over_error
    )


def big_flyers(enemies) -> list:
    """What Marines have to run under to win: Carriers and the like."""
    return [e for e in enemies if e.is_flying and e.name.upper() in VIKING_PREY]


class TerranHybridBot(BotAI):
    NAME = "TerranHybrid"
    RACE = "Terran"

    def __init__(
        self,
        *,
        micro_mode: Optional[str] = None,
        macro_config: Optional[MacroConfig] = None,
        model_path: Optional[str] = None,
        opening: Optional[str] = None,
        surrenders: bool = False,
    ):
        super().__init__()
        early_train = bool(os.environ.get("TRAIN_EARLY_SURRENDER"))
        self.surrender = Surrender(fast_train=early_train) if (surrenders or early_train) else None
        self.opening_name = (opening or os.environ.get("OPENING") or "auto").lower()
        self.changes = ""
        """Settings changed whatever is played, see ``with_changes``."""
        self._opening_wanted = macro_config is None
        self.guard = StepGuard(fatal=_game_is_gone)
        self.planner = MacroPlanner(macro_config or replace(OPENINGS["standard"]))
        self.scripted_micro = ScriptedMicro()
        self._missiles: list = []
        self.micro_mode = (micro_mode or os.environ.get("MICRO_MODE", "rl")).lower()
        self.model_path = model_path or os.environ.get("MICRO_MODEL_PATH")
        self.policy = None
        self.executor: Optional[MacroExecutor] = None
        self.dispatcher: Optional[MicroDispatcher] = None
        self._stance: Intent = Intent.RALLY
        self._state = None
        self.squads = Squads()
        self.regroup = Regroup()
        self.lookout = Lookout()
        self.hunt = Hunt(lookout=self.lookout)
        self.guns = Guns()
        self.sweep = Sweep(lookout=self.lookout)
        self._broke_in = False
        self.siege = SiegeControl()
        self.assault = Assault(TANKS_TO_WAIT_FOR)
        self.battles: Optional[battle.BattleChoice] = None
        self._battle_choice = battle.RULES
        self.raider = Raider(self)
        self._marching: dict[int, tuple[bool, float, float, float]] = {}
        self.crafts = craft.PROVEN
        """The kinds of units that fight in their own way, see ``craft``."""
        self._crafting: set[int] = set()
        self.quick_micro = True
        """Whether Marines and Marauders in a fight are also asked on the steps
        in between: every 4 game frames instead of 8."""
        self._micro_units: set[int] = set()
        self._micro_support = 0.0
        self.fight_frames = STEP_FRAMES
        """How often, in frames, a unit in a fight is asked what to do."""
        self._next_step = 0
        self._extra_steps = 0
        self._last_rt_loop = -STEP_FRAMES
        self._rt_step = 0
        self._expansions: Optional[list[tuple[float, float]]] = None
        self._engagement_start: Optional[float] = None
        self._policy_failures = 0
        self._boarding: dict[int, tuple[int, float]] = {}
        self._timeline: list[str] = []
        self._scans = 0
        self._read_opening = Opening.UNKNOWN
        self._reads: list[str] = []
        self._look_times = [75.0, 100.0, 135.0]
        self.strategist: Optional[Strategist] = None
        self.tool_picker: Optional[ToolPicker] = None
        self._main_distance = 0.0
        raw_chat = os.environ.get("SHOW_WINRATE_CHAT", "").strip().lower()
        if raw_chat in _DISABLE_VALUES:
            self._winrate_chat_every = 0.0
        elif raw_chat:
            self._winrate_chat_every = 5.0 if raw_chat == "1" else max(0.0, float(raw_chat))
        else:
            # Against a human (one-click zip / --human), report ONNX win rate every 10s.
            self._winrate_chat_every = 10.0 if surrenders else 0.0
        self._next_winrate_chat = self._winrate_chat_every
        self._winrate_model: Optional[WinRate] = None
        self._winrate_ema: Optional[float] = None
        self._winrate_ema_at = -1e9
        self._winrate_history: list[tuple[float, float]] = []

    # ------------------------------------------------------------------

    async def on_start(self) -> None:
        self._main_distance = self.start_location.distance_to(self.enemy_start_locations[0])
        if WIN_RATE_MODEL.exists():
            with self.guard("winrate"):
                self._winrate_model = WinRate.load(str(WIN_RATE_MODEL))
                if self.surrender is not None:
                    self.surrender.win_rate = self._winrate_model
        if self._opening_wanted:
            # Not before the game starts: the enemy race is not known earlier.
            with self.guard("strategy"):
                self._load_strategist()
            with self.guard("battle"):
                self._load_battle_model()
            with self.guard("macro_tools"):
                self._load_tool_picker()
            self.opening_name = choose_opening(self.opening_name, self.enemy_race.name)
            changes = self.changes or os.environ.get("MACRO_CHANGES", "")
            self.planner = MacroPlanner(replace(OPENINGS[self.opening_name]), changes)
            print(f"OPENING: {self.opening_name} against {self.enemy_race.name} {changes}")
        self.executor = MacroExecutor(self)
        self.dispatcher = MicroDispatcher(self)
        with self.guard("mining"):
            self.executor.split_opening_workers()
        # The expansion list is computed on first use and takes over 100 ms;
        # pay for it here, where no step is being timed.
        self._expansions = [(p.x, p.y) for p in self.expansion_locations_list]
        try:
            await self.executor.prepare()
        except Exception as exc:
            # Without it there is no scouting; the game is still playable.
            print(f"SCOUTING: off, {exc!r}")

        if self.micro_mode == "rl":
            from bot.micro.rl_policy import try_load

            self.policy = try_load(self.model_path)
            if self.policy is None:
                # Degrade rather than forfeit. A game played with the baseline
                # still scores; a crashed bot loses and teaches us nothing.
                print("MICRO: no policy found, falling back to scripted micro")
                self.micro_mode = "scripted"
            else:
                if getattr(self.policy, "action_dim", 0) >= 15 and not self.realtime:
                    # Enable 2-frame (11.2 Hz / 89 ms) combat-only micro loop for NO_OP policies.
                    self.fight_frames = min(self.fight_frames, 2)
                print(
                    f"MICRO: rl policy loaded ({self.policy.size_bytes / 1024:.0f} KiB, "
                    f"obs={self.policy.obs_dim}, act={self.policy.action_dim}, fight_frames={self.fight_frames})"
                )
        else:
            print("MICRO: scripted")

    async def on_step(self, iteration: int) -> None:
        if self.executor is None or self.dispatcher is None:
            return
        if self.realtime:
            now = self.state.game_loop
            if now - self._last_rt_loop < STEP_FRAMES:
                return
            self._last_rt_loop = now
            step_idx = self._rt_step
            self._rt_step += 1
            await self._step(step_idx)
            return
        if self.fight_frames >= STEP_FRAMES:
            await self._step(iteration)
            return
        # The game looks no closer than one frame at a time. Doing so all game
        # long would cost four times the computing for nothing, so only units in
        # a fight are asked in between, and all else keeps its rhythm.
        now = self.state.game_loop
        has_noop_policy = self.policy is not None and getattr(self.policy, "action_dim", 0) >= 15
        if now < self._next_step:
            self._extra_steps += 1
            with self.guard("micro"):
                self._keep_crafting()
                if has_noop_policy and self._micro_units and self._state is not None:
                    self._keep_fighting(self._state)
                if self._crafting or (has_noop_policy and self._micro_units):
                    self._dodge()
        else:
            self._next_step = now + STEP_FRAMES
            await self._step(iteration - self._extra_steps)
        left = self._next_step - now
        fast_combat = bool(self._crafting) or (has_noop_policy and bool(self._micro_units))
        self.client.game_step = min(self.fight_frames, left) if fast_combat else left

    async def _step(self, iteration: int) -> None:
        if self.surrender is not None and self._state is not None and await self._give_up():
            return
        if (
            self._winrate_chat_every > 0
            and self._winrate_ema is not None
            and float(self.time) >= self._next_winrate_chat
        ):
            self._next_winrate_chat = float(self.time) + self._winrate_chat_every
            with self.guard("winrate_chat"):
                await self.chat_send(f"WinRate(ONNX): {self._winrate_ema * 100:.1f}%")

        with self.guard("mining"):
            # First, so that whatever else an SCV is told this step replaces it.
            self.executor.hurry_miners()

        if iteration % MICRO_EVERY_N_STEPS == 1 and self._state is not None:
            # Micro step. It works from the macro state of the step before:
            # the stance and the upgrade flags do not change that fast.
            with self.guard("micro"):
                self._run_micro(self._state)
            return

        with self.guard("micro"):
            self._keep_crafting()
            if self.quick_micro and self._state is not None:
                self._keep_fighting(self._state)
            if self._crafting or self._micro_units:
                self._dodge()  # the orders just given must not send anyone back in
        with self.guard("macro"):
            await self._run_macro()
        with self.guard("chores"):
            if self.planner.evacuate_from:
                self.executor.evacuate(self.planner.evacuate_from)
            if iteration % CHORES_EVERY_N_STEPS == 0:
                await self.distribute_workers()
                await self.executor.mine()
                self.executor.fill_refineries()
            elif iteration % CHORES_EVERY_N_STEPS == CHORES_EVERY_N_STEPS // 2:
                self.executor.upkeep()
                self.executor.repair()

    async def _give_up(self) -> bool:
        """Leave a lost game with a ``gg``. True once we have left."""
        state = self._state
        word = self.surrender.update(
            float(self.time), state.supply_used, state.army_supply, state.enemy_army_supply_known,
            features(state, self.planner, self.enemy_race.name, self._main_distance)
            if self.surrender.win_rate is not None else None,
            workers=state.workers,
        )
        if word == "gg":
            print(f"SURRENDER: at {self.time_formatted}")
            await self.chat_send("gg")
        elif word == "leave":
            await self._leave_game()
        return word == "leave"

    async def _leave_game(self) -> None:
        """Leave, and still have a replay. python-sc2 asks for it once the game
        is over, which the game refuses to a player who has left."""
        client = self.client
        replay = None
        with tempfile.TemporaryDirectory() as folder:
            kept = Path(folder) / "game.SC2Replay"
            try:
                await client.save_replay(str(kept))
                replay = kept.read_bytes()
            except (ProtocolError, OSError) as exc:
                print(f"SURRENDER: no replay ({exc})")
        left_at = time.time() - 1.0  # file times are coarser than the clock

        async def save_replay(path: str) -> None:
            target = Path(path)
            if target.exists() and target.stat().st_mtime >= left_at:
                return  # the winner's own game has saved the whole of it here
            if replay is not None:
                target.write_bytes(replay)

        client.save_replay = save_replay
        await client.leave()
        ask = client._execute

        async def execute(**request):
            if "quit" not in request:
                raise ConnectionAlreadyClosedError("We have given up.")
            return await ask(**request)

        # python-sc2 closes both games as soon as one player is done, and the
        # winner's still has its result to show and its replay to save. So wait
        # for that, and then ask nothing more of a game that is gone by now:
        # the error would hide the result.
        client._execute = execute
        await asyncio.sleep(LEAVE_SECONDS)

    async def _run_macro(self) -> None:
        self.executor.proxy_builders_wanted = self.planner.cfg.proxy_barracks
        self.executor.repairs = self.planner.cfg.repairs
        self.executor.crew_wanted = self.planner.cfg.repair_crew
        state = self.executor.snapshot()
        if self._winrate_model is not None:
            now_s = float(self.time)
            if now_s - self._winrate_ema_at >= 1.0:
                self._winrate_ema_at = now_s
                with self.guard("winrate"):
                    p = float(self._winrate_model.chance(
                        features(state, self.planner, self.enemy_race.name, self._main_distance)
                    ))
                    if self._winrate_ema is None:
                        self._winrate_ema = p
                    else:
                        step = max(-0.04, min(0.04, 0.15 * (p - self._winrate_ema)))
                        self._winrate_ema = max(0.0, min(1.0, self._winrate_ema + step))
                    self._winrate_history.append((now_s, self._winrate_ema))
                    cutoff = now_s - 30.0
                    while len(self._winrate_history) > 1 and self._winrate_history[1][0] <= cutoff:
                        self._winrate_history.pop(0)
            if self._winrate_ema is not None:
                state.winrate_ema = self._winrate_ema
                if self._winrate_history:
                    state.winrate_delta_30s = self._winrate_ema - self._winrate_history[0][1]
        self._state = state
        if self.battles is not None:
            self._note_score()
        if self.strategist is not None:
            with self.guard("strategy"):
                orders = self.strategist.orders(
                    state, self.planner, self.enemy_race.name, self._main_distance)
                if orders is not None:
                    self.planner.orders = orders
                    if orders.trick == "drop":
                        self.raider.start()
        intents = self.planner.plan(state)
        if self.tool_picker is not None:
            with self.guard("macro_tools"):
                intents = self.tool_picker.plan(
                    state, self.planner, self.enemy_race.name, self._main_distance, intents)
        self._stance = intents[-1]
        await self.executor.execute(intents, state)
        with self.guard("notes"):
            self._take_notes(state, intents)

    def _load_strategist(self) -> None:
        """With STRATEGY_MODEL set (or shipped models/strategy.onnx), a model
        takes the strategic decisions. STRATEGY_RECORD names a folder to keep
        them in, which also makes the model try things out, as training needs."""
        path = _resolve_model("STRATEGY_MODEL", "strategy.onnx")
        if not path:
            return
        strategist = Strategist(
            StrategyNet.load(path), explore=bool(os.environ.get("STRATEGY_RECORD")))
        if self.opening_name == "auto":
            opening = strategist.open(
                MacroState(), self.planner, self.enemy_race.name, self._main_distance)
            if opening != RULES:
                self.opening_name = opening
        self.strategist = strategist
        print(f"STRATEGY: model loaded, opening={self.opening_name}")

    def _save_decisions(self, result) -> None:
        folder = os.environ.get("STRATEGY_RECORD")
        if self.strategist is None or not folder or not self.strategist.rows:
            return
        won = {"Victory": 1.0, "Defeat": 0.0}.get(getattr(result, "name", ""), 0.5)
        os.makedirs(folder, exist_ok=True)
        self.strategist.save_game(
            os.path.join(folder, f"{time.time_ns()}_{os.getpid()}.npz"),
            won=won, race=self.enemy_race.name)

    def _load_tool_picker(self) -> None:
        path = _resolve_model("MACRO_TOOLS_MODEL", "macro_tools.onnx")
        folder = os.environ.get("MACRO_TOOLS_RECORD")
        explore = bool(os.environ.get("MACRO_TOOLS_EXPLORE"))
        no_advice = os.environ.get("MACRO_TOOLS_NO_ADVICE", "").strip().lower() in (
            "1", "true", "yes", "on",
        )
        if path or folder:
            net = MacroToolNet.load(path) if path else None
            self.tool_picker = ToolPicker(
                net, record=bool(folder), greedy=not explore, use_advice=not no_advice
            )
            mode = (
                "model loaded (autonomous no-advice)"
                if (path and no_advice)
                else ("model loaded" if path else "recording rules")
            )
            print(f"MACRO_TOOLS: {mode}")

    def _save_tool_picks(self, result) -> None:
        folder = os.environ.get("MACRO_TOOLS_RECORD")
        if self.tool_picker is None or not folder or not self.tool_picker.rows:
            return
        won = {"Victory": 1.0, "Defeat": 0.0}.get(getattr(result, "name", ""), 0.5)
        os.makedirs(folder, exist_ok=True)
        self.tool_picker.save_game(
            os.path.join(folder, f"{time.time_ns()}_{os.getpid()}.npz"),
            won=won, race=self.enemy_race.name)

    def _take_notes(self, state, intents) -> None:
        """What the end-of-game report prints; nothing here steers the game."""
        if state.enemy_opening is not self._read_opening:
            self._read_opening = state.enemy_opening
            self._reads.append(f"{state.enemy_opening.name}@{state.game_seconds:.0f}")
        if self._look_times and state.game_seconds >= self._look_times[0]:
            self._look_times.pop(0)
            self._reads.append(self.executor.look_summary())
        if state.game_seconds >= 60.0 * len(self._timeline):
            self._timeline.append(self._timeline_entry(state, intents))
        self._scans += intents.count(Intent.SCAN) + intents.count(Intent.SCAN_ARMY)

    # ------------------------------------------------------------------
    # micro
    # ------------------------------------------------------------------

    def _run_micro(self, state) -> None:
        with self.guard("raid"):
            self.raider.step()
        self._fight(state)
        # Last, so that it replaces whatever else a unit was told to do.
        self._dodge()

    def _dodge(self) -> None:
        """Everything that can walk out of a spell does. SCVs go back to work."""
        dangers = [
            (p.x, p.y, radius, flyers)
            for effect in self.state.effects
            if effect.id in SPELLS and not getattr(effect, "is_mine", False)
            for radius, flyers in (SPELLS[effect.id],)
            for p in effect.positions
        ]
        dangers += [
            (e.position.x, e.position.y, *PURIFICATION_NOVA)
            for e in self.enemy_units.of_type(UnitTypeId.DISRUPTORPHASED)
        ]
        dangers += [
            (e.position.x, e.position.y, *KD8_CHARGE)
            for e in self.enemy_units.of_type(UnitTypeId.KD8CHARGE)
        ]
        if not dangers:
            return
        for unit in self.units.of_type(DODGERS):
            near = [d[:3] for d in dangers if d[3] or not unit.is_flying]
            bounds = self._in_playable_area if unit.is_flying else self._walkable
            spot = escape((unit.position.x, unit.position.y), unit.radius, near, walkable=bounds)
            if spot is None:
                continue
            mining = unit.is_gathering or unit.is_returning
            unit.move(Point2(spot))
            self._marching.pop(unit.tag, None)
            if mining and unit.is_carrying_resource:
                unit.return_resource(queue=True)
            elif mining and self.mineral_field:
                unit.gather(self.mineral_field.closest_to(unit), queue=True)

    def _fight(self, state) -> None:
        """Micro for the units in a fight, marching orders for everyone else.

        Only Marines and Marauders within reach of an enemy go through the
        micro controller (scripted or RL -- the policy was trained on exactly
        that situation). The rest are moved by the rules in ``bot/tactics``.
        """
        self._crafting.clear()
        self._micro_units.clear()
        self._micro_support = 0.0
        army = self.units.of_type(ARMY_UNITS).ready
        if self.raider.active:
            army = army.tags_not_in(self.raider.marines)
        if self.executor is not None:
            self.executor.maintain_vision(self.lookout, self._expansions or ())
            vision_tags = self.executor.vision_tags()
            if vision_tags:
                army = army.tags_not_in(vision_tags)
        if not army:
            self._engagement_start = None
            self.squads.reset()
            self.regroup.reset()
            self.siege.reset()
            if state.medivacs:
                self._lead_medivacs(as_xy([]), np.zeros(0, dtype=bool))
            if state.vikings:
                self._lead_vikings(as_xy([]), np.zeros(0, dtype=bool))
            if state.ravens:
                self._lead_ravens(as_xy([]), np.zeros(0, dtype=bool))
            if state.liberators or state.battlecruisers or state.ghosts or state.widowmines:
                self._lead_specialists(as_xy([]), np.zeros(0, dtype=bool))
            return

        units = list(army)
        if state.bunkers or self._boarding:
            self._fill_bunkers(units)
            units = [u for u in units if u.tag not in self._boarding]
            if not units:
                return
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

        self._note_guns()

        in_battle = [u for u, f in zip(units, fighting) if f]
        fighters = [u for u in in_battle if u.type_id not in VEHICLES]
        vehicles = [u for u in in_battle if u.type_id in VEHICLES]
        if in_battle:
            enemies = [e for e, m in zip(threats, seen) if m]
            if self._engagement_start is None:
                self._engagement_start = float(self.time)
            guns = [e for e in enemies if e.type_id == UnitTypeId.SIEGETANKSIEGED]
            choice = self._battle_choice = battle.RULES
            if self.battles is not None:
                choice = self._choose_battle(units, in_battle, enemies, guns, state)
                self._battle_choice = choice
            storming = bool(guns) and stance is Intent.ATTACK
            hold = choice == battle.SET_UP or (
                choice == battle.RULES and storming and not self._assault(units, xy, guns)
            )
            if hold:
                held = self._hold_back([u for u in in_battle if u.type_id not in TANKS], units, guns)
                vehicles = [u for u in vehicles if u.tag not in held]
            elif choice == battle.FALL_BACK:
                for unit in in_battle:
                    if unit.type_id != UnitTypeId.SIEGETANKSIEGED:
                        self._march(unit, rally, attack=False)
                vehicles = []
            elif choice == battle.DIVE:
                self._dive(in_battle, enemies, state.stimpack_done)
                vehicles = []
            elif fighters and guns and (storming or choice == battle.CHARGE):
                self._storm(fighters, guns, state.stimpack_done)
            elif fighters and choice == battle.CHARGE:
                for unit in fighters:
                    target = min(enemies, key=lambda e: unit.distance_to(e))
                    self._march(unit, target.position, attack=True, arrived=0.0)
            elif fighters:
                self._micro_units.update(u.tag for u in fighters)
                non_neural_v = [v for v in vehicles if v.type_id != UnitTypeId.HELLION]
                self._micro_support = army_supply(non_neural_v) if non_neural_v else 0.0
                actions = self._decide(fighters, enemies, state, support=self._micro_support)
                self.dispatcher.dispatch(fighters, actions, enemies, rally_point=rally)
            for unit in in_battle:
                # Micro has replaced whatever marching order the unit had.
                self._marching.pop(unit.tag, None)
        else:
            self._engagement_start = None
            self._battle_choice = battle.RULES

        dug_in = self._dig_tanks(units, xy, threats, enemy_xy, at_home, rally)
        if vehicles:
            self._fight_with_vehicles(vehicles, dug_in, enemies)
        if dug_in:
            keep = np.fromiter((u.tag not in dug_in for u in units), dtype=bool, count=len(units))
            fighting = fighting | ~keep  # a dug-in Tank takes no marching orders
        self._look_out()
        self._march_army(units, xy, fighting, at_home, rally, state, dug_in)
        if state.medivacs:
            self._lead_medivacs(xy, fighting)
        if state.vikings:
            self._lead_vikings(xy, fighting)
        if state.ravens:
            self._lead_ravens(xy, fighting)
        if state.liberators or state.battlecruisers or state.ghosts or state.widowmines:
            self._lead_specialists(xy, fighting)

    def _lead_specialists(self, xy: np.ndarray, fighting: np.ndarray) -> None:
        """Core combat abilities for newly unlocked Terran tech-tree units:
        Liberator siege/unsiege, Battlecruiser Yamato + Tactical Jump rescue,
        Ghost EMP, and Widow Mine burrow/unburrow."""
        home = self._rally_point()
        dest = Point2(support_point(xy, fighting, (home.x, home.y)))
        threats = self._threats()
        ground_foes = [e for e in threats if not e.is_flying]
        for lib in self.units.of_type(UnitTypeId.LIBERATOR):
            if lib.orders and lib.orders[0].ability.exact_id == AbilityId.MORPH_LIBERATORAGMODE:
                continue
            near = [
                e for e in ground_foes
                if lib.distance_to(e) <= 8.5 and self.in_pathing_grid(e.position)
            ]
            if near:
                target = min(near, key=lambda e: lib.distance_to(e))
                lib(AbilityId.MORPH_LIBERATORAGMODE, target.position)
            else:
                self._march(lib, dest, attack=True, arrived=MEDIVAC_ARRIVED)
        for lib in self.units.of_type(UnitTypeId.LIBERATORAG):
            if lib.orders and lib.orders[0].ability.exact_id == AbilityId.MORPH_LIBERATORAAMODE:
                continue
            if not any(lib.distance_to(e) <= 12.0 for e in ground_foes):
                lib(AbilityId.MORPH_LIBERATORAAMODE)
        for bc in self.units.of_type(UnitTypeId.BATTLECRUISER):
            if bc.orders and bc.orders[0].ability.exact_id in (
                AbilityId.EFFECT_TACTICALJUMP, AbilityId.EFFECT_YAMATOGUN,
            ):
                continue
            if bc.health_percentage < 0.35:
                bc(AbilityId.EFFECT_TACTICALJUMP, home)
                self._march(bc, home, attack=False)
                continue
            near = [e for e in threats if bc.distance_to(e) <= 10.0]
            if near:
                big = max(near, key=lambda e: e.health + e.shield)
                if big.health + big.shield >= 120.0:
                    bc(AbilityId.EFFECT_YAMATOGUN, big)
                bc.attack(big)
            else:
                self._march(bc, dest, attack=True, arrived=MEDIVAC_ARRIVED)
        for ghost in self.units.of_type(UnitTypeId.GHOST):
            if ghost.orders and ghost.orders[0].ability.exact_id == AbilityId.EMP_EMP:
                continue
            near = [e for e in threats if ghost.distance_to(e) <= 10.0 and (e.shield > 30 or e.energy > 50)]
            if near and ghost.energy >= 75:
                ghost(AbilityId.EMP_EMP, near[0].position)
            else:
                self._march(ghost, dest, attack=True, arrived=MEDIVAC_ARRIVED)
        for mine in self.units.of_type(UnitTypeId.WIDOWMINE):
            if any(mine.distance_to(e) <= 7.0 for e in threats):
                mine(AbilityId.BURROWDOWN_WIDOWMINE)
            else:
                self._march(mine, dest, attack=False, arrived=MEDIVAC_ARRIVED)
        for mine in self.units.of_type(UnitTypeId.WIDOWMINEBURROWED):
            if not any(mine.distance_to(e) <= 12.0 for e in threats):
                mine(AbilityId.BURROWUP_WIDOWMINE)

    def _dig_tanks(self, units, xy, threats, enemy_xy, at_home, rally: Point2) -> set[int]:
        """Siege and unsiege. Returns the Tanks that take no other order now:
        those dug in and those changing over."""
        index = [i for i, u in enumerate(units) if u.type_id in TANKS]
        if not index:
            return set()
        tanks = [units[i] for i in index]
        ground = [i for i, e in enumerate(threats) if not e.is_flying]
        supply = np.array(
            [3.0 if threats[i].is_structure else army_supply([threats[i]]) for i in ground]
        )
        waiting = self._stance is not Intent.ATTACK
        holding = [
            waiting and bool(at_home[i]) and u.distance_to(rally) < TANK_POST_RADIUS
            for i, u in zip(index, tanks)
        ]
        sieged = [u.type_id == UnitTypeId.SIEGETANKSIEGED for u in tanks]
        orders = self.siege.update(
            [u.tag for u in tanks], xy[index], sieged, enemy_xy[ground], supply,
            holding, float(self.time),
        )
        busy = set()
        for unit, is_sieged, order in zip(tanks, sieged, orders):
            if order is Dig.IN:
                unit(AbilityId.SIEGEMODE_SIEGEMODE)
            elif order is Dig.OUT:
                unit(AbilityId.UNSIEGE_UNSIEGE)
            elif not is_sieged:
                continue
            busy.add(unit.tag)
            self._marching.pop(unit.tag, None)
        return busy

    def _note_guns(self) -> None:
        tanks = [e for e in self.enemy_units.of_type(TANKS) if not e.is_snapshot]
        dug_in = [e for e in tanks if e.type_id == UnitTypeId.SIEGETANKSIEGED]
        self.guns.update(
            [(e.tag, e.position.x, e.position.y) for e in dug_in],
            [e.tag for e in tanks if e.type_id == UnitTypeId.SIEGETANK],
            lambda x, y: self.is_visible(Point2((x, y))),
            float(self.time),
        )

    def _choose_battle(self, units, in_battle, enemies, guns, state) -> int:
        """What the battle model says of the fight going on."""
        now = float(self.time)
        centre = Point2(centre_and_spread(as_xy([(u.position.x, u.position.y) for u in in_battle]))[0])
        tanks = [
            u for u in units if u.type_id in TANKS and u.distance_to(centre) < ASSAULT_RADIUS
        ]
        halls = [t.position for t in self.townhalls] or [self.start_location]
        from_home = min(centre.distance_to(h) for h in halls)
        walking = [u for u in in_battle if u.type_id not in TANKS]
        closest = lambda ours, theirs: min(
            (a.distance_to(b) for a in ours for b in theirs), default=40.0)
        return self.battles.pick(battle.Battle(
            infantry=army_supply([u for u in walking if u.type_id not in VEHICLES]),
            vehicles=army_supply([u for u in walking if u.type_id in VEHICLES]),
            tanks=len(tanks),
            tanks_dug_in=sum(u.type_id == UnitTypeId.SIEGETANKSIEGED for u in tanks),
            health=float(np.mean([u.health_percentage for u in in_battle])),
            medivacs=self.units.of_type(UnitTypeId.MEDIVAC).closer_than(15.0, centre).amount,
            army=state.army_supply,
            enemy_ground=army_supply([e for e in enemies if not e.is_flying and not e.is_structure]),
            enemy_air=army_supply([e for e in enemies if e.is_flying]),
            enemy_buildings=sum(e.is_structure for e in enemies),
            enemy_known=state.enemy_army_supply_known,
            guns=len(guns),
            gun_distance=closest(walking, guns),
            tank_to_gun=closest(tanks, guns),
            enemy_distance=closest(in_battle, enemies),
            from_home=from_home,
            from_enemy_home=centre.distance_to(self.enemy_start_locations[0]),
            attacking=float(self._stance is Intent.ATTACK),
            stim=float(state.stimpack_done),
            shield=float(state.combat_shield_done),
            weapons=max(state.infantry_weapons_level, state.vehicle_weapons_level),
            supply_used=state.supply_used,
            seconds=now,
            battle_seconds=now - (self._engagement_start or now),
            flyers=army_supply(big_flyers(enemies)),
            flyer_distance=closest(walking, big_flyers(enemies)),
            vikings=self.units.of_type(UnitTypeId.VIKINGFIGHTER).closer_than(20.0, centre).amount,
        ), at_home=from_home < HOME_RADIUS, now=now)

    def _load_battle_model(self) -> None:
        """With BATTLE_MODEL set (or shipped models/battle.onnx), a model chooses
        how to take a battle. With BATTLE_RECORD set the choices are kept in that
        folder and partly made at random (without a model, all of them)."""
        path, folder = _resolve_model("BATTLE_MODEL", "battle.onnx"), os.environ.get("BATTLE_RECORD")
        if path or folder:
            net = battle.BattleNet.load(path) if path else None
            self.battles = battle.BattleChoice(net, explore=bool(folder))
            print(f"BATTLE: {'model loaded' if path else 'trying things out'}")

    def _save_battles(self, result) -> None:
        folder = os.environ.get("BATTLE_RECORD")
        if self.battles is None or not folder or not self.battles.rows:
            return
        won = {"Victory": 1.0, "Defeat": 0.0}.get(getattr(result, "name", ""), 0.5)
        os.makedirs(folder, exist_ok=True)
        self.battles.save_game(
            os.path.join(folder, f"{time.time_ns()}_{os.getpid()}.npz"), won=won)

    def _note_score(self) -> None:
        s = self.state.score
        self.battles.note_score(
            float(self.time), s.killed_value_units + s.killed_value_structures,
            sum(getattr(s, f"lost_{money}_{what}") for money in ("minerals", "vespene")
                for what in ("army", "economy", "technology")),
        )

    def _dive(self, units, enemies, can_stim: bool) -> None:
        """Marines go for the big flyers themselves, whatever is in between."""
        flyers = big_flyers(enemies)
        marines = [u for u in units if u.type_id == UnitTypeId.MARINE]
        if flyers and marines:
            self._storm(marines, flyers, can_stim)
        for unit in units:
            if unit.type_id not in (UnitTypeId.MARINE, UnitTypeId.SIEGETANKSIEGED):
                target = min(enemies, key=lambda e: unit.distance_to(e))
                self._march(unit, target.position, attack=True, arrived=0.0)

    def _assault(self, units, xy, guns) -> bool:
        """May the army run at these dug-in Tanks now?"""
        if not self.planner.cfg.siege_first:
            return True
        near = [
            i for i, u in enumerate(units)
            if u.type_id in TANKS and min(u.distance_to(g) for g in guns) < ASSAULT_RADIUS
        ]
        return self.assault.go(
            as_xy([(g.position.x, g.position.y) for g in guns]), xy[near],
            np.array([units[i].type_id == UnitTypeId.SIEGETANKSIEGED for i in near], dtype=bool),
            float(self.time),
        )

    def _hold_back(self, waiting, units, guns) -> set[int]:
        """Everyone but our Tanks stays among them, out of reach of ``guns``."""
        tanks = [u for u in units if u.type_id in TANKS]
        for unit in waiting:
            tank = min(tanks, key=lambda t: unit.distance_to(t))
            exposed = min((unit.distance_to(g) for g in guns), default=GUN_REACH) < GUN_REACH
            self._march(unit, tank.position, attack=not exposed, arrived=TANK_ESCORT)
        return {u.tag for u in waiting}

    def _storm(self, units, guns, can_stim: bool) -> None:
        """Infantry against dug-in Siege Tanks runs in under them.

        The policy keeps its distance, as it learned to against infantry. Under
        Tanks that outrange it by eight that is the worst place to be: a Tank
        cannot shoot what stands next to it, and hits its own side trying.
        Each unit goes for a Tank itself; attack-moving at them stops at the
        first Marine in front and lost more (docs/reports/macro.md).
        """
        for unit in units:
            gun = min(guns, key=lambda g: unit.distance_to(g))
            fresh = (
                can_stim and unit.health > STORM_STIM_HEALTH
                and not unit.has_buff(BuffId.STIMPACK)
                and not unit.has_buff(BuffId.STIMPACKMARAUDER)
            )
            if fresh:
                unit(STIM_ABILITIES[unit.type_id.name])
            unit.attack(gun, queue=fresh)

    def _fight_with_vehicles(self, vehicles, dug_in: set[int], enemies) -> None:
        """Use the unified 122-dim ONNX micro policy for Hellions/Hellbats/Thors
        when available; fall back to ``craft.py`` for older 112-dim policies.
        Dug-in Tanks are left alone (they fire by themselves)."""
        free = [u for u in vehicles if u.tag not in dug_in]
        if not free:
            return
        if (
            self.policy is not None
            and getattr(self.policy, "obs_dim", 0) >= 122
            and self._state is not None
            and enemies
        ):
            # Only route proven kiting vehicles (Hellions) to the Mech/Air ONNX expert.
            # Hellbats (range 2 cone) and Thors (long attack windup) perform better on
            # clean attack-move (see craft.PROVEN) without 4-frame order cancellation.
            neural_types = {UnitTypeId.HELLION}
            neural = [u for u in free if u.type_id in neural_types]
            if neural:
                ground_enemies = [e for e in enemies if not getattr(e, "is_flying", False)]
                if ground_enemies:
                    actions = self._decide(neural, ground_enemies, self._state, support=0.0)
                    self.dispatcher.dispatch(neural, actions, ground_enemies, rally_point=self._rally_point())
                    self._micro_units.update(u.tag for u in neural)
                    free = [u for u in free if u.type_id not in neural_types]
        for unit in free:
            own_way = unit.name.upper() in self.crafts
            if not own_way or not self._work_craft(unit, enemies):
                target = min(enemies, key=lambda e: unit.distance_to(e))
                self._march(unit, target.position, attack=True, arrived=0.0)
            if own_way:
                self._crafting.add(unit.tag)

    def _work_craft(self, unit, enemies, prey=None) -> bool:
        """The next move of one unit, see ``craft``. False if it has none."""
        order = craft.order(
            unit, enemies, self._walkable, prey, self.fight_frames,
            in_bounds=self._in_playable_area,
        )
        if order.target is not None:
            if not (getattr(unit, "is_attacking", False) and unit.order_target == order.target.tag):
                unit.attack(order.target)
        elif order.spot is not None:
            spot, going = Point2(order.spot), unit.order_target
            if not (unit.is_moving and isinstance(going, Point2) and going.distance_to(spot) < SAME_SPOT):
                unit.move(spot)
        else:
            return False
        self._marching.pop(unit.tag, None)
        return True

    def _in_playable_area(self, x: float, y: float) -> bool:
        area = self.game_info.playable_area
        return area.x < x < area.x + area.width and area.y < y < area.y + area.height

    def _walkable(self, x: float, y: float) -> bool:
        return self._in_playable_area(x, y) and self.in_pathing_grid(Point2((x, y)))

    def _keep_fighting(self, state) -> None:
        """Between two micro steps: the model is asked again for whoever it led."""
        units = list(self.units.tags_in(self._micro_units)) if self._micro_units else []
        threats = self._threats() if units else []
        if not threats:
            return
        in_fight, seen = engaged_masks(
            as_xy([(u.position.x, u.position.y) for u in units]),
            as_xy([(e.position.x, e.position.y) for e in threats]),
        )
        units = [u for u, near in zip(units, in_fight) if near]
        if not units:
            return
        enemies = [e for e, near in zip(threats, seen) if near]
        rally = self._rally_point()
        hellions = [u for u in units if getattr(u, "type_id", None) == UnitTypeId.HELLION]
        bio = [u for u in units if getattr(u, "type_id", None) != UnitTypeId.HELLION]
        if bio:
            actions = self._decide(bio, enemies, state, support=self._micro_support)
            self.dispatcher.dispatch(bio, actions, enemies, rally_point=rally)
        if hellions:
            ground_enemies = [e for e in enemies if not getattr(e, "is_flying", False)]
            if ground_enemies:
                actions = self._decide(hellions, ground_enemies, state, support=0.0)
                self.dispatcher.dispatch(hellions, actions, ground_enemies, rally_point=rally)

    def _keep_crafting(self) -> None:
        """Between two micro steps: whoever was in a fight goes on with it."""
        units = self.units.tags_in(self._crafting) if self._crafting else []
        if not units:
            return
        threats = self._threats()
        for unit in units:
            near = [e for e in threats if unit.distance_to(e) < CRAFT_SIGHT]
            if near:
                prey = [e for e in near if e.name.upper() in VIKING_PREY] if unit.is_flying else None
                self._work_craft(unit, near, prey)

    def _lead_medivacs(self, xy: np.ndarray, fighting: np.ndarray) -> None:
        """Keep the Medivacs with the infantry, and rescue critically wounded
        Siege Tanks / Marauders out of fire before dropping them safely behind."""
        medivacs = self.units.of_type(UnitTypeId.MEDIVAC).tags_not_in(self.raider.ships)
        if not medivacs:
            return
        home = self._rally_point()
        dest = Point2(support_point(xy, fighting, (home.x, home.y)))
        in_fight = bool(fighting.any())
        threats = [
            e for e in self.enemy_units
            if not e.is_snapshot and e.can_be_attacked and not e.is_structure
        ] if (in_fight or any(m.has_cargo for m in medivacs)) else []
        patients = []
        if in_fight:
            for u in self.units.of_type({UnitTypeId.SIEGETANK, UnitTypeId.MARAUDER}):
                cap = 0.38 if u.type_id == UnitTypeId.SIEGETANK else 0.32
                if u.health_percentage < cap:
                    patients.append(u)
            patients.sort(key=lambda u: (0 if u.type_id == UnitTypeId.SIEGETANK else 1, u.health_percentage))
        claimed: set[int] = set()
        for medivac in medivacs:
            if medivac.has_cargo:
                near_foe = any(medivac.distance_to(e) < 9.0 for e in threats)
                if (not near_foe or medivac.distance_to(home) < 12.0) and self.in_pathing_grid(medivac.position):
                    medivac(AbilityId.UNLOADALLAT_MEDIVAC, medivac.position)
                    self._marching.pop(medivac.tag, None)
                else:
                    self._march(medivac, home, attack=False, arrived=0.0)
                continue
            if medivac.health_percentage < MEDIVAC_RETREAT_HEALTH:
                self._march(medivac, home, attack=False)
                continue
            if patients and medivac.health_percentage >= 0.45 and medivac.cargo_left >= 2:
                pick = None
                for p in patients:
                    if p.tag in claimed:
                        continue
                    need = 4 if p.type_id == UnitTypeId.SIEGETANK else 2
                    if medivac.cargo_left >= need and medivac.distance_to(p) < 6.5:
                        pick = p
                        break
                if pick is not None:
                    claimed.add(pick.tag)
                    medivac(AbilityId.LOAD_MEDIVAC, pick)
                    self._marching.pop(medivac.tag, None)
                    continue
            self._march(medivac, dest, attack=True, arrived=MEDIVAC_ARRIVED)

    def _lead_vikings(self, xy: np.ndarray, fighting: np.ndarray) -> None:
        """Vikings fly with the infantry, which covers them from the ground, and
        shoot the big targets they were built for."""
        home = self._rally_point()
        dest = Point2(support_point(xy, fighting, (home.x, home.y)))
        prey = [e for e in self.enemy_units if e.name.upper() in VIKING_PREY and e.is_visible and e.can_be_attacked]
        flying_structs = [s for s in self.enemy_structures if s.is_flying and s.can_be_attacked]
        threats = self._threats() if prey else []
        use_neural_vikings = (
            self.policy is not None
            and getattr(self.policy, "obs_dim", 0) >= 122
            and self._state is not None
        )
        neural_vikings = []
        for viking in self.units.of_type(UnitTypeId.VIKINGFIGHTER):
            target = min(prey, key=lambda e: viking.distance_to(e), default=None)
            spared = self._battle_choice == battle.SPARE_VIKINGS
            if spared or viking.health_percentage < MEDIVAC_RETREAT_HEALTH:
                self._march(viking, home, attack=False)
            elif target is not None and viking.distance_to(target) < VIKING_REACH:
                if use_neural_vikings:
                    neural_vikings.append(viking)
                else:
                    near = [e for e in threats if viking.distance_to(e) < CRAFT_SIGHT]
                    own_way = "VIKINGFIGHTER" in self.crafts
                    if not own_way or not self._work_craft(viking, near, prey):
                        viking.attack(target)
                        self._marching.pop(viking.tag, None)
                    if own_way:
                        self._crafting.add(viking.tag)
            elif flying_structs and not prey:
                floater = min(flying_structs, key=lambda s: viking.distance_to(s))
                viking.attack(floater)
                self._marching.pop(viking.tag, None)
            else:
                self._march(viking, dest, attack=True, arrived=MEDIVAC_ARRIVED)
        if neural_vikings and prey:
            # Only feed Vikings enemies that are either prey (air/Colossus) or
            # can actually shoot air (Stalkers, Hydras, Marines, Queens, etc.) —
            # never ground-only Zerglings/Broodlings/Roaches that cannot hit air.
            prey_tags = {e.tag for e in prey}
            air_relevant = [
                e for e in threats
                if (e.tag in prey_tags or getattr(e, "can_attack_air", False))
                and any(v.distance_to(e) < CRAFT_SIGHT for v in neural_vikings)
            ] or prey
            actions = self._decide(neural_vikings, air_relevant, self._state, support=0.0)
            self.dispatcher.dispatch(neural_vikings, actions, prey, rally_point=home)
            for v in neural_vikings:
                self._marching.pop(v.tag, None)

    def _lead_ravens(self, xy: np.ndarray, fighting: np.ndarray) -> None:
        """Ravens stay over the army, where they see what is hidden, and cast."""
        home = self._rally_point()
        dest = Point2(support_point(xy, fighting, (home.x, home.y)))
        foes = [
            Foe(e.tag, e.name.upper(), e.position.x, e.position.y, army_supply([e]))
            for e in self.enemy_units if e.is_visible and not e.is_structure and not e.is_hallucination
        ]
        now = float(self.time)
        self._missiles = [m for m in self._missiles if now - m[1] < MISSILE_LASTS]
        taken = set()
        for raven in self.units.of_type(UnitTypeId.RAVEN):
            if raven.orders and raven.orders[0].ability.exact_id in RAVEN_SPELLS.values():
                continue
            if raven.health_percentage < MEDIVAC_RETREAT_HEALTH:
                self._march(raven, home, attack=False)
                continue
            spell = choose_spell(tuple(raven.position), raven.energy, foes, taken, [m[0] for m in self._missiles])
            if spell is None:
                self._march(raven, dest, attack=False, arrived=MEDIVAC_ARRIVED)
                continue
            target = self.enemy_units.by_tag(spell.target)
            raven(RAVEN_SPELLS[spell.name], target)
            if spell.name == "missile":
                self._missiles.append((tuple(target.position), now))
            self._marching.pop(raven.tag, None)
            taken.add(spell.target)

    def _fill_bunkers(self, units: list) -> None:
        """Send the nearest Marines into any Bunker with room.

        They stay there for the rest of the game: four Marines behind 400 hit
        points are the garrison that holds the front base while the army is
        away. Units on their way in are kept out of micro and marching orders,
        which would otherwise cancel the order to board.
        """
        now = float(self.time)
        for tag in [t for t, (_, until) in self._boarding.items() if now > until]:
            del self._boarding[tag]
        marines = None
        for bunker in self.structures(UnitTypeId.BUNKER).ready:
            coming = sum(1 for b, _ in self._boarding.values() if b == bunker.tag)
            room = bunker.cargo_left - coming
            if room <= 0:
                continue
            if marines is None:
                marines = [
                    u for u in units
                    if u.type_id == UnitTypeId.MARINE and u.tag not in self._boarding
                ]
            marines.sort(key=lambda u: u.distance_to(bunker))
            sent = 0
            for marine in marines[:room]:
                if marine.distance_to(bunker) > BUNKER_REACH:
                    break
                marine.smart(bunker)
                self._boarding[marine.tag] = (bunker.tag, now + BUNKER_BOARDING_SECONDS)
                sent += 1
            marines = marines[sent:]

    def _march_army(
        self, units, xy, fighting, at_home, rally: Point2, state, dug_in=frozenset()
    ) -> None:
        stance = self._stance
        self.squads.whole_convoys = self.planner.cfg.whole_convoys
        roles, _ = self.squads.update(
            [u.tag for u in units], xy, attacking=stance is Intent.ATTACK
        )
        threat = self.executor.threat_position if self.executor else None

        if stance is not Intent.ATTACK:
            self.regroup.reset()
            if stance is Intent.RALLY and (state is None or state.enemy_army_supply_known >= 15.0):
                self._broke_in = False  # thrown out by a real army: the next attack is a new one
            for i, unit in enumerate(units):
                if fighting[i]:
                    continue
                if stance is Intent.DEFEND:
                    post = (
                        self.planner.cfg.keep_posts and unit.type_id in TANKS
                        and self.executor.threat_flies
                    )
                    self._march(unit, rally if post else threat or rally, attack=True)
                else:
                    # Attack-move around home, but a plain move for a unit
                    # running back from a lost attack: attack-moving away from
                    # an enemy just turns it round to shoot.
                    self._march(unit, rally, attack=bool(at_home[i]))
            return

        guard: set[int] = set()
        cfg = self.planner.cfg
        if (
            cfg.recall_share
            and threat is not None
            and state.base_threat_supply >= cfg.recall_threat_supply
        ):
            guard = home_guard(
                [u.tag for u in units], xy, np.array([army_supply([u]) for u in units]),
                ~fighting, tuple(threat), state.base_threat_supply,
            )
            if self.squads.main <= guard:
                guard = set()  # somebody has to stay at the front
            self.squads.main -= guard  # they come back with the next convoy
        main = np.fromiter(
            (r is Role.MAIN and u.tag not in guard for r, u in zip(roles, units)),
            dtype=bool, count=len(units),
        )
        sweeping = self._sweep(units, xy, main, state)
        main &= np.fromiter((u.tag not in sweeping for u in units), dtype=bool, count=len(units))
        centre, spread = centre_and_spread(xy[main] if main.any() else xy)
        centre_point = Point2(centre)
        enemy_start = self.enemy_start_locations[0]
        if centre_point.distance_to(enemy_start) < ENEMY_MAIN_RADIUS or any(
            u.distance_to(enemy_start) < ENEMY_MAIN_RADIUS for u, m in zip(units, main) if m
        ):
            self._broke_in = True
        main_fighting = fighting & main
        if dug_in:
            # A Tank that is only packing up is not a battle to close on.
            main_fighting &= np.fromiter(
                (u.tag not in dug_in for u in units), dtype=bool, count=len(units)
            )
        mop_up = unopposed(state.army_supply, state.enemy_army_supply_known, self._broke_in)
        if main_fighting.any():
            # Part of the main body is in a fight: the rest closes on it
            # rather than walking past towards the objective.
            self.regroup.reset()
            battle, _ = centre_and_spread(xy[main_fighting])
            main_goal = Point2(battle)
        elif mop_up:
            self.regroup.reset()
            main_goal = self._attack_target(centre)
        elif self.regroup.update(spread, float(self.time)):
            main_goal = centre_point
        else:
            main_goal = self._attack_target(centre)

        escort_goal = main_goal
        if self.planner.cfg.tank_pace and not main_fighting.any() and not mop_up:
            tanks = np.fromiter((u.type_id in TANKS for u in units), dtype=bool, count=len(units))
            if (tanks & main).sum() >= TANKS_TO_WAIT_FOR:
                spot = Point2(ahead_of_tanks(xy[tanks & main], tuple(main_goal)))
                if self.in_pathing_grid(spot):
                    escort_goal = spot

        for i, unit in enumerate(units):
            if fighting[i]:
                continue
            role = roles[i]
            if unit.tag in guard:
                self._march(unit, threat, attack=True)
            elif unit.tag in sweeping:
                self._march(unit, Point2(sweeping[unit.tag]), attack=True)
            elif role is Role.MAIN:
                goal = main_goal if unit.type_id in TANKS else escort_goal
                self._march(unit, goal, attack=True)
            elif threat is not None:
                # A raid too small to recall the army for: reinforcements
                # that have not left yet deal with it.
                self._march(unit, threat, attack=True)
            elif role is Role.CONVOY:
                self._march(unit, centre_point, attack=True)
            else:
                self._march(unit, rally, attack=True)

    def _sweep(self, units, xy, main, state=None) -> dict[int, tuple[float, float]]:
        """Units to send looking for remaining enemy buildings, and where to.

        Activates both when no enemy structures are visible AND early during
        overwhelming ``unopposed()`` mop-up so multi-prong squads wipe hidden
        or secondary enemy expansions in parallel instead of slow 1-by-1 cleanup.
        """
        start = self.enemy_start_locations[0]
        looked = self.lookout.seen((start.x, start.y)) > 0.0
        mop_up = state is not None and unopposed(
            state.army_supply, state.enemy_army_supply_known, self._broke_in
        )
        if (self.enemy_structures and not mop_up) or not looked or self._expansions is None:
            self.sweep.reset()
            return {}
        quick = {
            u.tag: (float(xy[i][0]), float(xy[i][1]))
            for i, u in enumerate(units)
            if (main[i] or u.tag in self.sweep) and u.type_id in SWEEPERS
        }
        extra = [
            (s.position.x, s.position.y)
            for s in self.enemy_structures
            if s.type_id in {
                UnitTypeId.COMMANDCENTER, UnitTypeId.ORBITALCOMMAND, UnitTypeId.PLANETARYFORTRESS,
                UnitTypeId.NEXUS, UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
            }
        ] if mop_up else ()
        sweep_quota = (
            max(int(main.sum()) // 2, 1)
            if (mop_up and state.army_supply >= 80.0 and state.enemy_army_supply_known <= 6.0)
            else int(main.sum()) // 4
        )
        return self.sweep.targets(
            quick, sweep_quota, (start.x, start.y), self._expansions, float(self.time),
            taken=() if self.hunt.goal is None else (self.hunt.goal,),
            extra_targets=extra,
            max_size=sweep_quota if mop_up else None,
        )

    def _look_out(self) -> None:
        """Note which places a base could stand are in sight right now."""
        if self._expansions is None:
            return
        start = self.enemy_start_locations[0]
        self.lookout.update(
            search_spots((start.x, start.y), self._expansions),
            lambda x, y: self.is_visible(Point2((x, y))),
            float(self.time),
        )

    def _march(
        self, unit, dest: Point2, *, attack: bool, arrived: float = MARCH_ARRIVED
    ) -> None:
        """Order ``unit`` to ``dest`` unless it is already on its way there."""
        now = float(self.time)
        if unit.is_idle:
            if unit.distance_to(dest) < arrived:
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

    def _decide(self, army, enemies, state, support: float = 0.0) -> list[int]:
        can_stim = state.stimpack_done
        if self.micro_mode != "rl" or self.policy is None:
            return self.scripted_micro.act_group(
                list(army), list(army), list(enemies), can_stim=can_stim
            )

        units = list(army)
        foes = list(enemies)
        # Observation and mask are built by the functions the trainer uses, and
        # the strength feature describes the two sides of *this* fight -- which
        # is what the policy saw in training -- not the whole army against
        # everything visible on the map.
        obs = encode_group(
            units,
            units,
            foes,
            own_supply=army_supply(units) + support,
            enemy_supply=army_supply(foes),
            engagement_seconds=float(self.time) - (self._engagement_start or float(self.time)),
        )
        masks = group_masks(units, can_stim=can_stim)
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
            return self.scripted_micro.act_group(units, units, foes, can_stim=can_stim)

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
        if self._stance is not Intent.RALLY:
            # Gathering means not strong enough yet for a building that shoots.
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
        home = [t.position for t in self.townhalls]
        if self._proxying():
            home.append(self.executor.proxy_site)
        halls = as_xy([(p.x, p.y) for p in home])
        delta = xy[:, None, :] - halls[None, :, :]
        return np.hypot(delta[..., 0], delta[..., 1]).min(axis=1) < HOME_RADIUS

    def _attack_target(self, army_centre: tuple[float, float]) -> Point2:
        """Nearest known enemy building (preferring townhalls/production over stray
        pylons/depots); once none is left, tour the bases."""
        if self._expansions is None:
            self._expansions = [(p.x, p.y) for p in self.expansion_locations_list]
        start = self.enemy_start_locations[0]
        reachable = [
            s for s in self.enemy_structures
            if not (getattr(s, "is_flying", False) and not self.in_pathing_grid(s.position))
        ] or list(self.enemy_structures)
        structures = [(s.position.x, s.position.y) for s in reachable]
        priority = [
            (s.position.x, s.position.y)
            for s in reachable
            if s.type_id in {
                UnitTypeId.COMMANDCENTER, UnitTypeId.ORBITALCOMMAND, UnitTypeId.PLANETARYFORTRESS,
                UnitTypeId.NEXUS, UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
                UnitTypeId.BARRACKS, UnitTypeId.FACTORY, UnitTypeId.STARPORT,
                UnitTypeId.GATEWAY, UnitTypeId.WARPGATE, UnitTypeId.ROBOTICSFACILITY, UnitTypeId.STARGATE,
            }
        ]
        return Point2(
            self.hunt.target(
                army_centre, structures, (start.x, start.y), self._expansions, float(self.time),
                self.guns.spots, priority_structures=priority,
            )
        )

    def _proxying(self) -> bool:
        """Is the army being made near the enemy, and so gathers there?"""
        return bool(
            self.planner.cfg.proxy_barracks and self.executor and self.executor.proxy_site
        )

    def _rally_point(self) -> Point2:
        """In front of our base nearest the enemy, so the army gathers where
        an attack will arrive rather than on top of the main townhall."""
        if self._proxying():
            return self.executor.proxy_site
        if not self.townhalls:
            return self.game_info.map_center
        enemy = self.enemy_start_locations[0]
        halls = self.townhalls.ready or self.townhalls
        front = min(halls, key=lambda t: (t.position.distance_to(enemy), t.tag))
        wanted = front.position.towards(self.game_info.map_center, 8)
        near_res = getattr(self, "resources", None)
        near_res = near_res.closer_than(10.0, front) if near_res is not None else []
        if near_res and wanted.distance_to(near_res.center) < 6.5:
            wanted = front.position.towards(near_res.center, -8)
        guns = self.executor.guns if self.executor is not None else []
        return Point2(clear_spot(tuple(wanted), tuple(front.position), guns)) if guns else wanted

    async def on_unit_destroyed(self, unit_tag: int) -> None:
        self._marching.pop(unit_tag, None)
        self._boarding.pop(unit_tag, None)
        self.siege.forget(unit_tag)
        if self.executor is not None:
            self.executor.forget_enemy(unit_tag)

    # ------------------------------------------------------------------

    def _timeline_entry(self, state, intents) -> str:
        """One line of the per-minute summary printed at the end of the game:
        workers/bases/army supply/known enemy army, the stance, and flags for a
        rush alert (R), cloaked enemies seen (C), enemies at home (!) and SCVs
        fighting (m<count>)."""
        militia = intents.count(Intent.MILITIA)
        flags = (
            ("R" if self.planner.rush_active else "")
            + ("C" if state.cloak_tech_seen else "")
            + ("!" if state.enemy_in_our_base else "")
            + (f"m{militia}" if militia else "")
        )
        return (
            f"{int(state.game_seconds // 60)}:{state.workers}w/{state.bases}b/"
            f"{state.army_supply:.0f}a/{state.enemy_army_supply_known:.0f}e/"
            f"{self._stance.name[0]}{flags}"
        )

    async def on_end(self, result) -> None:
        with self.guard("strategy"):
            self._save_decisions(result)
        with self.guard("battle"):
            self._save_battles(result)
        with self.guard("macro_tools"):
            self._save_tool_picks(result)
        orders = self.dispatcher.orders_issued if self.dispatcher else 0
        skipped = self.dispatcher.orders_skipped if self.dispatcher else 0
        print(
            f"Result: {result} | micro={self.micro_mode} "
            f"orders={orders} skipped={skipped} time={self.time_formatted}"
        )
        print(
            f"TIMELINE scans={self._scans}"
            f" bunkers={len(self.structures(UnitTypeId.BUNKER))}"
            f" turrets={len(self.structures(UnitTypeId.MISSILETURRET))}"
            f" medivacs={len(self.units(UnitTypeId.MEDIVAC))}"
            f" opening={self.opening_name} enemy={','.join(self._reads) or 'UNKNOWN'} "
            + " ".join(self._timeline)
        )
        if self.guard.failures:
            print(f"GUARD: {self.guard.summary()}")

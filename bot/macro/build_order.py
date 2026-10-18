"""Macro decision layer: what to build next, and when to attack.

Architecture note
-----------------
This module is pure. It takes a snapshot of the game as a plain dataclass and
returns an ordered list of intents; it issues no orders and imports no ``sc2``.
``bot/macro/executor.py`` is the only place that touches the game API.

The split exists because macro is where a scripted bot wins or loses on the
ladder, and it is the part we most need to iterate on -- but a full game takes
minutes and needs a StarCraft II install we do not have locally. Keeping the
decisions pure means the build order can be tested in milliseconds against
hand-written game states, and only the (thin, mechanical) translation layer
needs a real game to exercise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class Intent(Enum):
    """One macro decision. Ordered by the executor, not by this enum."""

    TRAIN_WORKER = auto()
    BUILD_SUPPLY = auto()
    BUILD_BARRACKS = auto()
    BUILD_REFINERY = auto()
    BUILD_FACTORY = auto()
    EXPAND = auto()
    UPGRADE_ORBITAL = auto()
    BUILD_TECHLAB = auto()
    RESEARCH_STIMPACK = auto()
    RESEARCH_COMBAT_SHIELD = auto()
    TRAIN_MARINE = auto()
    TRAIN_MARAUDER = auto()
    ATTACK = auto()
    DEFEND = auto()
    RALLY = auto()
    SCOUT = auto()


@dataclass
class MacroState:
    """Everything the planner needs. Populated from the game by the executor."""

    minerals: int = 0
    vespene: int = 0
    supply_used: int = 0
    supply_cap: int = 0
    supply_left: int = 0

    workers: int = 0
    ideal_workers: int = 0
    bases: int = 0
    barracks: int = 0
    barracks_pending: int = 0
    refineries: int = 0
    factories: int = 0
    techlabs: int = 0
    supply_depots_pending: int = 0
    bases_pending: int = 0

    army_supply: float = 0.0
    enemy_army_supply_seen: float = 0.0
    marines: int = 0
    marauders: int = 0

    has_orbital: bool = False
    stimpack_done: bool = False
    stimpack_pending: bool = False
    combat_shield_done: bool = False
    combat_shield_pending: bool = False

    enemy_in_our_base: bool = False
    enemy_base_known: bool = False
    game_seconds: float = 0.0

    # Costs are supplied rather than hardcoded so the planner needs no unit
    # database, and so tests can construct a state without looking anything up.
    prices: dict = field(default_factory=lambda: dict(DEFAULT_PRICES))


DEFAULT_PRICES: dict[str, tuple[int, int]] = {
    "SCV": (50, 0),
    "SUPPLYDEPOT": (100, 0),
    "BARRACKS": (150, 0),
    "REFINERY": (75, 0),
    "FACTORY": (150, 100),
    "COMMANDCENTER": (400, 0),
    "ORBITALCOMMAND": (150, 0),
    "TECHLAB": (50, 25),
    "STIMPACK": (100, 100),
    "COMBATSHIELD": (100, 100),
    "MARINE": (50, 0),
    "MARAUDER": (100, 25),
}


@dataclass
class MacroConfig:
    """Tunables for the build. Defaults describe a straightforward
    three-barracks Marine/Marauder push off two bases -- deliberately simple,
    because a build we can reason about beats a clever one we cannot debug."""

    max_workers: int = 44
    workers_per_base: int = 22
    target_barracks: int = 3
    barracks_per_base: int = 3
    expand_at_supply: int = 19
    max_bases: int = 3

    supply_buffer: int = 4
    """Start a Depot when fewer than this many supply slots remain."""

    max_supply_pending: int = 2
    """Cap concurrent Depots so we do not spend the whole bank on supply."""

    attack_army_supply: float = 22.0
    """Push once the army is at least this large."""

    retreat_army_supply: float = 8.0
    """Below this, stop attacking and regroup."""

    marauder_ratio: float = 0.34
    """Fraction of the army that should be Marauders, when gas allows."""

    scout_at_seconds: float = 60.0


class MacroPlanner:
    """Turns a ``MacroState`` into an ordered list of ``Intent``.

    Order is priority: the executor attempts each in turn and stops when it runs
    out of resources. Supply before production, production before upgrades, and
    workers early -- the classic ordering, chosen because worker count compounds
    while a marginal extra Marine does not.
    """

    def __init__(self, config: MacroConfig | None = None):
        self.cfg = config or MacroConfig()

    # ------------------------------------------------------------------

    def plan(self, s: MacroState) -> list[Intent]:
        intents: list[Intent] = []

        # Supply first and unconditionally. Being supply-blocked stalls every
        # other decision, and the cost of an extra Depot is trivial next to the
        # cost of idle production.
        if self._needs_supply(s):
            intents.append(Intent.BUILD_SUPPLY)

        if self._needs_workers(s):
            intents.append(Intent.TRAIN_WORKER)

        if s.enemy_in_our_base:
            # Defence pre-empts the rest of the plan; buildings are worthless if
            # the base dies. Production continues below.
            intents.append(Intent.DEFEND)

        if self._needs_barracks(s):
            intents.append(Intent.BUILD_BARRACKS)

        if self._needs_refinery(s):
            intents.append(Intent.BUILD_REFINERY)

        if self._should_expand(s):
            intents.append(Intent.EXPAND)

        if not s.has_orbital and s.barracks >= 1:
            intents.append(Intent.UPGRADE_ORBITAL)

        if s.barracks >= 2 and s.techlabs < 1:
            intents.append(Intent.BUILD_TECHLAB)

        if s.techlabs >= 1:
            if not s.combat_shield_done and not s.combat_shield_pending:
                intents.append(Intent.RESEARCH_COMBAT_SHIELD)
            if not s.stimpack_done and not s.stimpack_pending:
                intents.append(Intent.RESEARCH_STIMPACK)

        intents.extend(self._army_intents(s))

        if not s.enemy_base_known and s.game_seconds >= self.cfg.scout_at_seconds:
            intents.append(Intent.SCOUT)

        intents.append(self._stance(s))
        return intents

    # ------------------------------------------------------------------
    # individual decisions
    # ------------------------------------------------------------------

    def _needs_supply(self, s: MacroState) -> bool:
        if s.supply_cap >= 200:
            return False
        if s.supply_depots_pending >= self.cfg.max_supply_pending:
            return False
        return s.supply_left < self.cfg.supply_buffer

    def _needs_workers(self, s: MacroState) -> bool:
        if s.workers >= self.cfg.max_workers:
            return False
        # ``ideal_workers`` comes from the game and already accounts for how many
        # mineral patches and gas geysers are actually saturated, so prefer it
        # when available and fall back to a per-base estimate.
        target = s.ideal_workers or (s.bases * self.cfg.workers_per_base)
        return s.workers < target

    def _needs_barracks(self, s: MacroState) -> bool:
        allowed = min(
            self.cfg.target_barracks + (s.bases - 1) * self.cfg.barracks_per_base,
            self.cfg.barracks_per_base * self.cfg.max_bases,
        )
        return (s.barracks + s.barracks_pending) < allowed

    def _needs_refinery(self, s: MacroState) -> bool:
        # One refinery is enough for Marauders and the two upgrades; a second
        # only pays off with tech we do not build.
        return s.barracks >= 1 and s.refineries < 1

    def _should_expand(self, s: MacroState) -> bool:
        if s.bases + s.bases_pending >= self.cfg.max_bases:
            return False
        if s.bases_pending > 0:
            return False
        return s.supply_used >= self.cfg.expand_at_supply

    def _army_intents(self, s: MacroState) -> list[Intent]:
        """Marines by default, Marauders up to a ratio when gas allows.

        Marauders are the better unit but gas-limited; mixing by ratio keeps
        production continuous instead of stalling on gas, which is what a naive
        "always build Marauders" rule does.
        """
        if s.barracks < 1:
            return []
        intents: list[Intent] = []
        total = s.marines + s.marauders
        marauder_share = (s.marauders / total) if total else 0.0
        marauder_cost = s.prices.get("MARAUDER", (100, 25))
        if (
            s.techlabs >= 1
            and marauder_share < self.cfg.marauder_ratio
            and s.vespene >= marauder_cost[1]
        ):
            intents.append(Intent.TRAIN_MARAUDER)
        intents.append(Intent.TRAIN_MARINE)
        return intents

    def _stance(self, s: MacroState) -> Intent:
        """Attack, defend, or gather. Hysteresis between the two thresholds stops
        the army oscillating at the boundary, which wastes more time walking than
        any engagement gains."""
        if s.enemy_in_our_base:
            return Intent.DEFEND
        if s.army_supply >= self.cfg.attack_army_supply:
            return Intent.ATTACK
        if s.army_supply <= self.cfg.retreat_army_supply:
            return Intent.RALLY
        return Intent.RALLY

    # ------------------------------------------------------------------

    def can_afford(self, s: MacroState, key: str) -> bool:
        minerals, gas = s.prices.get(key, (0, 0))
        return s.minerals >= minerals and s.vespene >= gas

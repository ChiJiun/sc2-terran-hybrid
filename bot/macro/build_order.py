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

The build
---------
A standard Barracks-expand into Marine/Marauder with upgrades:

    14 Depot -> 16 Barracks -> Refinery -> Orbital + Reactor -> Command Center
    -> Barracks x3 (Tech Lab: Stim, Combat Shield) -> Engineering Bay (+1/+1)
    -> Factory -> Armory (+2/+3) -> third base -> Barracks x5..8

It is expressed as *targets with prerequisites* rather than a linear script, so
it recovers on its own when a building dies or an attack delays a step.

Design references (ideas only, no code copied; both projects are MIT-licensed):

* sharpy-sc2 (Copyright (c) 2019 DrInfy), ``dummies/terran/bio.py`` -- the
  shape of the bio build and its tech order -- and
  ``sharpy/plans/acts/terran/auto_depot.py`` -- predicting supply demand from
  production capacity instead of reacting to the supply left.
* python-sc2 (Copyright (c) 2017 Hannes Karppila), ``examples/terran`` --
  ramp depots and the worker/production idioms of the API.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto


class Intent(Enum):
    """One macro decision. An intent may appear several times in a plan, once
    per order the executor should issue this step (e.g. three Marines)."""

    TRAIN_WORKER = auto()
    BUILD_SUPPLY = auto()
    BUILD_BARRACKS = auto()
    BUILD_REFINERY = auto()
    BUILD_FACTORY = auto()
    BUILD_ENGINEERING_BAY = auto()
    BUILD_ARMORY = auto()
    EXPAND = auto()
    UPGRADE_ORBITAL = auto()
    CALL_MULE = auto()
    BUILD_TECHLAB = auto()
    BUILD_REACTOR = auto()
    RESEARCH_STIMPACK = auto()
    RESEARCH_COMBAT_SHIELD = auto()
    RESEARCH_CONCUSSIVE = auto()
    RESEARCH_INFANTRY_WEAPONS = auto()
    RESEARCH_INFANTRY_ARMOR = auto()
    TRAIN_MARINE = auto()
    TRAIN_MARAUDER = auto()
    ATTACK = auto()
    DEFEND = auto()
    RALLY = auto()
    SCOUT = auto()


STANCES = frozenset({Intent.ATTACK, Intent.DEFEND, Intent.RALLY})


@dataclass
class MacroState:
    """Everything the planner needs. Populated from the game by the executor.

    "Ready" counts exclude buildings under construction; ``*_pending`` counts
    include both unfinished buildings and workers on their way to place one.
    """

    minerals: int = 0
    vespene: int = 0
    supply_used: int = 0
    supply_cap: int = 0
    supply_left: int = 0

    workers: int = 0
    ideal_workers: int = 0
    bases: int = 0
    bases_pending: int = 0
    townhalls_idle: int = 0
    plain_command_centers_idle: int = 0
    orbital_energy_charges: int = 0

    supply_depots: int = 0
    supply_depots_pending: int = 0
    refineries: int = 0

    barracks: int = 0
    barracks_pending: int = 0
    barracks_reactors: int = 0
    barracks_techlabs: int = 0
    barracks_bare_idle: int = 0
    barracks_slots_free: int = 0
    barracks_techlab_slots_free: int = 0
    techlabs_idle: int = 0

    factories: int = 0
    factories_pending: int = 0
    engineering_bays: int = 0
    engineering_bays_pending: int = 0
    engineering_bays_idle: int = 0
    armories: int = 0
    armories_pending: int = 0

    army_supply: float = 0.0
    enemy_army_supply_seen: float = 0.0
    enemy_army_supply_known: float = 0.0
    marines: int = 0
    marauders: int = 0

    stimpack_done: bool = False
    stimpack_pending: bool = False
    combat_shield_done: bool = False
    combat_shield_pending: bool = False
    concussive_done: bool = False
    concussive_pending: bool = False
    infantry_weapons_level: int = 0
    infantry_weapons_pending: bool = False
    infantry_armor_level: int = 0
    infantry_armor_pending: bool = False

    enemy_in_our_base: bool = False
    base_threat_supply: float = 0.0
    enemy_base_known: bool = False
    scout_sent: bool = False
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
    "ENGINEERINGBAY": (125, 0),
    "ARMORY": (150, 100),
    "COMMANDCENTER": (400, 0),
    "ORBITALCOMMAND": (150, 0),
    "TECHLAB": (50, 25),
    "REACTOR": (50, 50),
    "STIMPACK": (100, 100),
    "COMBATSHIELD": (100, 100),
    "CONCUSSIVE": (50, 50),
    "INFANTRYWEAPONS1": (100, 100),
    "INFANTRYWEAPONS2": (175, 175),
    "INFANTRYWEAPONS3": (250, 250),
    "INFANTRYARMOR1": (100, 100),
    "INFANTRYARMOR2": (175, 175),
    "INFANTRYARMOR3": (250, 250),
    "MARINE": (50, 0),
    "MARAUDER": (100, 25),
    "MULE": (0, 0),
}

_PRICE_KEYS: dict[Intent, str] = {
    Intent.TRAIN_WORKER: "SCV",
    Intent.BUILD_SUPPLY: "SUPPLYDEPOT",
    Intent.BUILD_BARRACKS: "BARRACKS",
    Intent.BUILD_REFINERY: "REFINERY",
    Intent.BUILD_FACTORY: "FACTORY",
    Intent.BUILD_ENGINEERING_BAY: "ENGINEERINGBAY",
    Intent.BUILD_ARMORY: "ARMORY",
    Intent.EXPAND: "COMMANDCENTER",
    Intent.UPGRADE_ORBITAL: "ORBITALCOMMAND",
    Intent.CALL_MULE: "MULE",
    Intent.BUILD_TECHLAB: "TECHLAB",
    Intent.BUILD_REACTOR: "REACTOR",
    Intent.RESEARCH_STIMPACK: "STIMPACK",
    Intent.RESEARCH_COMBAT_SHIELD: "COMBATSHIELD",
    Intent.RESEARCH_CONCUSSIVE: "CONCUSSIVE",
    Intent.TRAIN_MARINE: "MARINE",
    Intent.TRAIN_MARAUDER: "MARAUDER",
}

# Supply produced per second by one building working flat out. Used only to
# predict how soon we will be supply blocked, so approximate is fine.
_SUPPLY_RATE_TOWNHALL = 1 / 12  # one SCV every 12 s
_SUPPLY_RATE_BARRACKS = 1 / 18  # one Marine every 18 s
_SUPPLY_RATE_REACTOR = 2 / 18  # two Marines every 18 s
_SUPPLY_RATE_TECHLAB = 2 / 21  # one Marauder (2 supply) every 21 s
_DEPOT_SUPPLY = 8


@dataclass
class MacroConfig:
    """Tunables for the build. See the module docstring for the build itself."""

    max_workers: int = 66
    workers_per_base: int = 22
    """Fallback saturation estimate when the game reports no ideal count."""

    workers_per_pending_base: int = 16
    """Keep making SCVs for a Command Center that is still under construction,
    so it is saturated when it lands instead of a minute later."""

    max_bases: int = 5
    expand_at_supply: int = 19
    third_base_workers: int = 38
    third_base_seconds: float = 390.0
    later_base_minerals: int = 600
    """Past three bases, expand when the bank shows income outrunning spend."""

    first_depot_supply: int = 14
    """Opening timing from the standard 12/15 start."""

    first_depot_margin: int = 1
    """Also build the first Depot this close to the cap, whatever the supply."""

    supply_lookahead_seconds: float = 30.0
    """Depot build time (21 s) plus the walk and a margin."""

    supply_safety: float = 1.2
    max_supply_pending: int = 3

    one_base_barracks: int = 1
    one_base_barracks_late: int = 3
    one_base_deadline_seconds: float = 210.0
    """If the expansion still has not started by now something delayed it
    (usually an attack); stop waiting and build production."""

    two_base_barracks: int = 3
    two_base_barracks_late: int = 5
    two_base_late_workers: int = 34
    three_base_barracks: int = 8
    max_barracks: int = 10
    max_barracks_pending: int = 2
    float_minerals: int = 500
    """Bank above which idle money is turned into an extra Barracks."""

    techlab_fraction: float = 0.4
    marauder_ratio: float = 0.3
    """Fraction of the army that should be Marauders, when gas allows."""

    marauder_reserve_gas: int = 100
    """With at least this much gas banked, save minerals for the Marauder."""

    engineering_bay_seconds: float = 240.0
    max_refineries_per_base: int = 2
    gas_float: int = 300
    """Stop adding Refineries while this much gas sits unspent."""

    emergency_threat_supply: float = 4.0
    emergency_threat_ratio: float = 0.6
    """An attack is an emergency -- everything into army -- when the enemy near
    our base is at least this fraction of our own army."""

    attack_army_supply: float = 50.0
    """Smallest army that starts an attack. The baseline pushed at 22 supply,
    about five and a half minutes in, into an enemy twice that size."""

    attack_enemy_margin: float = 1.3
    """...and it must also outweigh the enemy army we know of by this factor."""

    attack_army_supply_max: float = 110.0
    """Cap on the threshold, so a huge remembered enemy cannot keep us home
    until the game is lost on economy."""

    attack_requires_stim_until: float = 480.0
    """Before this time, do not attack without Stimpack."""

    max_out_supply: int = 185
    """Near the supply cap, attack regardless: nothing more can be built."""

    retreat_army_supply: float = 12.0
    retreat_fraction: float = 0.4
    """Break off once the army is below this fraction of its size at the
    peak of the attack (and never fight on below ``retreat_army_supply``)."""

    recall_threat_supply: float = 6.0
    """While attacking, an enemy force at home smaller than this is left to
    the reinforcements gathering there rather than recalling the army."""

    scout_at_seconds: float = 60.0


class _Budget:
    """Spendable resources for one planning pass.

    Intents are considered in priority order. One we can afford is emitted and
    paid for. One we cannot afford may *reserve* its cost instead, so cheaper,
    lower-priority intents do not spend the money first -- without this a 400
    mineral Command Center never gets built, because Marines at 50 minerals
    always get there first.
    """

    def __init__(self, minerals: int, vespene: int, prices: dict):
        self.minerals = minerals
        self.vespene = vespene
        self.prices = prices

    def take(self, key: str, *, reserve: bool) -> bool:
        m, g = self.prices.get(key, (0, 0))
        # A resource the item does not use cannot block it, even when earlier
        # reservations have driven that resource's budget negative.
        if (m == 0 or self.minerals >= m) and (g == 0 or self.vespene >= g):
            self.minerals -= m
            self.vespene -= g
            return True
        if reserve:
            if self.vespene < g:
                # Gas is the bottleneck. Hold the gas, but leave the minerals
                # free: freezing them cannot make the gas arrive any sooner.
                self.vespene -= g
            else:
                self.minerals -= m
                self.vespene -= g
        return False


class MacroPlanner:
    """Turns a ``MacroState`` into an ordered list of ``Intent``.

    Order is priority. Every emitted intent is affordable given the ones before
    it, so the executor can simply issue them in order. The last intent is
    always the army stance.
    """

    def __init__(self, config: MacroConfig | None = None):
        self.cfg = config or MacroConfig()
        # The stance has memory: an attack, once begun, continues until the
        # army has taken real losses rather than until it dips under the
        # threshold that started it.
        self.attacking = False
        self._attack_peak = 0.0

    # ------------------------------------------------------------------

    def plan(self, s: MacroState) -> list[Intent]:
        intents: list[Intent] = []
        budget = _Budget(s.minerals, s.vespene, s.prices)

        def want(intent: Intent, *, reserve: bool = True, key: str | None = None) -> bool:
            if budget.take(key or _PRICE_KEYS[intent], reserve=reserve):
                intents.append(intent)
                return True
            return False

        emergency = self.is_emergency(s)

        # Supply first and unconditionally. Being supply-blocked stalls every
        # other decision, and the cost of an extra Depot is trivial next to the
        # cost of idle production.
        for _ in range(self.depots_wanted(s)):
            want(Intent.BUILD_SUPPLY)

        if emergency:
            # The base is under real pressure: army before economy, and nothing
            # that only pays off in three minutes.
            intents.append(Intent.DEFEND)
            self._plan_army(s, want, bare_reserved=0)
            self._plan_workers(s, want, orbitals=0)
            if self.barracks_wanted(s):
                want(Intent.BUILD_BARRACKS, reserve=False)
            intents.append(self.stance(s))
            return intents

        orbitals = 0
        if s.barracks >= 1:
            for _ in range(s.plain_command_centers_idle):
                if want(Intent.UPGRADE_ORBITAL):
                    orbitals += 1
        self._plan_workers(s, want, orbitals=orbitals)

        for _ in range(s.orbital_energy_charges):
            want(Intent.CALL_MULE)

        if s.enemy_in_our_base:
            # A small raid: keep the economy going but put the army on it.
            intents.append(Intent.DEFEND)

        if self.should_expand(s):
            want(Intent.EXPAND)

        for _ in range(self.barracks_wanted(s)):
            want(Intent.BUILD_BARRACKS)

        if self.needs_refinery(s):
            want(Intent.BUILD_REFINERY)

        addons = self._plan_addons(s, want)
        self._plan_research(s, want)
        self._plan_tech_buildings(s, want)
        self._plan_infantry_upgrades(s, want)
        self._plan_army(s, want, bare_reserved=addons)

        if not s.enemy_base_known and not s.scout_sent and s.game_seconds >= self.cfg.scout_at_seconds:
            intents.append(Intent.SCOUT)

        intents.append(self.stance(s))
        return intents

    # ------------------------------------------------------------------
    # economy
    # ------------------------------------------------------------------

    def is_emergency(self, s: MacroState) -> bool:
        if not s.enemy_in_our_base:
            return False
        if s.base_threat_supply < self.cfg.emergency_threat_supply:
            return False
        return s.base_threat_supply >= self.cfg.emergency_threat_ratio * s.army_supply

    def supply_growth_per_second(self, s: MacroState) -> float:
        """Supply our production adds per second when nothing is idle."""
        bare = max(0, s.barracks - s.barracks_reactors - s.barracks_techlabs)
        return (
            s.bases * _SUPPLY_RATE_TOWNHALL
            + bare * _SUPPLY_RATE_BARRACKS
            + s.barracks_reactors * _SUPPLY_RATE_REACTOR
            + s.barracks_techlabs * _SUPPLY_RATE_TECHLAB
        )

    def depots_wanted(self, s: MacroState) -> int:
        """How many Supply Depots to start this step.

        Predictive rather than reactive: waiting until only a few slots remain
        works with one Barracks and supply-blocks for a minute with five. So
        estimate the supply we will have used by the time a Depot started now
        would finish, and build towards that.
        """
        cfg = self.cfg
        if s.supply_cap >= 200:
            return 0
        room = cfg.max_supply_pending - s.supply_depots_pending
        if room <= 0:
            return 0
        if s.supply_depots + s.supply_depots_pending == 0:
            # The opening timing alone is not a safe trigger: a game that starts
            # with a lower cap (8/13 was seen on the retail client) can never
            # reach it and sits supply-blocked with no Depot for the whole game.
            trigger = min(cfg.first_depot_supply, s.supply_cap - cfg.first_depot_margin)
            return 1 if s.supply_used >= trigger else 0

        predicted = s.supply_used + (
            cfg.supply_lookahead_seconds * self.supply_growth_per_second(s) * cfg.supply_safety
        )
        predicted = min(200.0, predicted)
        future_cap = s.supply_cap + _DEPOT_SUPPLY * s.supply_depots_pending
        needed = math.ceil((predicted - future_cap) / _DEPOT_SUPPLY)
        if needed <= 0 and s.supply_left <= 1 and s.supply_depots_pending == 0:
            needed = 1  # already blocked: the prediction was wrong, react
        return max(0, min(needed, room))

    def worker_target(self, s: MacroState) -> int:
        # ``ideal_workers`` comes from the game and already accounts for how many
        # mineral patches and gas geysers are actually worked, so prefer it and
        # fall back to a per-base estimate.
        ideal = s.ideal_workers or (s.bases * self.cfg.workers_per_base)
        ideal += s.bases_pending * self.cfg.workers_per_pending_base
        return min(self.cfg.max_workers, ideal)

    def _plan_workers(self, s: MacroState, want, *, orbitals: int) -> None:
        # A Command Center that is morphing into an Orbital cannot train.
        free_townhalls = max(0, s.townhalls_idle - orbitals)
        missing = self.worker_target(s) - s.workers
        for _ in range(max(0, min(free_townhalls, missing))):
            want(Intent.TRAIN_WORKER, reserve=False)

    def should_expand(self, s: MacroState) -> bool:
        cfg = self.cfg
        total = s.bases + s.bases_pending
        if total >= cfg.max_bases or s.bases_pending > 0:
            return False
        if s.enemy_in_our_base:
            return False
        if total <= 1:
            return s.supply_used >= cfg.expand_at_supply and (s.barracks + s.barracks_pending) >= 1
        if total == 2:
            return s.workers >= cfg.third_base_workers or s.game_seconds >= cfg.third_base_seconds
        # Later bases: when mining is saturated or running dry, or money piles up.
        saturated = s.ideal_workers > 0 and s.workers >= s.ideal_workers
        return saturated or s.minerals >= cfg.later_base_minerals

    def needs_refinery(self, s: MacroState) -> bool:
        cfg = self.cfg
        if s.barracks + s.barracks_pending < 1:
            return False
        if s.refineries >= cfg.max_refineries_per_base * max(1, s.bases):
            return False
        if s.vespene >= cfg.gas_float:
            return False
        if s.refineries < 1:
            return True
        if s.refineries < 2:
            # The second geyser pays for upgrades and the tech buildings.
            return s.barracks >= 3 and s.bases + s.bases_pending >= 2
        if s.refineries < 4:
            return s.bases >= 3 and s.engineering_bays >= 1
        return False

    # ------------------------------------------------------------------
    # production
    # ------------------------------------------------------------------

    def barracks_target(self, s: MacroState) -> int:
        cfg = self.cfg
        total_bases = s.bases + s.bases_pending
        if total_bases <= 1:
            late = s.game_seconds >= cfg.one_base_deadline_seconds
            target = cfg.one_base_barracks_late if late else cfg.one_base_barracks
        elif s.bases >= 3:
            target = cfg.three_base_barracks
        elif s.workers >= cfg.two_base_late_workers or total_bases >= 3:
            target = cfg.two_base_barracks_late
        else:
            target = cfg.two_base_barracks
        have = s.barracks + s.barracks_pending
        if (
            s.minerals >= cfg.float_minerals
            and s.barracks_slots_free == 0
            and s.barracks_pending == 0
            and s.barracks >= 1
        ):
            # Every Barracks is busy and money is piling up: we are production
            # limited, whatever the base count says.
            target = max(target, have + 1)
        return min(target, cfg.max_barracks)

    def barracks_wanted(self, s: MacroState) -> int:
        missing = self.barracks_target(s) - (s.barracks + s.barracks_pending)
        room = self.cfg.max_barracks_pending - s.barracks_pending
        return max(0, min(missing, room))

    def techlab_target(self, s: MacroState) -> int:
        if s.barracks < 2:
            return 0
        return max(1, round(self.cfg.techlab_fraction * s.barracks))

    def _plan_addons(self, s: MacroState, want) -> int:
        """Give every Barracks an add-on. Returns how many bare Barracks were
        claimed, so army production does not also try to use them."""
        claimed = 0
        techlabs = s.barracks_techlabs
        reactors = s.barracks_reactors
        for _ in range(s.barracks_bare_idle):
            # First add-on is a Reactor (Marines hold the early game); after
            # that Tech Labs up to their share, for Stim and Marauders.
            if reactors >= 1 and techlabs < self.techlab_target(s):
                if not want(Intent.BUILD_TECHLAB, reserve=False):
                    break
                techlabs += 1
            else:
                if not want(Intent.BUILD_REACTOR, reserve=False):
                    break
                reactors += 1
            claimed += 1
        return claimed

    def _plan_research(self, s: MacroState, want) -> None:
        free = s.techlabs_idle
        if free <= 0:
            return
        # Stim first: it is the single largest power spike bio has. Nothing
        # else is researched until it is at least under way.
        stim_started = s.stimpack_done or s.stimpack_pending
        if not stim_started:
            stim_started = want(Intent.RESEARCH_STIMPACK)
            free -= 1
        shield_started = s.combat_shield_done or s.combat_shield_pending
        if free > 0 and stim_started and not shield_started:
            shield_started = want(Intent.RESEARCH_COMBAT_SHIELD)
            free -= 1
        if (
            free > 0
            and stim_started
            and shield_started
            and not s.concussive_done
            and not s.concussive_pending
            and s.marauders >= 2
        ):
            want(Intent.RESEARCH_CONCUSSIVE, reserve=False)

    def _plan_tech_buildings(self, s: MacroState, want) -> None:
        cfg = self.cfg
        total_bases = s.bases + s.bases_pending
        stim_started = s.stimpack_done or s.stimpack_pending

        bays = s.engineering_bays + s.engineering_bays_pending
        bay_target = 0
        if total_bases >= 2 and s.barracks >= 3 and stim_started:
            if s.game_seconds >= cfg.engineering_bay_seconds:
                bay_target = 2 if s.bases >= 3 else 1
        if bays < bay_target:
            want(Intent.BUILD_ENGINEERING_BAY)

        # The Factory exists to unlock the Armory, which gates +2 and +3.
        upgrades_started = (
            s.infantry_weapons_level >= 1
            or s.infantry_weapons_pending
            or s.infantry_armor_level >= 1
            or s.infantry_armor_pending
        )
        if upgrades_started and s.factories + s.factories_pending < 1:
            want(Intent.BUILD_FACTORY)
        if upgrades_started and s.factories >= 1 and s.armories + s.armories_pending < 1:
            want(Intent.BUILD_ARMORY)

    def _plan_infantry_upgrades(self, s: MacroState, want) -> None:
        free = s.engineering_bays_idle
        if free <= 0:
            return
        # Weapons before armour: damage ends fights sooner, which is also
        # damage not taken.
        for intent, level, pending, name in (
            (Intent.RESEARCH_INFANTRY_WEAPONS, s.infantry_weapons_level, s.infantry_weapons_pending, "INFANTRYWEAPONS"),
            (Intent.RESEARCH_INFANTRY_ARMOR, s.infantry_armor_level, s.infantry_armor_pending, "INFANTRYARMOR"),
        ):
            if free <= 0:
                break
            if pending or level >= 3:
                continue
            if level >= 1 and s.armories < 1:
                continue  # +2 and +3 need the Armory
            want(intent, key=f"{name}{level + 1}")
            free -= 1

    def _plan_army(self, s: MacroState, want, *, bare_reserved: int) -> None:
        """Marauders from Tech Labs up to a ratio, Marines from everything else.

        Marauders are the better unit against armour but gas-limited; mixing by
        ratio keeps production continuous instead of stalling on gas, which is
        what a naive "always build Marauders" rule does.
        """
        slots = max(0, s.barracks_slots_free - bare_reserved)
        techlab_slots = min(s.barracks_techlab_slots_free, slots)
        marines, marauders = s.marines, s.marauders
        for _ in range(techlab_slots):
            total = marines + marauders
            share = (marauders / total) if total else 0.0
            if share >= self.cfg.marauder_ratio:
                continue
            # With gas to burn, hold the Tech Lab for a Marauder even if that
            # means waiting a moment for minerals: otherwise Marines at half
            # the price always win the race and the gas is never spent.
            saving = s.vespene >= self.cfg.marauder_reserve_gas
            if want(Intent.TRAIN_MARAUDER, reserve=saving):
                marauders += 1
                slots -= 1
            elif saving:
                slots -= 1
        for _ in range(slots):
            if not want(Intent.TRAIN_MARINE, reserve=False):
                break

    # ------------------------------------------------------------------
    # army
    # ------------------------------------------------------------------

    def attack_threshold(self, s: MacroState) -> float:
        """Army supply needed to start an attack."""
        cfg = self.cfg
        needed = max(cfg.attack_army_supply, cfg.attack_enemy_margin * s.enemy_army_supply_known)
        return min(cfg.attack_army_supply_max, needed)

    def ready_to_attack(self, s: MacroState) -> bool:
        cfg = self.cfg
        if s.supply_used >= cfg.max_out_supply:
            return True
        if not s.stimpack_done and s.game_seconds < cfg.attack_requires_stim_until:
            return False
        return s.army_supply >= self.attack_threshold(s)

    def stance(self, s: MacroState) -> Intent:
        """Attack, defend, or gather. Updates the attack memory, so call it
        once per step (``plan`` does).

        Two thresholds with memory between them: start an attack when the army
        is big enough, and only call it off after losing most of what set out.
        A single threshold makes the army turn round the moment its first
        Marine dies, and march out again when the next one is trained.
        """
        cfg = self.cfg
        if s.enemy_in_our_base and (
            not self.attacking or s.base_threat_supply >= cfg.recall_threat_supply
        ):
            self.attacking = False
            return Intent.DEFEND
        if self.attacking:
            self._attack_peak = max(self._attack_peak, s.army_supply)
            floor = max(cfg.retreat_army_supply, cfg.retreat_fraction * self._attack_peak)
            if s.army_supply < floor and s.supply_used < cfg.max_out_supply:
                self.attacking = False
                return Intent.RALLY
            return Intent.ATTACK
        if self.ready_to_attack(s):
            self.attacking = True
            self._attack_peak = s.army_supply
            return Intent.ATTACK
        return Intent.RALLY

    # ------------------------------------------------------------------

    def can_afford(self, s: MacroState, key: str) -> bool:
        minerals, gas = s.prices.get(key, (0, 0))
        return s.minerals >= minerals and s.vespene >= gas

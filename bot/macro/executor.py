"""Execute macro intents against the StarCraft II API.

Mechanical counterpart to ``build_order.py``. All decisions were already made
there; this module only knows how to read the game into a ``MacroState``, how
to spend resources, and where to put buildings (asking ``placement.py`` for
candidate sites). Keeping it decision-free is what lets the build order be
tested without a game.
"""

from __future__ import annotations

import math
import traceback
from collections import Counter
from typing import Optional

import numpy as np
from sc2.bot_ai import BotAI
from sc2.dicts.unit_research_abilities import RESEARCH_INFO
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from bot.macro import mining, placement
from bot.macro.bases import Site, rank_sites
from bot.tactics.drop import edge_route, stealth_route
from bot.macro.build_order import Intent, MacroState
from bot.macro.evacuate import Evacuation
from bot.macro.repair import Damaged, assign
from bot.macro.scouting import (
    Composition,
    EnemyMemory,
    Opening,
    Route,
    STORMABLE,
    THREATENING,
    TOWNHALLS,
    VIKING_PREY_TECH,
    Sighting,
    armed,
    composition,
    nearly_down,
    read_opening,
    ring,
    share_out,
    tear_down_order,
    uncovered,
    under_fire,
)

U = UnitTypeId

_WEAPONS = (
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
)
_ARMOR = (
    UpgradeId.TERRANINFANTRYARMORSLEVEL1,
    UpgradeId.TERRANINFANTRYARMORSLEVEL2,
    UpgradeId.TERRANINFANTRYARMORSLEVEL3,
)
RESEARCH_ABILITY = {
    upgrade: how["ability"]
    for building in (U.BARRACKSTECHLAB, U.ENGINEERINGBAY, U.ARMORY)
    for upgrade, how in RESEARCH_INFO[building].items()
}
"""The game's own data, which ``Unit.research`` goes by, names an ability from
the campaign for vehicle armour. The game ignores that order without a word."""
_VEHICLE_WEAPONS = (
    UpgradeId.TERRANVEHICLEWEAPONSLEVEL1,
    UpgradeId.TERRANVEHICLEWEAPONSLEVEL2,
    UpgradeId.TERRANVEHICLEWEAPONSLEVEL3,
)
_VEHICLE_ARMOR = (
    UpgradeId.TERRANVEHICLEANDSHIPARMORSLEVEL1,
    UpgradeId.TERRANVEHICLEANDSHIPARMORSLEVEL2,
    UpgradeId.TERRANVEHICLEANDSHIPARMORSLEVEL3,
)
VEHICLES = {
    U.SIEGETANK: 3.0, U.SIEGETANKSIEGED: 3.0, U.HELLION: 2.0, U.HELLIONTANK: 2.0,
    U.THOR: 6.0, U.THORAP: 6.0,
}
"""Our Factory units and their supply."""
_EXTRA_ARMY_SUPPLY = {
    U.REAPER: 1.0, U.GHOST: 2.0, U.WIDOWMINE: 2.0, U.WIDOWMINEBURROWED: 2.0,
    U.CYCLONE: 3.0, U.LIBERATOR: 3.0, U.LIBERATORAG: 3.0, U.BANSHEE: 3.0,
    U.BATTLECRUISER: 6.0,
}
_VEHICLE_KIND = {
    U.SIEGETANK: "tanks", U.SIEGETANKSIEGED: "tanks", U.HELLION: "hellions",
    U.HELLIONTANK: "hellions", U.THOR: "thors", U.THORAP: "thors",
}
_MECHANICAL = {
    *VEHICLES, U.CYCLONE, U.MEDIVAC, U.VIKINGFIGHTER, U.VIKINGASSAULT, U.RAVEN, U.BANSHEE,
    U.LIBERATOR, U.LIBERATORAG, U.BATTLECRUISER,
}
_REPAIRERS_AT_HOME = 8
_REPAIR_REACH = 25.0
_REPAIR_HOME = 16.0
"""What stands this near one of our bases is repaired by SCVs from there."""
_REPAIR_ENEMY_NEAR = 11.0
_CREW_FROM_WORKERS = 45
_CREW_FROM_SUPPLY = 9.0
"""SCVs go along with the vehicles once there are these many of both."""
_CREW_REACH = 14.0
_CREW_RECRUIT_SECONDS = 15.0
_DEPOTS = {U.SUPPLYDEPOT, U.SUPPLYDEPOTLOWERED, U.SUPPLYDEPOTDROP}
_ADDONS = {
    U.BARRACKSTECHLAB, U.BARRACKSREACTOR, U.FACTORYTECHLAB, U.FACTORYREACTOR,
    U.STARPORTTECHLAB, U.STARPORTREACTOR, U.TECHLAB, U.REACTOR,
}
_RESEARCH_BUILDINGS = {U.BARRACKSTECHLAB, U.ENGINEERINGBAY, U.ARMORY}
_ENEMY_WORKERS = {U.SCV, U.DRONE, U.PROBE}
_SCVS_CAN_FIGHT = {U.ZERGLING, U.ZEALOT}
"""Besides enemy workers, what a pulled SCV can actually reach and trade with.
Against anything ranged or fast (Reapers, Marines, Hellions) pulled SCVs only
die: one measured game went from 20 SCVs to 7 in a minute that way."""

_WORKER_RUSH_COUNT = 4

_SITE_MEMORY_SECONDS = 12.0
"""How long a site handed to a worker stays reserved before the building has
appeared. Without it the next step picks the same spot for the next building."""

_ENEMY_MEMORY_SECONDS = 120.0
_SIGHTING_SHARE = 0.25
"""Their army counts as seen when this much of it, next to ours, is in sight at
once. Two Zealots at their natural say nothing about the rest."""
_FRONT = 0.66
"""How far along the way to them their army tends to stand, before they have a
base further out."""
"""How long an enemy unit we lost sight of still counts towards the enemy army
we plan against. Long enough to remember the army that just beat us back; short
enough that units which died out of sight stop counting."""

_CLOAK_TECH = {
    U.DARKTEMPLAR, U.BANSHEE, U.GHOST, U.WIDOWMINE, U.WIDOWMINEBURROWED,
    U.LURKERMP, U.LURKERMPBURROWED, U.MOTHERSHIP,
}
"""Seeing one of these means the enemy can hit us with something we cannot
target without detection, whether or not it is hidden at this moment."""

_HARMLESS_CLOAKED = {U.OBSERVER, U.OBSERVERSIEGEMODE}
_STIM_BUFFS = {BuffId.STIMPACK, BuffId.STIMPACKMARAUDER}

_CLOAK_NEAR_ARMY = 12.0
_BASE_UNDER_FIRE = 14.0
_MINING_RADIUS = 12.0
_CLOAK_NEAR_BASE = 20.0
_ATTACKER_RANGE = 14.0
"""A unit that lost health with no targetable enemy within this distance was
hit by something hidden (or by something outranging our vision)."""

_GHOST_HIT_SECONDS = 4.0
_GHOST_HITS_TO_SCAN = 3
_GHOST_HIT_SPAN = 1.0
"""Unexplained hits within the window before we spend a scan, and how far
apart in time they must reach: a single volley is usually an attacker that died
in the same step (a Baneling, most of all), not something hidden."""

_MILITIA_REORDER_SECONDS = 2.0
_MILITIA_RECRUIT_WINDOW = 45.0
_MILITIA_RECRUIT_LIMIT = 16
"""SCVs called up within the window: replacements for the dead must not drain
the mineral line."""
_MILITIA_JOIN_HEALTH = 30.0
_MILITIA_LEAVE_HEALTH = 15.0
"""SCVs join the defence healthy and are sent back to mine before they die:
a dead SCV costs more than the damage its last two hits would have done."""

_TYPE_MEMORY_SECONDS = 240.0
"""How long an enemy unit counts towards what the enemy army is made of."""

_MINED_OUT_BELOW = 2500
"""Minerals left at a base when its replacement is due: a full base brings in
some 900 a minute, and a Command Center takes 71 seconds plus the walk."""

_SCOUT_LEAVE_HEALTH = 18.0
_SCOUT_HOME_BY = 150.0
_PATROL_FROM_SECONDS = 60.0
_BUILDER_NEAR_PROXY = 16.0
_CHASERS_PER_BUILDER = 2
_SCVS_PER_PROXY = 8
_FOLLOW_UNTIL = 270.0
_FOLLOW_WITHIN = 34.0
_FOLLOW_AFTER = 2.0
_FOLLOWERS_MAX = 2
_SCV_REACH = 0.4
_ON_MINERALS_FIRST = 10
_FIGHTER_SECONDS = 10.0
_AGAINST_A_FIGHTER = 3
_FIGHTERS_WITHIN = 14.0
_AGAINST_FIGHTERS_MAX = 6
"""An enemy worker that hits our SCVs is met by three at once, for as long as it
stays near the townhall. One at a time they lost: thirteen SCVs to a few Probes
in the first three minutes of a ladder game, five to a single SCV in another."""
_GUN_REACHES_BASE = 14.0  # range 7 and the mineral line 7 from the townhall
_PROXY_WALK_SECONDS = 18.0
"""When the builders of a proxy set out: they arrive as the money does."""

_ADDON_ATTEMPTS = 6
"""Add-on orders that may fail on one Barracks before we accept its add-on
spot is blocked and just train from it instead."""


class MacroExecutor:
    """Reads game state into a ``MacroState`` and carries out intents."""

    def __init__(self, bot: BotAI):
        self.bot = bot
        self.threat_position: Optional[Point2] = None
        self.guns: list[Sighting] = []
        """Finished enemy guns next to our bases."""
        self._uncovered = 0
        """Centre of the enemy units currently near one of our bases."""

        self.threat_melee = 0.0
        """The part of ``base_threat`` that walks, i.e. that SCVs can hit."""
        self.threat_flies = False
        """Is all of ``base_threat`` in the air?"""

        self._proxy_bunkers = 0
        self._militia: dict[int, float] = {}
        self._militia_calls: list[float] = []

        self.scan_target: Optional[Point2] = None
        """Where a scan would reveal what is hurting us, if anything is."""

        self._cloak_tech_seen = False
        self._health: dict[int, float] = {}
        self._ghost_hits: list[tuple[float, float, float]] = []

        self._recent_sites: dict[tuple[float, float], float] = {}
        self._enemy_memory: dict[int, tuple[float, float]] = {}
        self._supply_cache: dict = {}
        self._enemy_types: dict[int, tuple[str, float, float]] = {}
        self._army_seen_at = 0.0
        self._army_seen_near: Optional[Point2] = None
        self._army_scans = 0
        self._trade_history: list[tuple[float, float]] = []
        self._worker_history: list[tuple[float, float]] = []
        self._army_history: list[tuple[float, float]] = []
        self._enemy_army_history: list[tuple[float, float]] = []
        self._scout_sent = False
        self._patrol_sent = False
        self._walkers: dict[int, Route] = {}
        """SCVs walking a route -- the scout, the patrol -- by tag."""
        self._tower_holders: dict[int, Point2] = {}
        """Marine tags assigned to hold Xel'Naga watch towers."""
        self._map_scout: Optional[int] = None
        self._map_scout_goal: Optional[tuple[float, float]] = None
        self._map_scout_since: float = 0.0

        self.memory: Optional[EnemyMemory] = None
        self.opening = Opening.UNKNOWN
        self.enemy_natural: Optional[Point2] = None
        self.own_natural: Optional[Point2] = None
        self.proxy_target = None
        """The enemy building next to us that SCVs should go for first."""

        self.proxy_enemy_builders: list = []
        self._tearing_down: Optional[Sighting] = None
        self._proxy_targets: list = []
        """What the SCVs tear down, most urgent first: units, or places."""
        self._finish_it = False
        self._followers: dict[int, int] = {}
        """SCVs walking behind an enemy worker in our base, and which one."""
        self._visitors: dict[int, float] = {}
        self.fast_mining = True
        self._edges: dict = {}
        self._edges_for: object = None
        self._fighters: dict[int, float] = {}
        """Enemy workers that hit ours, and when they last did."""
        self._worker_health: dict[int, float] = {}

        self.proxy_site: Optional[Point2] = None
        self.proxy_builders_wanted = 0
        self._proxy_builders: list[int] = []
        self.repairs = False
        self.crew_wanted = 0
        self._repairing: dict[int, int] = {}
        self._crew: set[int] = set()
        self._evacuation = Evacuation()
        self._crew_called = -1e9
        self._recon_scans = 0
        self._addon_attempts: Counter = Counter()
        self._addon_blocked: set[int] = set()
        self._reported: set[tuple[str, str]] = set()
        self._base_tries: dict[tuple[float, float], list[float]] = {}
        # Per-step scratch, rebuilt by ``snapshot``.
        self._claimed: set[int] = set()
        self._rax_free: dict[int, int] = {}
        self._rax_kind: dict[int, str] = {}
        self._factory_free: dict[int, int] = {}
        self._factory_kind: dict[int, str] = {}
        self._port_free: dict[int, int] = {}
        self._port_kind: dict[int, str] = {}
        self._build_orders: Counter = Counter()
        self._not_ready: Counter = Counter()
        self._research_orders: set = set()
        self._creation_ability: dict = {}

    async def prepare(self) -> None:
        """Work out where the bases are. Once, before the first step."""
        b = self.bot
        home, enemy = b.start_location, b.enemy_start_locations[0]
        self.memory = EnemyMemory((home.x, home.y), (enemy.x, enemy.y))
        spots = [p for p in b.expansion_locations_list if p.distance_to(home) > 5.0]
        self.own_natural = await b.get_next_expansion()
        if self.own_natural is None:
            self.own_natural = home.closest(spots)
        self.enemy_natural = self._mirrored(self.own_natural).closest(
            [p for p in b.expansion_locations_list if p.distance_to(enemy) > 5.0]
        )
        # A base the enemy takes third or later: near, but not on the way out.
        away = [
            p for p in spots
            if p.distance_to(enemy) > 40.0 and p.distance_to(self.enemy_natural) > 5.0
        ]
        if away:
            self.proxy_site = min(away, key=lambda p: (p.distance_to(self.enemy_natural), p.x))

    def _mirrored(self, p: Point2) -> Point2:
        """Where ``p`` is for the enemy. Maps are rotated or mirrored; the right
        one of the two is the one that sends our start to theirs."""
        b = self.bot
        home, enemy, centre = b.start_location, b.enemy_start_locations[0], b.game_info.map_center

        def image(q: Point2, fx: int, fy: int) -> Point2:
            return Point2((
                2 * centre.x - q.x if fx else q.x,
                2 * centre.y - q.y if fy else q.y,
            ))

        fx, fy = min(
            ((1, 1), (1, 0), (0, 1)), key=lambda f: image(home, *f).distance_to(enemy)
        )
        return image(p, fx, fy)

    # ------------------------------------------------------------------
    # state capture
    # ------------------------------------------------------------------

    def snapshot(self) -> MacroState:
        """Read the current game into the planner's input dataclass."""
        b = self.bot
        self._claimed = set()

        # One pass over the structures and one over the units. The obvious
        # spelling -- ``b.structures(type).ready`` per field and
        # ``b.already_pending(type)`` -- costs a filter over everything per
        # call, and ``already_pending`` concatenates units and structures in
        # time proportional to their product: together they were most of
        # ``on_step`` once the army was large.
        ready: Counter = Counter()
        not_ready: Counter = Counter()
        addon_ready: set[int] = set()
        barracks_ready = []
        factories_ready = []
        techlabs_idle = engineering_bays_idle = armories_idle = 0
        medivacs = vikings = ravens = 0
        ports_ready = []
        research_orders: set = set()
        for s in b.structures:
            if not s.is_ready:
                not_ready[s.type_id] += 1
                continue
            kind_id = s.type_id
            ready[kind_id] += 1
            if kind_id in _ADDONS:
                addon_ready.add(s.tag)
            if kind_id == U.BARRACKS:
                barracks_ready.append(s)
            elif kind_id == U.FACTORY:
                factories_ready.append(s)
            elif kind_id == U.STARPORT:
                ports_ready.append(s)
                if not s.is_idle:
                    for o in s.orders:
                        if o.ability.exact_id == AbilityId.STARPORTTRAIN_VIKINGFIGHTER:
                            vikings += 1
                        elif o.ability.exact_id == AbilityId.STARPORTTRAIN_RAVEN:
                            ravens += 1
                        elif o.ability.exact_id == AbilityId.STARPORTTRAIN_MEDIVAC:
                            medivacs += 1
            elif kind_id in _RESEARCH_BUILDINGS:
                if s.is_idle:
                    techlabs_idle += kind_id == U.BARRACKSTECHLAB
                    engineering_bays_idle += kind_id == U.ENGINEERINGBAY
                    armories_idle += kind_id == U.ARMORY
                else:
                    research_orders.update(o.ability.exact_id for o in s.orders)
        self._research_orders = research_orders
        self._not_ready = not_ready

        marines = marauders = 0
        vehicles: Counter = Counter()
        vehicle_supply = 0.0
        extra_army_supply = 0.0
        build_orders: Counter = Counter()
        army: list = []
        hurt: list = []
        health: dict[int, float] = {}
        before = self._health
        for u in b.units:
            kind_id = u.type_id
            hp = u.health
            if hp < before.get(u.tag, hp) - 1.0:
                hurt.append(u)
            health[u.tag] = hp
            if kind_id == U.MARINE:
                marines += 1
                army.append(u)
            elif kind_id == U.MARAUDER:
                marauders += 1
                army.append(u)
            elif kind_id == U.MEDIVAC:
                medivacs += 1
                for p in u.passengers:
                    marines += p.type_id == U.MARINE
                    marauders += p.type_id == U.MARAUDER
            elif kind_id in (U.VIKINGFIGHTER, U.VIKINGASSAULT):
                vikings += 1
            elif kind_id == U.RAVEN:
                ravens += 1
            elif kind_id in VEHICLES:
                vehicles[_VEHICLE_KIND[kind_id]] += 1
                vehicle_supply += VEHICLES[kind_id]
                army.append(u)
            elif kind_id in _EXTRA_ARMY_SUPPLY:
                extra_army_supply += _EXTRA_ARMY_SUPPLY[kind_id]
                army.append(u)
            elif kind_id == U.SCV and not u.is_idle:
                for o in u.orders:
                    build_orders[o.ability.exact_id] += 1
        self._build_orders = build_orders
        self._health = health

        reactors = techlabs = bare_idle = slots = techlab_slots = 0
        self._rax_free, self._rax_kind = {}, {}
        for rax in barracks_ready:
            orders = len(rax.orders)
            is_reactor, is_techlab = rax.has_reactor, rax.has_techlab
            # An add-on still under construction already counts towards the
            # mix (or the planner orders a second Tech Lab while the first is
            # building) but offers no production slot yet.
            reactors += is_reactor
            techlabs += is_techlab
            if rax.add_on_tag and rax.add_on_tag not in addon_ready:
                kind, free = "building_addon", 0
            elif is_reactor:
                kind, free = "reactor", max(0, 2 - orders)
            elif is_techlab:
                kind, free = "techlab", 1 if orders == 0 else 0
                techlab_slots += free
            else:
                kind, free = "bare", 1 if orders == 0 else 0
                if free and rax.tag not in self._addon_blocked:
                    bare_idle += 1
            self._rax_free[rax.tag] = free
            self._rax_kind[rax.tag] = kind
            slots += free

        factory_mix = self._read_factories(factories_ready, addon_ready, vehicles)
        self._port_free, self._port_kind = {}, {}
        port_techlabs = port_reactors_pending = liberators_pending = 0
        for port in ports_ready:
            for order in port.orders:
                if "LIBERATOR" in order.ability.exact_id.name:
                    liberators_pending += 1
            lab = port.has_techlab
            port_techlabs += lab
            unfinished = port.add_on_tag and port.add_on_tag not in addon_ready
            self._port_kind[port.tag] = (
                "building_addon" if unfinished else "techlab" if lab else "reactor" if port.has_reactor else "bare"
            )
            port_reactors_pending += bool(unfinished and port.has_reactor)
            slots_here = 2 if self._port_kind[port.tag] == "reactor" else 1
            self._port_free[port.tag] = 0 if unfinished else max(0, slots_here - len(port.orders))
        port_slots = Counter(
            kind for tag, kind in self._port_kind.items()
            if self._port_free[tag] and not (kind == "bare" and tag in self._addon_blocked)
        )
        townhalls_ready = b.townhalls.ready
        weapons_level = sum(1 for u in _WEAPONS if u in b.state.upgrades)
        armor_level = sum(1 for u in _ARMOR if u in b.state.upgrades)
        vehicle_weapons = sum(1 for u in _VEHICLE_WEAPONS if u in b.state.upgrades)
        vehicle_armor = sum(1 for u in _VEHICLE_ARMOR if u in b.state.upgrades)
        threat = self.base_threat()
        known = float(self.enemy_army_supply_known())
        proxies, guns, guns_on_base = self._read_enemy_buildings()
        hidden = self._hidden_threat(hurt, army)

        score = b.state.score
        return MacroState(
            minerals=b.minerals,
            vespene=b.vespene,
            supply_used=int(b.supply_used),
            supply_cap=int(b.supply_cap),
            supply_left=int(b.supply_left),
            workers=b.workers.amount,
            # ``ideal_harvesters`` already accounts for which patches and geysers
            # are actually saturated, so it beats any per-base estimate.
            ideal_workers=sum(t.ideal_harvesters for t in townhalls_ready)
            + sum(g.ideal_harvesters for g in b.gas_buildings.ready),
            bases=townhalls_ready.amount,
            bases_pending=self._pending(U.COMMANDCENTER),
            bases_mined_out=self._mined_out(townhalls_ready),
            townhalls_idle=townhalls_ready.idle.amount,
            plain_command_centers_idle=b.townhalls(U.COMMANDCENTER).ready.idle.amount,
            orbital_energy_charges=sum(
                int(oc.energy // 50) for oc in b.townhalls(U.ORBITALCOMMAND).ready
            ),
            supply_depots=sum(ready[t] for t in _DEPOTS),
            supply_depots_pending=self._pending(U.SUPPLYDEPOT),
            refineries=b.gas_buildings.ready.amount + self._pending(U.REFINERY),
            barracks=ready[U.BARRACKS],
            barracks_pending=self._pending(U.BARRACKS),
            barracks_reactors=reactors,
            barracks_techlabs=techlabs,
            barracks_bare_idle=bare_idle,
            barracks_slots_free=slots,
            barracks_techlab_slots_free=techlab_slots,
            techlabs_idle=techlabs_idle,
            factories=ready[U.FACTORY],
            factories_pending=self._pending(U.FACTORY),
            factory_techlabs=factory_mix["techlab"],
            factory_reactors=factory_mix["reactor"],
            factories_bare_idle=factory_mix["bare_idle"],
            factory_techlab_slots_free=factory_mix["techlab_slots"],
            factory_reactor_slots_free=factory_mix["other_slots"],
            tanks=vehicles["tanks"],
            hellions=vehicles["hellions"],
            thors=vehicles["thors"],
            starports=ready[U.STARPORT],
            starports_pending=self._pending(U.STARPORT),
            starports_idle=sum(self._port_free.values()),
            starport_reactors_pending=port_reactors_pending,
            starport_techlabs=port_techlabs,
            starports_bare_idle=port_slots["bare"],
            starports_techlab_idle=port_slots["techlab"],
            ravens=ravens,
            fusion_cores=ready[U.FUSIONCORE],
            ghost_academies=ready[U.GHOSTACADEMY],
            sensor_towers=ready[U.SENSORTOWER],
            reapers=b.units(U.REAPER).amount,
            ghosts=b.units(U.GHOST).amount,
            widowmines=b.units({U.WIDOWMINE, U.WIDOWMINEBURROWED}).amount,
            cyclones=b.units(U.CYCLONE).amount,
            liberators=b.units({U.LIBERATOR, U.LIBERATORAG}).amount + liberators_pending,
            banshees=b.units(U.BANSHEE).amount,
            battlecruisers=b.units(U.BATTLECRUISER).amount,
            can_drop=b.raider.can_start(),
            medivacs=medivacs,
            vikings=vikings,
            army_value_lost=score.lost_minerals_army + score.lost_vespene_army,
            economy_value_lost=score.lost_minerals_economy + score.lost_vespene_economy,
            value_killed=score.killed_value_units + score.killed_value_structures,
            recent_trade=self._sliding_delta(
                self._trade_history,
                float(b.time),
                (score.killed_value_units + score.killed_value_structures)
                - (
                    score.lost_minerals_army
                    + score.lost_vespene_army
                    + score.lost_minerals_economy
                    + score.lost_vespene_economy
                ),
            ),
            worker_delta=self._sliding_delta(self._worker_history, float(b.time), float(b.workers.amount)),
            army_delta=self._sliding_delta(
                self._army_history, float(b.time), marines * 1.0 + marauders * 2.0 + vehicle_supply + extra_army_supply
            ),
            enemy_army_delta=self._sliding_delta(self._enemy_army_history, float(b.time), known),
            engineering_bays=ready[U.ENGINEERINGBAY],
            engineering_bays_pending=self._pending(U.ENGINEERINGBAY),
            engineering_bays_idle=engineering_bays_idle,
            armories=ready[U.ARMORY],
            armories_pending=self._pending(U.ARMORY),
            armories_idle=armories_idle,
            vehicle_weapons_level=vehicle_weapons,
            vehicle_weapons_pending=(
                vehicle_weapons < 3 and self._researching(_VEHICLE_WEAPONS[vehicle_weapons])
            ),
            vehicle_armor_level=vehicle_armor,
            vehicle_armor_pending=(
                vehicle_armor < 3 and self._researching(_VEHICLE_ARMOR[vehicle_armor])
            ),
            bunkers=ready[U.BUNKER],
            bunkers_pending=self._pending(U.BUNKER),
            missile_turrets=ready[U.MISSILETURRET],
            missile_turrets_pending=self._pending(U.MISSILETURRET),
            army_supply=marines * 1.0 + marauders * 2.0 + vehicle_supply + extra_army_supply,
            garrison_supply=float(sum(s.cargo_used for s in b.structures(U.BUNKER).ready)),
            enemy_army_supply_seen=float(self.enemy_army_supply()),
            enemy_army_supply_known=known,
            enemy_bases=self._enemy_bases_count(),
            enemy_high_tech=self._enemy_high_tech_count(),
            **self._enemy_intel_summary(),
            enemy_viking_tech=self.memory is not None and self.memory.has_any(VIKING_PREY_TECH),
            marines=marines,
            marauders=marauders,
            stimpack_done=UpgradeId.STIMPACK in b.state.upgrades,
            stimpack_pending=self._researching(UpgradeId.STIMPACK),
            combat_shield_done=UpgradeId.SHIELDWALL in b.state.upgrades,
            combat_shield_pending=self._researching(UpgradeId.SHIELDWALL),
            concussive_done=UpgradeId.PUNISHERGRENADES in b.state.upgrades,
            concussive_pending=self._researching(UpgradeId.PUNISHERGRENADES),
            infantry_weapons_level=weapons_level,
            infantry_weapons_pending=weapons_level < 3 and self._researching(_WEAPONS[weapons_level]),
            infantry_armor_level=armor_level,
            infantry_armor_pending=armor_level < 3 and self._researching(_ARMOR[armor_level]),
            enemy_in_our_base=threat > 0.0,
            base_threat_supply=threat,
            base_threat_melee_supply=self.threat_melee,
            hidden_threat=hidden,
            cloak_tech_seen=self._cloak_tech_seen,
            enemy_opening=self.opening,
            enemy_composition=self._composition(),
            enemy_army_unseen_seconds=float(b.time) - self._army_seen_at,
            proxies=proxies,
            proxies_uncovered=self._uncovered,
            proxy_guns=guns,
            proxy_guns_on_base=guns_on_base,
            proxy_bunkers=self._proxy_bunkers,
            enemy_base_known=bool(b.enemy_structures),
            scout_sent=self._scout_sent,
            watchtowers_unheld=self._count_unheld_watchtowers(),
            map_scout_ready=self._map_scout_ready(marines),
            game_seconds=float(b.time),
        )

    def _read_factories(self, factories: list, addon_ready: set[int], vehicles: Counter) -> Counter:
        """Add-ons and free slots of the finished Factories. Adds what they are
        making to ``vehicles``, so the planner does not order it twice."""
        mix: Counter = Counter()
        self._factory_free, self._factory_kind = {}, {}
        for factory in factories:
            orders = len(factory.orders)
            for order in factory.orders:
                name = order.ability.exact_id.name
                for word, kind in (("SIEGETANK", "tanks"), ("HELL", "hellions"), ("THOR", "thors")):
                    vehicles[kind] += word in name
            mix["reactor"] += factory.has_reactor
            mix["techlab"] += factory.has_techlab
            if factory.add_on_tag and factory.add_on_tag not in addon_ready:
                kind, free = "building_addon", 0
            elif factory.has_reactor:
                kind, free = "reactor", max(0, 2 - orders)
                mix["other_slots"] += free
            elif factory.has_techlab:
                kind, free = "techlab", int(orders == 0)
                mix["techlab_slots"] += free
            else:
                kind, free = "bare", int(orders == 0)
                blocked = factory.tag in self._addon_blocked
                mix["other_slots" if blocked else "bare_idle"] += free
            self._factory_free[factory.tag] = free
            self._factory_kind[factory.tag] = kind
        return mix

    def _read_enemy_buildings(self) -> tuple[int, int, int]:
        """Update the memory of enemy buildings and the read of the opening.
        Returns how many stand next to us, how many of those shoot, and how
        many of those SCVs can storm and reach one of our mineral lines."""
        b = self.bot
        self.proxy_target = None
        self.proxy_enemy_builders = []
        self._proxy_bunkers = 0
        self._proxy_targets = []
        self._finish_it = False
        self.guns = []
        self._uncovered = 0
        if self.memory is None:
            return 0, 0, 0
        now = float(b.time)
        visible = [s for s in b.enemy_structures if not s.is_snapshot]
        here = {(round(s.position.x), round(s.position.y)) for s in visible}
        for old in self.memory.on_our_side():
            spot = Point2((old.x, old.y))
            if (round(old.x), round(old.y)) not in here and b.is_visible(spot):
                self.memory.forget(old.x, old.y)  # destroyed, or it left
        self.memory.observe(
            now,
            [Sighting(s.type_id.name, s.position.x, s.position.y, s.build_progress) for s in visible],
            sees_main=any(
                w.tag in self._walkers and w.distance_to(b.enemy_start_locations[0]) < 16.0
                for w in b.workers
            ) if self._walkers else False,
            sees_natural=self.enemy_natural is not None and b.is_visible(self.enemy_natural),
        )
        race = b.enemy_race.name if b.enemy_race else ""
        self.opening = read_opening(self.memory.view(race, now))
        proxies = self.memory.proxies()
        if not proxies:
            return 0, 0, 0
        guns = self.guns = armed(proxies, self.memory.lost_pylons)
        going_up = uncovered(proxies, guns)
        self._uncovered = len(going_up)
        standing = {(s.position.x, s.position.y): s for s in visible}
        at_it = standing.get((self._tearing_down.x, self._tearing_down.y)) if self._tearing_down else None
        self._finish_it = at_it is not None and nearly_down(
            at_it.health + at_it.shield,
            sum(w.tag in self._militia and w.distance_to(at_it) < at_it.radius + 2.0 for w in b.workers),
        )
        order = tear_down_order(
            going_up or proxies, self.memory.home, self._tearing_down, self.memory.lost_pylons
        )
        if self._finish_it:
            order = [self._tearing_down] + [p for p in order if (p.x, p.y) != (at_it.position.x, at_it.position.y)]
        self._tearing_down = order[0]
        self._proxy_targets = [standing.get((p.x, p.y), Point2((p.x, p.y))) for p in order]
        spot = Point2((order[0].x, order[0].y))
        self.proxy_target = self._proxy_targets[0]
        if self.threat_position is None:
            self.threat_position = spot
        self._proxy_bunkers = sum(g.name == "BUNKER" for g in guns)
        self._find_proxy_builders([Point2((p.x, p.y)) for p in proxies])
        on_base = sum(
            g.name in STORMABLE
            and any(t.distance_to(Point2((g.x, g.y))) < _GUN_REACHES_BASE for t in b.townhalls)
            for g in guns
        )
        return len(proxies), len(guns), on_base

    def _find_proxy_builders(self, spots: list[Point2]) -> None:
        """Lone enemy workers around their buildings next to us: whoever is
        putting them up. Killing it stops the attack for a minute."""
        self.proxy_enemy_builders = [
            e for e in self.bot.enemy_units
            if e.type_id in _ENEMY_WORKERS and not e.is_snapshot
            and any(e.distance_to(p) < _BUILDER_NEAR_PROXY for p in spots)
        ]

    def look_summary(self) -> str:
        """What the scout has seen so far, for the log: townhalls, production
        buildings, seconds in the main, when the natural was last seen, and how
        many workers are still out looking."""
        if self.memory is None:
            return "off"
        v = self.memory.view("", float(self.bot.time))
        return (
            f"{v.now:.0f}s[{v.townhalls}th {v.production}pr {v.main_seen_seconds:.0f}s "
            f"n{v.natural_seen_at:.0f} w{len(self._walkers)}]"
        )

    def _composition(self) -> Composition:
        now = float(self.bot.time)
        self._enemy_types = {
            t: e for t, e in self._enemy_types.items() if now - e[2] <= _TYPE_MEMORY_SECONDS
        }
        supply: dict[str, float] = {}
        for name, cost, _ in self._enemy_types.values():
            supply[name] = supply.get(name, 0.0) + cost
        return composition(supply)

    def _pending(self, building: UnitTypeId) -> int:
        """Buildings of this type ordered but not finished: one per SCV with
        the build order, on its way or already building. Same count as
        ``BotAI.already_pending`` gives for a Terran structure. Reads the
        orders collected by the current ``snapshot``."""
        ability = self._creation_ability.get(building)
        if ability is None:
            data = self.bot.game_data.units[building.value].creation_ability
            ability = data.exact_id if data is not None else AbilityId.NULL_NULL
            self._creation_ability[building] = ability
        return max(self._build_orders[ability], self._not_ready[building])

    def _researching(self, upgrade: UpgradeId) -> bool:
        """Is the upgrade in some building's queue right now? Reads the
        orders collected by the current ``snapshot``."""
        if upgrade in self.bot.state.upgrades:
            return False
        return RESEARCH_ABILITY.get(upgrade) in self._research_orders

    def army_supply(self) -> float:
        b = self.bot
        return b.units(U.MARINE).amount * 1.0 + b.units(U.MARAUDER).amount * 2.0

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
        type_id = unit.type_id
        cost = self._supply_cache.get(type_id)
        if cost is None:
            try:
                cost = float(self.bot.calculate_supply_cost(type_id))
            except Exception:
                cost = 1.0
            self._supply_cache[type_id] = cost
        return cost

    @staticmethod
    def _sliding_delta(history: list[tuple[float, float]], now: float, value: float, window: float = 60.0) -> float:
        """Change in ``value`` over the last ``window`` seconds."""
        history.append((now, value))
        cutoff = now - window
        while len(history) > 1 and history[1][0] <= cutoff:
            history.pop(0)
        return value - history[0][1]

    def _enemy_bases_count(self) -> int:
        townhalls = {
            U.COMMANDCENTER, U.ORBITALCOMMAND, U.PLANETARYFORTRESS,
            U.NEXUS, U.HATCHERY, U.LAIR, U.HIVE,
        }
        return sum(1 for s in self.bot.enemy_structures if s.type_id in townhalls)

    def _enemy_high_tech_count(self) -> int:
        high = {
            U.HIGHTEMPLAR, U.COLOSSUS, U.DISRUPTOR, U.CARRIER, U.TEMPEST,
            U.INFESTOR, U.VIPER, U.BROODLORD, U.LURKERMP, U.LURKERMPBURROWED,
            U.ULTRALISK, U.GHOST, U.BATTLECRUISER,
        }
        return sum(1 for u in self.bot.enemy_units if u.type_id in high)

    def _enemy_intel_summary(self) -> dict[str, int]:
        """Pro-level scouting summary from visible/remembered enemy units & structures."""
        b = self.bot
        atk_lvl = 0
        arm_lvl = 0
        workers_seen = 0
        for u in b.enemy_units:
            if u.is_snapshot:
                continue
            if u.type_id in _ENEMY_WORKERS:
                workers_seen += 1
            elif not u.is_structure:
                atk_lvl = max(atk_lvl, int(getattr(u, "attack_upgrade_level", 0)))
                arm_lvl = max(arm_lvl, int(getattr(u, "armor_upgrade_level", 0)))
        self._max_enemy_atk = max(getattr(self, "_max_enemy_atk", 0), atk_lvl)
        self._max_enemy_arm = max(getattr(self, "_max_enemy_arm", 0), arm_lvl)

        gas_types = {U.REFINERY, U.REFINERYRICH, U.ASSIMILATOR, U.ASSIMILATORRICH, U.EXTRACTOR, U.EXTRACTORRICH}
        prod_types = {
            U.BARRACKS, U.FACTORY, U.STARPORT, U.GATEWAY, U.WARPGATE,
            U.ROBOTICSFACILITY, U.STARGATE, U.HATCHERY, U.LAIR, U.HIVE,
        }
        tech_types = {
            U.TWILIGHTCOUNCIL, U.DARKSHRINE, U.TEMPLARARCHIVE, U.ROBOTICSBAY, U.FLEETBEACON,
            U.BANELINGNEST, U.ROACHWARREN, U.HYDRALISKDEN, U.SPIRE, U.GREATERSPIRE,
            U.INFESTATIONPIT, U.LURKERDENMP, U.ULTRALISKCAVERN,
            U.ARMORY, U.GHOSTACADEMY, U.FUSIONCORE,
        }
        refineries = prod = tech = 0
        for s in b.enemy_structures:
            tid = s.type_id
            if tid in gas_types:
                refineries += 1
            elif tid in prod_types:
                prod += 1
            elif tid in tech_types:
                tech += 1
        return {
            "enemy_attack_upgrade": self._max_enemy_atk,
            "enemy_armor_upgrade": self._max_enemy_arm,
            "enemy_workers_seen": workers_seen,
            "enemy_refineries": refineries,
            "enemy_prod_buildings": prod,
            "enemy_tech_buildings": tech,
        }

    def enemy_army_supply_known(self) -> float:
        """Supply of the enemy army we know of: units seen in the last two
        minutes and not seen to die.

        Unlike ``enemy_army_supply`` this has memory, because the decision it
        feeds -- is our army big enough to attack -- is made at home, where no
        enemy is visible. It is deliberately a separate number: the encoder
        feature must keep meaning "visible right now", as it did in training.
        """
        b = self.bot
        now = b.time
        in_sight = []
        for unit in b.enemy_units:
            if unit.is_snapshot or unit.is_structure or unit.type_id in _ENEMY_WORKERS:
                continue
            if unit.type_id in _CLOAK_TECH:
                self._cloak_tech_seen = True
            cost = self._supply_cost(unit)
            if cost > 0.0:
                self._enemy_memory[unit.tag] = (cost, now)
                self._enemy_types[unit.tag] = (unit.type_id.name, cost, now)
                if unit.type_id != U.QUEEN:
                    in_sight.append((cost, unit.position))
        if in_sight and sum(c for c, _ in in_sight) >= _SIGHTING_SHARE * b.supply_army:
            self._army_seen_at = now
            middle = Point2.center([p for _, p in in_sight])
            if middle.distance_to(b.enemy_start_locations[0]) < middle.distance_to(b.start_location):
                self._army_seen_near = middle
        stale = [
            tag
            for tag, (_, seen) in self._enemy_memory.items()
            if now - seen > _ENEMY_MEMORY_SECONDS
        ]
        for tag in stale:
            del self._enemy_memory[tag]
        return sum(cost for cost, _ in self._enemy_memory.values())

    def forget_enemy(self, tag: int) -> None:
        """A unit died; if it was a remembered enemy, stop counting it."""
        self._enemy_memory.pop(tag, None)
        self._enemy_types.pop(tag, None)

    def base_threat(self, radius: float = 25.0) -> float:
        """Supply of the enemy fighting units near one of our townhalls.

        Also records where they are (``threat_position``) so the army can be
        sent at the attackers rather than at a fixed point. A lone enemy worker
        is a scout, not an attack, and is ignored; four or more are a worker
        rush and count.
        """
        b = self.bot
        self.threat_position = None
        self.threat_melee = 0.0
        self.threat_flies = False
        if not b.townhalls or not b.enemy_units:
            return 0.0
        halls = [th.position for th in b.townhalls]
        total = melee = 0.0
        sx = sy = 0.0
        n = on_foot = 0
        workers = []
        for e in b.enemy_units:
            if e.is_snapshot or not e.can_attack:
                continue
            if not any(e.position.distance_to(h) < radius for h in halls):
                continue
            if e.type_id in _ENEMY_WORKERS:
                workers.append(e)
                continue
            cost = self._supply_cost(e)
            total += cost
            if e.type_id in _SCVS_CAN_FIGHT:
                melee += cost
            sx += e.position.x
            sy += e.position.y
            n += 1
            on_foot += not e.is_flying
        if len(workers) >= _WORKER_RUSH_COUNT:
            for e in workers:
                total += 1.0
                melee += 1.0
                sx += e.position.x
                sy += e.position.y
                n += 1
        if n:
            self.threat_position = Point2((sx / n, sy / n))
            self.threat_flies = not on_foot and len(workers) < _WORKER_RUSH_COUNT
        self.threat_melee = melee
        return total

    def _hidden_threat(self, hurt: list, army: list) -> bool:
        """Is something we cannot target hurting us? Sets ``scan_target``.

        Two signs. A cloaked unit shows as a shimmer the API reports but
        nothing can shoot; one of those next to our army or a base is a target
        for a scan. A burrowed unit is not reported at all, so the only sign is
        its damage: our units losing health with no targetable enemy in range.
        """
        b = self.bot
        self.scan_target = None
        enemies = b.enemy_units

        cloaked = [
            e for e in enemies
            if not e.can_be_attacked and not e.is_snapshot and e.type_id not in _HARMLESS_CLOAKED
        ] if enemies else []
        if cloaked:
            self._cloak_tech_seen = True
            halls = [t.position for t in b.townhalls]
            ours = [u.position for u in army]
            best = _CLOAK_NEAR_ARMY
            for e in cloaked:
                p = e.position
                near = min(
                    [p.distance_to(h) - (_CLOAK_NEAR_BASE - _CLOAK_NEAR_ARMY) for h in halls]
                    + [p.distance_to(o) for o in ours],
                    default=best,
                )
                if near < best:
                    best, self.scan_target = near, p

        now = b.time
        if hurt:
            # Stimpack costs health too; that is not an attack.
            hurt = [u for u in hurt if not (u.buffs & _STIM_BUFFS)]
        if hurt:
            seen = [e.position for e in enemies if e.can_be_attacked and not e.is_snapshot]
            seen.extend(s.position for s in b.enemy_structures)
            spots = np.array([(u.position.x, u.position.y) for u in hurt], dtype=np.float32)
            if seen:
                foes = np.array([(p.x, p.y) for p in seen], dtype=np.float32)
                gap = spots[:, None, :] - foes[None, :, :]
                spots = spots[np.hypot(gap[..., 0], gap[..., 1]).min(axis=1) >= _ATTACKER_RANGE]
            self._ghost_hits.extend((now, float(x), float(y)) for x, y in spots)
        if self._ghost_hits:
            self._ghost_hits = [h for h in self._ghost_hits if now - h[0] <= _GHOST_HIT_SECONDS]
            if (
                len(self._ghost_hits) >= _GHOST_HITS_TO_SCAN
                and self._ghost_hits[-1][0] - self._ghost_hits[0][0] >= _GHOST_HIT_SPAN
            ):
                self._cloak_tech_seen = True
                if self.scan_target is None:
                    n = len(self._ghost_hits)
                    self.scan_target = Point2(
                        (sum(h[1] for h in self._ghost_hits) / n,
                         sum(h[2] for h in self._ghost_hits) / n)
                    )
        return self.scan_target is not None

    def enemy_in_our_base(self, radius: float = 25.0) -> bool:
        """Any enemy fighting unit near one of our townhalls."""
        return self.base_threat(radius) > 0.0

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------

    async def execute(self, intents: list[Intent], state: MacroState) -> None:
        """Issue one order per intent, in priority order.

        A failure never ends the match: an intent that cannot be placed this
        frame will simply be re-proposed next frame. Each kind is printed once,
        so that a fault in our own code does not go unnoticed.
        """
        try:
            self._muster(intents.count(Intent.MILITIA))
        except Exception as exc:
            self._report("militia", exc)
        try:
            self._walk()
        except Exception as exc:
            self._report("scouting", exc)
        try:
            self._follow_visitors()
        except Exception as exc:
            self._report("following visitors", exc)
        for intent in intents:
            try:
                await self._execute_one(intent, state)
            except Exception as exc:
                # A single failed order must never forfeit the game.
                self._report(intent.name, exc)

    def _report(self, part: str, exc: Exception) -> None:
        """Print a failure the first time this part fails in this way."""
        kind = (part, type(exc).__name__)
        if kind not in self._reported:
            self._reported.add(kind)
            print(f"MACRO: {part} failed, the game goes on", flush=True)
            traceback.print_exception(exc)

    async def _execute_one(self, intent: Intent, state: MacroState) -> None:
        b = self.bot

        if intent is Intent.TRAIN_WORKER:
            for th in b.townhalls.ready.idle:
                if th.tag not in self._claimed and b.can_afford(U.SCV):
                    th.train(U.SCV)
                    self._claimed.add(th.tag)
                    return

        elif intent is Intent.UPGRADE_ORBITAL:
            for cc in b.townhalls(U.COMMANDCENTER).ready.idle:
                if cc.tag not in self._claimed and b.can_afford(U.ORBITALCOMMAND):
                    cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND, subtract_cost=True)
                    self._claimed.add(cc.tag)
                    return

        elif intent is Intent.CALL_MULE:
            self._call_mule()

        elif intent is Intent.SCAN:
            self._scan()

        elif intent is Intent.SCAN_ARMY:
            spots = self._army_spots()
            self._scan(spots[self._army_scans % len(spots)])
            self._army_scans += 1

        elif intent is Intent.BUILD_SUPPLY:
            await self._build_at(U.SUPPLYDEPOT, await self._depot_site())

        elif intent in (
            Intent.BUILD_BARRACKS,
            Intent.BUILD_FACTORY,
            Intent.BUILD_STARPORT,
            Intent.BUILD_ENGINEERING_BAY,
            Intent.BUILD_ARMORY,
            Intent.BUILD_FUSION_CORE,
            Intent.BUILD_GHOST_ACADEMY,
            Intent.BUILD_SENSOR_TOWER,
        ):
            building = {
                Intent.BUILD_BARRACKS: U.BARRACKS,
                Intent.BUILD_FACTORY: U.FACTORY,
                Intent.BUILD_STARPORT: U.STARPORT,
                Intent.BUILD_ENGINEERING_BAY: U.ENGINEERINGBAY,
                Intent.BUILD_ARMORY: U.ARMORY,
                Intent.BUILD_FUSION_CORE: U.FUSIONCORE,
                Intent.BUILD_GHOST_ACADEMY: U.GHOSTACADEMY,
                Intent.BUILD_SENSOR_TOWER: U.SENSORTOWER,
            }[intent]
            await self._build_at(building, await self._production_site(building))

        elif intent is Intent.UPGRADE_PLANETARY:
            for cc in b.structures(U.COMMANDCENTER).ready.idle:
                if cc.tag not in self._claimed and b.can_afford(U.PLANETARYFORTRESS):
                    cc(AbilityId.UPGRADETOPLANETARYFORTRESS_PLANETARYFORTRESS, subtract_cost=True)
                    self._claimed.add(cc.tag)
                    break

        elif intent is Intent.BUILD_PROXY_BARRACKS:
            await self._build_proxy(U.BARRACKS)

        elif intent is Intent.BUILD_BUNKER:
            await self._build_at(U.BUNKER, await self._bunker_site())

        elif intent is Intent.BUILD_MISSILE_TURRET:
            await self._build_at(U.MISSILETURRET, await self._turret_site())

        elif intent is Intent.BUILD_REFINERY:
            self._build_refinery()

        elif intent is Intent.EXPAND:
            if b.can_afford(U.COMMANDCENTER):
                await self._expand()

        elif intent is Intent.BUILD_TECHLAB:
            self._build_addon(U.BARRACKS, U.BARRACKSTECHLAB, self._rax_kind, self._rax_free)
        elif intent is Intent.BUILD_REACTOR:
            self._build_addon(U.BARRACKS, U.BARRACKSREACTOR, self._rax_kind, self._rax_free)
        elif intent is Intent.BUILD_FACTORY_TECHLAB:
            self._build_addon(U.FACTORY, U.FACTORYTECHLAB, self._factory_kind, self._factory_free)
        elif intent is Intent.BUILD_FACTORY_REACTOR:
            self._build_addon(U.FACTORY, U.FACTORYREACTOR, self._factory_kind, self._factory_free)

        elif intent is Intent.RESEARCH_STIMPACK:
            self._research(U.BARRACKSTECHLAB, UpgradeId.STIMPACK)
        elif intent is Intent.RESEARCH_COMBAT_SHIELD:
            self._research(U.BARRACKSTECHLAB, UpgradeId.SHIELDWALL)
        elif intent is Intent.RESEARCH_CONCUSSIVE:
            self._research(U.BARRACKSTECHLAB, UpgradeId.PUNISHERGRENADES)
        elif intent is Intent.RESEARCH_INFANTRY_WEAPONS:
            if state.infantry_weapons_level < 3:
                self._research(U.ENGINEERINGBAY, _WEAPONS[state.infantry_weapons_level])
        elif intent is Intent.RESEARCH_INFANTRY_ARMOR:
            if state.infantry_armor_level < 3:
                self._research(U.ENGINEERINGBAY, _ARMOR[state.infantry_armor_level])

        elif intent is Intent.RESEARCH_VEHICLE_WEAPONS:
            if state.vehicle_weapons_level < 3:
                self._research(U.ARMORY, _VEHICLE_WEAPONS[state.vehicle_weapons_level])
        elif intent is Intent.RESEARCH_VEHICLE_ARMOR:
            if state.vehicle_armor_level < 3:
                self._research(U.ARMORY, _VEHICLE_ARMOR[state.vehicle_armor_level])

        elif intent is Intent.TRAIN_TANK:
            self._train_from_factory(U.SIEGETANK, ("techlab",))
        elif intent is Intent.TRAIN_THOR:
            self._train_from_factory(U.THOR, ("techlab",))
        elif intent is Intent.TRAIN_HELLION:
            unit = U.HELLIONTANK if state.armories else U.HELLION
            self._train_from_factory(unit, ("reactor", "bare"))
        elif intent is Intent.TRAIN_WIDOWMINE:
            self._train_from_factory(U.WIDOWMINE, ("reactor", "bare", "techlab"))
        elif intent is Intent.TRAIN_CYCLONE:
            self._train_from_factory(U.CYCLONE, ("techlab",))

        elif intent is Intent.BUILD_STARPORT_TECHLAB:
            self._build_addon(U.STARPORT, U.STARPORTTECHLAB, self._port_kind, self._port_free)
        elif intent is Intent.BUILD_STARPORT_REACTOR:
            self._build_addon(U.STARPORT, U.STARPORTREACTOR, self._port_kind, self._port_free)
        elif intent is Intent.TRAIN_RAVEN:
            self._train_from(U.STARPORT, U.RAVEN, ("techlab",), self._port_kind, self._port_free)
        elif intent is Intent.TRAIN_BANSHEE:
            self._train_from(U.STARPORT, U.BANSHEE, ("techlab",), self._port_kind, self._port_free)
        elif intent is Intent.TRAIN_BATTLECRUISER:
            self._train_from(U.STARPORT, U.BATTLECRUISER, ("techlab",), self._port_kind, self._port_free)
        elif intent in (Intent.TRAIN_MEDIVAC, Intent.TRAIN_VIKING, Intent.TRAIN_LIBERATOR):
            unit = {
                Intent.TRAIN_VIKING: U.VIKINGFIGHTER,
                Intent.TRAIN_MEDIVAC: U.MEDIVAC,
                Intent.TRAIN_LIBERATOR: U.LIBERATOR,
            }[intent]
            self._train_from(U.STARPORT, unit, ("reactor", "bare", "techlab"), self._port_kind, self._port_free)

        elif intent is Intent.TRAIN_MARAUDER:
            self._train_from_barracks(U.MARAUDER, ("techlab",))
        elif intent is Intent.TRAIN_GHOST:
            self._train_from_barracks(U.GHOST, ("techlab",))
        elif intent is Intent.TRAIN_REAPER:
            self._train_from_barracks(U.REAPER, ("reactor", "bare", "techlab"))
        elif intent is Intent.TRAIN_MARINE:
            # Reactors first so Tech Labs stay free for Marauders.
            self._train_from_barracks(U.MARINE, ("reactor", "bare", "techlab"))

        elif intent is Intent.SCOUT:
            self._scout()
        elif intent is Intent.HOLD_TOWER:
            self._assign_tower_holder()
        elif intent is Intent.SCOUT_MAP:
            self._assign_map_scout()

    def _build_addon(self, building: UnitTypeId, addon: UnitTypeId, kinds: dict, free: dict) -> None:
        b = self.bot
        for host in b.structures(building).ready:
            if (
                kinds.get(host.tag) == "bare"
                and free.get(host.tag, 0) > 0
                and host.tag not in self._addon_blocked
                and b.can_afford(addon)
            ):
                host.build(addon)
                free[host.tag] = 0
                self._addon_attempts[host.tag] += 1
                if self._addon_attempts[host.tag] >= _ADDON_ATTEMPTS:
                    self._addon_blocked.add(host.tag)
                return

    def _train_from_barracks(self, unit: UnitTypeId, kinds: tuple[str, ...]) -> None:
        self._train_from(U.BARRACKS, unit, kinds, self._rax_kind, self._rax_free)

    def _train_from_factory(self, unit: UnitTypeId, kinds: tuple[str, ...]) -> None:
        self._train_from(U.FACTORY, unit, kinds, self._factory_kind, self._factory_free)

    def _train_from(self, building: UnitTypeId, unit: UnitTypeId, kinds: tuple[str, ...],
                    kind_of: dict, free: dict) -> None:
        b = self.bot
        if not b.can_afford(unit):
            return
        hosts = b.structures(building).ready
        for kind in kinds:
            for host in hosts:
                if kind_of.get(host.tag) == kind and free.get(host.tag, 0) > 0:
                    host.train(unit)
                    free[host.tag] -= 1
                    return

    def _research(self, building: UnitTypeId, upgrade: UpgradeId) -> None:
        b = self.bot
        if not b.can_afford(upgrade):
            return
        for lab in b.structures(building).ready.idle:
            if lab.tag not in self._claimed:
                lab(RESEARCH_ABILITY[upgrade], subtract_cost=True)
                self._claimed.add(lab.tag)
                return

    def _mined_out(self, townhalls) -> int:
        """Bases that will be out of minerals before a replacement started now
        is mining."""
        fields = self.bot.mineral_field
        return sum(
            sum(m.mineral_contents for m in fields.closer_than(10.0, th)) < _MINED_OUT_BELOW
            for th in townhalls
        )

    async def _expand(self) -> None:
        b = self.bot
        if b.townhalls.amount < 2:
            await b.expand_now()
            return
        now = float(b.time)
        for site in await self._base_sites():
            spot = Point2((site.x, site.y))
            if not await b.can_place_single(U.COMMANDCENTER, spot):
                continue
            worker = b.select_build_worker(spot)
            if worker is None:
                return
            worker.build(U.COMMANDCENTER, spot)
            self._base_tries.setdefault((site.x, site.y), []).append(now)
            return

    async def _base_sites(self) -> list[Site]:
        """Spots for another base, best first."""
        b = self.bot
        free = [
            p for p in b.expansion_locations_list
            if not any(th.distance_to(p) < b.EXPANSION_GAP_THRESHOLD for th in b.townhalls)
        ]
        if not free:
            return []
        paths = await b.client.query_pathings([[b.game_info.player_start_location, p] for p in free])
        enemy_start = b.enemy_start_locations[0] if b.enemy_start_locations else b.game_info.map_center
        sites: list[Site] = []
        for p, d in zip(free, paths):
            if not d:
                continue
            near_m = b.mineral_field.closer_than(10.0, p)
            is_rich = any("RICH" in m.type_id.name.upper() for m in near_m)
            sites.append(
                Site(
                    p.x, p.y, d, near_m.amount,
                    enemy_dist=float(p.distance_to(enemy_start)),
                    rich=is_rich,
                )
            )
        return rank_sites(sites, self._enemy_spots(), self._base_tries, float(b.time))

    def _enemy_spots(self) -> list[tuple[float, float]]:
        b = self.bot
        return [
            (u.position.x, u.position.y)
            for u in (*b.enemy_structures, *b.enemy_units)
            if u.is_structure or u.can_attack_ground
        ]

    async def mine(self) -> None:
        """Give SCVs that ``distribute_workers`` leaves standing something to do.

        It only knows patches next to a finished base. Once those are gone the
        SCVs mine at the spot of the next base and carry the minerals home, and
        come back when a base has room again.
        """
        b = self.bot
        halls = b.townhalls.ready
        if not halls or not b.mineral_field:
            return
        busy = self._busy()
        home = {
            m.tag: th for th in halls for m in b.mineral_field.closer_than(10.0, th)
        }
        far = {m.tag for m in b.mineral_field} - set(home)
        away = [
            w for w in b.workers
            if w.tag not in busy and w.is_gathering and w.order_target in far
        ]
        for th in halls:
            patches = [m for m in b.mineral_field if home.get(m.tag) is th]
            for _ in range(-th.surplus_harvesters if patches else 0):
                if not away:
                    break
                worker = min(away, key=lambda w: (w.distance_to(th), w.tag))
                away.remove(worker)
                worker.gather(max(patches, key=lambda m: m.mineral_contents))
        idle = [w for w in b.workers.idle if w.tag not in busy]
        if home and idle:
            # Wake idle workers toward the most under-saturated active base (skipping
            # mined-out bases with 0 remaining patches), pairing 2-per-close-patch.
            active_halls = [th for th in halls if any(home.get(m.tag) is th for m in b.mineral_field)]
            under = sorted(
                active_halls or halls,
                key=lambda th: sum(1 for w in b.workers if w.distance_to(th) < 12.0) - th.ideal_harvesters,
            )
            target_hall = under[0]
            patches = [m for m in b.mineral_field if home.get(m.tag) is target_hall]
            if patches:
                patch_by_tag = {m.tag: m for m in patches}
                hx, hy = target_hall.position.x, target_hall.position.y
                patch_tuples = [
                    (m.tag, (m.position.x, m.position.y), math.dist((hx, hy), (m.position.x, m.position.y)))
                    for m in patches
                ]
                plan = mining.assign_patches(
                    [(w.tag, (w.position.x, w.position.y)) for w in idle], patch_tuples, cap=2
                )
                for worker in idle:
                    worker.gather(patch_by_tag.get(plan.get(worker.tag), max(patches, key=lambda m: m.mineral_contents)))
        self._balance_minerals(halls, home, busy)
        if home or not idle:
            return
        sites = await self._base_sites()
        if not sites:
            return
        patches = b.mineral_field.closer_than(10.0, Point2((sites[0].x, sites[0].y)))
        for i, worker in enumerate(idle):
            worker.gather(patches[i % patches.amount])

    @staticmethod
    def _targets_any(worker, tags: set[int]) -> bool:
        if getattr(worker, "order_target", None) in tags:
            return True
        for order in getattr(worker, "orders", ()) or ():
            if getattr(order, "target", None) in tags:
                return True
        return False

    def _balance_minerals(self, halls, home: dict, busy: set[int]) -> None:
        """Transfer excess mineral SCVs from oversaturated/mined-out bases to
        under-saturated bases. Needed because ``hurry_miners`` puts SCVs on a
        2-order move+smart queue, hiding ``order_target`` from ``surplus_harvesters``.

        Counts all mineral harvesters assigned to each base (including returning
        minerals or en-route to that base's patches), while only pulling local
        non-carrying miners so workers never oscillate between bases.
        """
        if len(halls) < 2:
            return
        b = self.bot
        count_by_hall: dict[int, int] = {th.tag: 0 for th in halls}
        pool_by_hall: dict[int, list] = {th.tag: [] for th in halls}
        gas_tags = {g.tag for g in getattr(b, "gas_buildings", ())}
        for w in b.workers:
            if w.tag in busy or w.is_constructing_scv:
                continue
            if getattr(w, "is_carrying_vespene", False) or (gas_tags and self._targets_any(w, gas_tags)):
                continue
            assigned_th = None
            for order in getattr(w, "orders", ()) or ():
                tgt = getattr(order, "target", None)
                if tgt in home:
                    assigned_th = home[tgt]
                    break
            if assigned_th is None and getattr(w, "order_target", None) in home:
                assigned_th = home[w.order_target]
            if assigned_th is None:
                nearest = min(halls, key=lambda h: w.distance_to(h))
                if w.distance_to(nearest) < 12.0 and (
                    getattr(w, "is_carrying_minerals", False) or w.is_idle
                ):
                    assigned_th = nearest
            if assigned_th is not None:
                count_by_hall[assigned_th.tag] += 1
                if not w.is_carrying_resource and w.distance_to(assigned_th) < 12.0:
                    pool_by_hall[assigned_th.tag].append(w)
        donors = [
            (th, pool_by_hall[th.tag], count_by_hall[th.tag] - th.ideal_harvesters)
            for th in halls
            if count_by_hall[th.tag] > th.ideal_harvesters and pool_by_hall[th.tag]
        ]
        receivers = [
            (th, th.ideal_harvesters - count_by_hall[th.tag])
            for th in halls
            if th.ideal_harvesters > count_by_hall[th.tag]
        ]
        if not donors or not receivers:
            return
        for r_hall, need in receivers:
            patches = [m for m in b.mineral_field if home.get(m.tag) is r_hall]
            if not patches:
                continue
            hx, hy = r_hall.position.x, r_hall.position.y
            ordered = sorted(patches, key=lambda m: (math.dist((hx, hy), (m.position.x, m.position.y)), -m.mineral_contents))
            pi = 0
            for i in range(len(donors)):
                if need <= 0:
                    break
                d_hall, pool, surplus = donors[i]
                take = min(need, surplus, len(pool))
                for _ in range(take):
                    w = pool.pop()
                    w.gather(ordered[pi % len(ordered)])
                    pi += 1
                    need -= 1
                    surplus -= 1
                donors[i] = (d_hall, pool, surplus)

    def fill_refineries(self) -> None:
        """Keep exactly three SCVs in every active refinery (pull >3, fill <3).

        ``distribute_workers`` only sends the ones a townhall has too many of,
        and an SCV on a ``hurry_miners`` move+smart queue has ``order_target``
        set to a ``Point2``, so we inspect the full order queue and also pull
        excess workers off 4/3 refineries so another refinery is never left at 2/3.
        """
        b = self.bot
        busy = self._busy()
        fields = {m.tag for m in b.mineral_field}
        # 1. Pull excess SCVs off over-assigned (e.g. 4/3) refineries first
        for g in b.gas_buildings.ready:
            excess = g.surplus_harvesters
            if excess <= 0:
                continue
            on_gas = [
                w for w in b.workers
                if w.tag not in busy
                and self._targets_any(w, {g.tag})
                and not getattr(w, "is_carrying_vespene", False)
            ]
            near_minerals = b.mineral_field.closer_than(12.0, g) or b.mineral_field
            for w in on_gas[:excess]:
                if near_minerals:
                    w.gather(near_minerals.closest_to(w))
        # 2. Fill under-assigned (<3/3) refineries from mineral miners (incl. hurried ones)
        miners = [
            w for w in b.workers
            if w.tag not in busy
            and not getattr(w, "is_constructing_scv", False)
            and self._targets_any(w, fields)
            and not w.is_carrying_resource
        ]
        capped_gas = sum(min(3, g.assigned_harvesters) for g in b.gas_buildings)
        spare = b.workers.amount - capped_gas - _ON_MINERALS_FIRST
        for g in b.gas_buildings.ready:
            if not g.has_vespene or g.surplus_harvesters >= 0:
                continue
            for _ in range(min(-g.surplus_harvesters, max(0, spare), len(miners))):
                worker = min(miners, key=lambda w: (w.distance_to(g), w.tag))
                miners.remove(worker)
                spare -= 1
                worker.gather(g)

    def split_opening_workers(self) -> None:
        """Frame-0 worker split: assign all 12 starting SCVs onto the 8 patches,
        filling near patches to 2 workers first."""
        b = self.bot
        halls = b.townhalls.ready
        if not halls or not b.workers or not b.mineral_field:
            return
        hall = halls.first
        hx, hy = hall.position.x, hall.position.y
        near_fields = b.mineral_field.closer_than(10.0, hall)
        if not near_fields:
            return
        by_tag = {m.tag: m for m in near_fields}
        patches = [
            (m.tag, (m.position.x, m.position.y), math.dist((hx, hy), (m.position.x, m.position.y)))
            for m in near_fields
        ]
        workers = [(w.tag, (w.position.x, w.position.y)) for w in b.workers]
        plan = mining.assign_patches(workers, patches, cap=2)
        for w in b.workers:
            target = by_tag.get(plan.get(w.tag))
            if target is not None:
                w.gather(target)

    def hurry_miners(self) -> None:
        """Keep SCVs from braking on the last steps to minerals and townhall.

        Minerals only: an SCV told to walk with gas in its hands does not go
        back to its refinery afterwards.
        """
        b = self.bot
        halls = [((th.position.x, th.position.y), th) for th in b.townhalls.ready]
        if not halls or not self.fast_mining:
            return
        edges = self._mining_edges(halls)
        busy = self._busy()
        home_minerals = [m for _, m in edges.values()]
        fallback_minerals = home_minerals or list(getattr(b, "mineral_field", ()))
        empty_gas = {
            g.tag for g in getattr(b, "gas_buildings", ()) if not getattr(g, "has_vespene", True)
        }
        for w in b.workers:
            if w.tag in busy:
                continue
            if not w.orders or (empty_gas and w.order_target in empty_gas):
                target_m = self._pick_best_mineral(w, halls, edges, fallback_minerals)
                if getattr(w, "is_carrying_resource", False):
                    w.return_resource()
                    if target_m is not None:
                        w.gather(target_m, queue=True)
                elif target_m is not None:
                    w.gather(target_m)
                continue
            if len(w.orders) != 1:
                continue
            at = (w.position.x, w.position.y)
            if w.is_carrying_minerals and w.is_returning:
                where, goal = min(halls, key=lambda h: math.dist(at, h[0]))
                spot = mining.to_hall(at, where, goal.radius, w.radius)
            elif w.order_target in edges and w.is_gathering:
                edge, goal = edges[w.order_target]
                spot = mining.run_to(at, edge)
            else:
                continue
            if spot is not None:
                w.move(Point2(spot))
                w.smart(goal, queue=True)

    @staticmethod
    def _pick_best_mineral(worker, halls: list, edges: dict, fallback_minerals: list):
        """Pick a mineral patch at the most under-saturated ready townhall
        (preferring closer ones on ties) so woken idle SCVs fill 3rd/4th bases
        instead of piling onto an oversaturated Main."""
        if not fallback_minerals:
            return None
        under = [
            th for _, th in halls
            if getattr(th, "ideal_harvesters", 0) > 0
            and getattr(th, "assigned_harvesters", 0) < getattr(th, "ideal_harvesters", 0)
        ]
        if under:
            at = (worker.position.x, worker.position.y)
            best_th = min(
                under,
                key=lambda th: (
                    th.assigned_harvesters - th.ideal_harvesters,
                    math.dist(at, (th.position.x, th.position.y)),
                ),
            )
            bx, by = best_th.position.x, best_th.position.y
            near = [
                m for _, m in edges.values()
                if math.hypot(m.position.x - bx, m.position.y - by) < 10.0
            ]
            if near:
                return max(
                    near,
                    key=lambda m: (
                        getattr(m, "mineral_contents", 0),
                        -math.hypot(m.position.x - bx, m.position.y - by),
                    ),
                )
        at = (worker.position.x, worker.position.y)
        return min(fallback_minerals, key=lambda m: math.dist(at, (m.position.x, m.position.y)))

    def _mining_edges(self, halls: list) -> dict:
        """For each mineral field at a base of ours, where to run and the live
        current-step field Unit. Edge geometry is cached until a field or
        townhall comes or goes, while the Unit handle is always refreshed."""
        fields = self.bot.mineral_field
        live = {m.tag: m for m in fields}
        key = (frozenset(live), frozenset(th.tag for _, th in halls))
        if key != self._edges_for:
            spots = {m.tag: (m.position.x, m.position.y) for m in fields}
            self._edges = {}
            for m in fields:
                at = spots[m.tag]
                hall = min((where for where, _ in halls), key=lambda where: math.dist(at, where))
                if math.dist(at, hall) < 10.0:
                    around = [p for p in spots.values() if math.dist(at, p) < 3.0]
                    self._edges[m.tag] = mining.field_edge(at, hall, around)
            self._edges_for = key
        return {tag: (edge, live[tag]) for tag, edge in self._edges.items() if tag in live}

    def evacuate(self, danger: float) -> None:
        """Take the SCVs out of a base that is being overrun. Every step, as
        ``distribute_workers`` knows no better than to send them back."""
        b = self.bot
        halls = {th.tag: th for th in b.townhalls.ready}
        if len(halls) < 2:
            return
        foes = [
            e for e in b.enemy_units
            if e.can_attack_ground and not e.is_snapshot and e.type_id not in _ENEMY_WORKERS
        ]
        army = [u for u in b.units if u.can_attack and u.type_id != U.SCV] if foes else []
        at = lambda units, th: sum(
            self._supply_cost(u) for u in units if u.distance_to(th) < _BASE_UNDER_FIRE
        )
        lost = self._evacuation.update(
            {tag: (at(foes, th), at(army, th)) for tag, th in halls.items()}, float(b.time), danger
        )
        if not lost:
            return
        safe = [th for tag, th in halls.items() if tag not in lost]
        patches = [m for th in safe for m in b.mineral_field.closer_than(10.0, th)]
        if not patches:
            return
        there = {m.tag for m in patches}
        busy = self._busy()
        for worker in b.workers:
            if worker.tag in busy or worker.order_target in there:
                continue
            if any(worker.distance_to(halls[tag]) < _MINING_RADIUS for tag in lost):
                worker.gather(min(patches, key=lambda m: (worker.distance_to(m), m.tag)))

    def _call_mule(self) -> None:
        b = self.bot
        fields = [
            m
            for th in b.townhalls.ready
            for m in b.mineral_field.closer_than(10.0, th)
        ]
        if not fields:
            return
        target = max(fields, key=lambda m: m.mineral_contents)
        for oc in b.townhalls(U.ORBITALCOMMAND).ready:
            if oc.tag not in self._claimed and oc.energy >= 50:
                oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, target)
                self._claimed.add(oc.tag)
                return

    def _army_spots(self) -> list[Point2]:
        """Where their army may be standing, the likeliest first."""
        b = self.bot
        home, enemy = b.start_location, b.enemy_start_locations[0]
        first = self._army_seen_near or home.towards(enemy, home.distance_to(enemy) * _FRONT)
        bases = [t.position for t in b.enemy_structures if t.type_id.name in TOWNHALLS]
        front = min(bases, key=lambda p: p.distance_to(home), default=None)
        if front is None or front.distance_to(enemy) < 5.0:
            front = self.enemy_natural or enemy
        return [first, front]

    def _scan(self, target: Optional[Point2] = None) -> None:
        target = target or self.scan_target
        if target is None:
            # Nothing hidden: this is a look at what the enemy is making. Their
            # main, where the tech is, and natural in turn; the army stands
            # near one of them.
            spots = [p for p in (self.bot.enemy_start_locations[0], self.enemy_natural) if p]
            target = spots[self._recon_scans % len(spots)]
            self._recon_scans += 1
        for oc in self.bot.townhalls(U.ORBITALCOMMAND).ready:
            if oc.tag not in self._claimed and oc.energy >= 50:
                oc(AbilityId.SCANNERSWEEP_SCAN, target)
                self._claimed.add(oc.tag)
                self._ghost_hits.clear()
                return

    def _build_refinery(self) -> None:
        b = self.bot
        if not b.can_afford(U.REFINERY):
            return
        for th in b.townhalls.ready:
            for geyser in b.vespene_geyser.closer_than(10.0, th):
                key = (geyser.position.x, geyser.position.y)
                if b.gas_buildings.closer_than(1.0, geyser) or self._site_taken(key):
                    continue
                worker = b.select_build_worker(geyser.position)
                if worker:
                    worker.build_gas(geyser)
                    self._recent_sites[key] = b.time
                    return

    def _scout(self) -> None:
        """Send one worker round the enemy's natural and main, once.

        A worker rather than a Marine: it has to leave before there is one, and
        Marines are needed at home for defence.
        """
        b = self.bot
        if self._scout_sent or not b.workers or not b.enemy_start_locations:
            return
        worker = self._free_worker(b.enemy_start_locations[0])
        if worker is None:
            return
        enemy = b.enemy_start_locations[0]
        natural = self.enemy_natural or enemy
        entry = (natural.x, natural.y)
        main = [p for p in ring((enemy.x, enemy.y), 11.0, entry) if self._walkable(p)]
        # The natural last as well: whether a base has gone down there by then
        # is what tells an expansion from an attack.
        self._walkers[worker.tag] = Route([entry, *main, entry, *main[:3], entry], arrive=4.0)
        self._scout_sent = True

    def _patrol(self) -> None:
        """Walk one worker round our own main and natural, looking for what the
        enemy may be building there."""
        b = self.bot
        worker = self._free_worker(b.start_location)
        if worker is None:
            return
        home = b.start_location
        front = b.game_info.map_center
        route = []
        if self.own_natural is not None:
            n = self.own_natural
            route += ring((n.x, n.y), 13.0, (front.x, front.y), 6)
        route += ring((home.x, home.y), 17.0, (front.x, front.y))
        self._walkers[worker.tag] = Route(
            [p for p in route if self._walkable(p)], arrive=4.0, first_limit=20.0
        )
        self._patrol_sent = True

    def _walkable(self, p: tuple[float, float]) -> bool:
        area = self.bot.game_info.playable_area
        return (
            area.x + 1 < p[0] < area.x + area.width - 1
            and area.y + 1 < p[1] < area.y + area.height - 1
            and self.bot.in_pathing_grid(Point2(p))
        )

    def _busy(self) -> set[int]:
        """SCVs with an errand, which are not to be sent mining."""
        return (
            set(self._walkers) | set(self._followers) | set(self._militia)
            | set(self._proxy_builders) | set(self._repairing) | self._crew
        )

    def _free_worker(self, near: Point2, health: float = 0.0):
        """A worker that is mining, not carrying anything if there is one."""
        busy = self._busy()
        free = [
            w for w in self.bot.workers
            if w.tag not in busy and not w.is_constructing_scv and (w.is_gathering or w.is_idle)
            and w.health >= health
        ]
        if not free:
            return None
        return min(free, key=lambda w: (w.is_carrying_resource, w.distance_to(near), w.tag))

    def _walk(self) -> None:
        """Move the scout, the patrol and the proxy builders along."""
        b = self.bot
        now = float(b.time)
        if (
            not self._patrol_sent
            and self.opening is Opening.PROXY
            and self.proxy_target is None
            and now >= _PATROL_FROM_SECONDS
        ):
            self._patrol()
        if self.proxy_builders_wanted and self.proxy_site and now >= _PROXY_WALK_SECONDS:
            if not self._proxy_builders and now < 60.0:
                for _ in range(self.proxy_builders_wanted):
                    worker = self._free_worker(self.proxy_site)
                    if worker is not None:
                        worker.move(self.proxy_site)
                        self._proxy_builders.append(worker.tag)
        if self._proxy_builders and now >= 120.0:
            workers = {w.tag: w for w in b.workers}
            done = [
                t for t in self._proxy_builders
                if t not in workers or not workers[t].is_constructing_scv
            ]
            for t in done:
                self._proxy_builders.remove(t)
            self._stand_down(workers, done)
        if not self._walkers:
            return
        workers = {w.tag: w for w in b.workers}
        for tag, route in list(self._walkers.items()):
            worker = workers.get(tag)
            if worker is None:
                del self._walkers[tag]
                continue
            goal = route.next((worker.position.x, worker.position.y), now)
            hurt = worker.health < _SCOUT_LEAVE_HEALTH
            if goal is None or hurt or now > _SCOUT_HOME_BY:
                del self._walkers[tag]
                self._stand_down(workers, [tag])
                continue
            point = Point2(goal)
            order = worker.order_target
            if not isinstance(order, Point2) or order.distance_to(point) > 1.0:
                worker.move(point)

    async def _build_proxy(self, building: UnitTypeId) -> None:
        b = self.bot
        if self.proxy_site is None or not b.can_afford(building):
            return
        workers = {w.tag: w for w in b.workers}
        self._proxy_builders = [t for t in self._proxy_builders if t in workers]
        free = [
            workers[t] for t in self._proxy_builders if not workers[t].is_constructing_scv
        ]
        near = [w for w in free if w.distance_to(self.proxy_site) < 25.0]
        if free and not near:
            area = getattr(getattr(b, "game_info", None), "playable_area", None)
            route_order = getattr(getattr(getattr(b, "planner", None), "orders", None), "route", "rules")
            use_flank = route_order == "flank" or (route_order == "rules" and True)
            for w in free:
                if w.is_idle or w.is_gathering or w.is_returning:
                    # Route choice (direct vs flank edge_route) is controlled by strategy.onnx.
                    if area is not None and use_flank and w.distance_to(self.proxy_site) > 40.0:
                        pts = edge_route(
                            (w.position.x, w.position.y),
                            (self.proxy_site.x, self.proxy_site.y),
                            (area.x, area.y, area.x + area.width, area.y + area.height),
                        )
                        target = Point2(pts[0]) if w.distance_to(Point2(pts[0])) > 6.0 else (
                            Point2(pts[1]) if len(pts) > 1 else self.proxy_site
                        )
                    else:
                        target = self.proxy_site
                    w.move(target)  # sent back to mine between two buildings
            return  # still walking: do not spend the money at home instead
        site = await b.find_placement(building, self.proxy_site, max_distance=12, placement_step=2)
        if site is None or self._site_taken((site.x, site.y)):
            return
        worker = near[0] if near else b.select_build_worker(site)
        if worker is not None:
            worker.build(building, site)
            self._recent_sites[(site.x, site.y)] = b.time

    # ------------------------------------------------------------------
    # active map vision (tools invoked by macro_tools.onnx)
    # ------------------------------------------------------------------

    def vision_tags(self) -> set[int]:
        """Tags of Marines currently assigned to watch towers or map scouting."""
        tags = set(self._tower_holders)
        if self._map_scout is not None:
            tags.add(self._map_scout)
        return tags

    def _prune_vision(self) -> dict[int, object]:
        alive = {u.tag: u for u in self.bot.units(U.MARINE).ready}
        for tag in list(self._tower_holders):
            if tag not in alive:
                del self._tower_holders[tag]
        if self._map_scout is not None and self._map_scout not in alive:
            self._map_scout = None
            self._map_scout_goal = None
        return alive

    def _unheld_watchtowers(self) -> list[Point2]:
        b = self.bot
        towers = getattr(b, "watchtowers", None)
        if not towers:
            return []
        nearest = sorted(towers, key=lambda t: t.distance_to(b.start_location))[:2]
        assigned = list(self._tower_holders.values())
        unheld: list[Point2] = []
        for tower in nearest:
            pos = tower.position
            if any(pos.distance_to(p) < 2.0 for p in assigned):
                continue
            if any(u.distance_to(pos) < 3.5 for u in b.units):
                continue
            unheld.append(pos)
        return unheld

    def _count_unheld_watchtowers(self) -> int:
        self._prune_vision()
        return len(self._unheld_watchtowers())

    def _map_scout_ready(self, marines: int) -> bool:
        return self._map_scout is None and marines >= 2

    def _pick_spare_marine(self, near: Point2):
        alive = self._prune_vision()
        taken = self.vision_tags()
        raider = getattr(self.bot, "raider", None)
        if raider is not None and getattr(raider, "active", False):
            taken |= set(raider.marines)
        candidates = [u for tag, u in alive.items() if tag not in taken]
        if not candidates:
            return None
        return min(candidates, key=lambda u: u.distance_to(near))

    def _assign_tower_holder(self) -> None:
        unheld = self._unheld_watchtowers()
        if not unheld:
            return
        target = unheld[0]
        marine = self._pick_spare_marine(target)
        if marine is None:
            return
        self._tower_holders[marine.tag] = target
        marine.move(target)

    def _assign_map_scout(self) -> None:
        if self._map_scout is not None:
            return
        marine = self._pick_spare_marine(self.bot.start_location)
        if marine is None:
            return
        self._map_scout = marine.tag
        self._map_scout_goal = None
        self._map_scout_since = float(self.bot.time)

    def maintain_vision(self, lookout, expansions) -> None:
        """Keep assigned watch-tower holders and the map scout on task."""
        alive = self._prune_vision()
        for tag, pos in list(self._tower_holders.items()):
            u = alive[tag]
            if u.distance_to(pos) > 2.5 and u.is_idle:
                u.move(pos)
        if self._map_scout is None or not expansions:
            return
        u = alive[self._map_scout]
        now = float(self.bot.time)
        # Scout survival micro: if an armed enemy unit gets within 10.5 tiles,
        # kite away immediately to preserve the scout and mark the spot scouted.
        threats = [
            e for e in self.bot.enemy_units
            if not e.is_snapshot and e.can_be_attacked and (e.can_attack_ground or e.type_id in {U.BANELING, U.ZEALOT})
            and u.distance_to(e) < 10.5
        ]
        if threats:
            if self._map_scout_goal is not None:
                lookout.mark(self._map_scout_goal, now)
                self._map_scout_goal = None
            tx = sum(e.position.x for e in threats) / len(threats)
            ty = sum(e.position.y for e in threats) / len(threats)
            away = u.position.towards(Point2((tx, ty)), -8.0)
            if self._walkable((away.x, away.y)):
                u.move(away)
            else:
                u.move(self.bot.start_location)
            return
        halls = [th.position for th in self.bot.townhalls]
        spots = [
            p for p in expansions
            if not any(math.hypot(p[0] - h.x, p[1] - h.y) < 10.0 for h in halls)
        ]
        # Always include a move-out watchpoint just outside the enemy natural so
        # a 2-base timing push is spotted the moment it leaves home.
        front_watch: Optional[tuple[float, float]] = None
        if self.enemy_natural is not None:
            watch = self.enemy_natural.towards(self.bot.start_location, 14.0)
            front_watch = (float(watch.x), float(watch.y))
            spots.insert(0, front_watch)
        if not spots:
            return
        goal_limit = getattr(self, "_map_scout_limit", 25.0)
        need_next = self._map_scout_goal is None or (now - self._map_scout_since > goal_limit)
        if not need_next and self._map_scout_goal is not None:
            if math.hypot(u.position.x - self._map_scout_goal[0], u.position.y - self._map_scout_goal[1]) < 6.0:
                lookout.mark(self._map_scout_goal, now)
                need_next = True
        if need_next:
            self._map_scout_goal = lookout.pick((u.position.x, u.position.y), spots, now)
            self._map_scout_since = now
            area = getattr(getattr(self.bot, "game_info", None), "playable_area", None)
            dist_goal = math.hypot(u.position.x - self._map_scout_goal[0], u.position.y - self._map_scout_goal[1])
            is_front = front_watch is not None and math.hypot(
                self._map_scout_goal[0] - front_watch[0],
                self._map_scout_goal[1] - front_watch[1],
            ) < 2.0
            route_order = getattr(getattr(getattr(self.bot, "planner", None), "orders", None), "route", "rules")
            want_flank = (
                not is_front
                and (
                    (route_order == "flank" and dist_goal > 30.0)
                    or (route_order == "rules" and dist_goal > 55.0)
                )
            )
            if area is not None and want_flank:
                hazards = self._enemy_spots()
                if self.bot.enemy_start_locations:
                    es = self.bot.enemy_start_locations[0]
                    hazards.append((es.x, es.y))
                if self.enemy_natural is not None:
                    hazards.append((self.enemy_natural.x, self.enemy_natural.y))
                pts = stealth_route(
                    (u.position.x, u.position.y),
                    self._map_scout_goal,
                    (area.x, area.y, area.x + area.width, area.y + area.height),
                    hazards=hazards,
                )
                if hasattr(self.bot, "in_pathing_grid") and len(pts) > 1:
                    pts = [
                        p for p in pts[:-1]
                        if self.bot.in_pathing_grid(Point2(p))
                    ] + [pts[-1]]
                self._map_scout_route = Route(pts, arrive=5.0, limit=22.0, first_limit=30.0)
                self._map_scout_limit = 45.0
            else:
                self._map_scout_route = Route([self._map_scout_goal], arrive=5.0, limit=30.0, first_limit=30.0)
                self._map_scout_limit = 30.0
        route = getattr(self, "_map_scout_route", None)
        if route is not None:
            nxt = route.next((u.position.x, u.position.y), now)
            if nxt is not None:
                point = Point2(nxt)
                if u.is_idle or not isinstance(u.order_target, Point2) or u.order_target.distance_to(point) > 2.0:
                    u.move(point)
            elif u.is_idle and self._map_scout_goal is not None:
                u.move(Point2(self._map_scout_goal))
        elif u.is_idle and self._map_scout_goal is not None:
            u.move(Point2(self._map_scout_goal))

    def _muster(self, wanted: int) -> None:
        """Keep ``wanted`` SCVs attacking the raiders; send the rest back."""
        if wanted <= 0 and not self._militia:
            return
        b = self.bot
        workers = {w.tag: w for w in b.workers}
        target = self.threat_position
        tearing_down = bool(self._proxy_targets) and self.threat_melee <= 0.0
        if tearing_down:
            target = self.proxy_target
            if self._finish_it:
                wanted = max(wanted, len(self._militia))
        if wanted <= 0 or target is None:
            self._stand_down(workers, list(self._militia))
            return
        self._stand_down(
            workers,
            [
                tag
                for tag in self._militia
                if tag not in workers or workers[tag].health < _MILITIA_LEAVE_HEALTH
            ],
        )
        now = b.time
        need = wanted - len(self._militia)
        if need > 0:
            self._militia_calls = [
                t for t in self._militia_calls if now - t < _MILITIA_RECRUIT_WINDOW
            ]
            need = min(need, _MILITIA_RECRUIT_LIMIT - len(self._militia_calls))
        if need > 0:
            busy = self._busy()
            recruits = sorted(
                (
                    w
                    for w in workers.values()
                    if w.tag not in busy
                    and not w.is_constructing_scv
                    and w.health >= _MILITIA_JOIN_HEALTH
                ),
                key=lambda w: w.distance_to(target),
            )
            for w in recruits[:need]:
                self._militia[w.tag] = -_MILITIA_REORDER_SECONDS
                self._militia_calls.append(now)
        elif need < 0:
            far = sorted(self._militia, key=lambda t: -workers[t].distance_to(target))
            self._stand_down(workers, far[:-need])
        chase: dict[int, object] = {}
        if self.threat_melee <= 0.0:
            for builder in self.proxy_enemy_builders[:2]:
                free = [workers[t] for t in self._militia if t not in chase]
                free.sort(key=lambda w: w.distance_to(builder))
                chase.update((w.tag, builder) for w in free[:_CHASERS_PER_BUILDER])
        goals = self._proxy_targets if tearing_down else [target]
        share = share_out(
            {t: tuple(workers[t].position) for t in self._militia if t not in chase},
            [(g.x, g.y) if isinstance(g, Point2) else tuple(g.position) for g in goals],
            _SCVS_PER_PROXY,
        )
        rushing = [
            e for e in b.enemy_units
            if not e.is_snapshot and e.type_id in _SCVS_CAN_FIGHT | _ENEMY_WORKERS and e.distance_to(target) < 15.0
        ] if self.threat_melee > 0.0 else []
        for tag, last in self._militia.items():
            worker = workers[tag]
            prey = self._weakest_in_reach(worker, rushing)
            if prey is not None:
                if worker.order_target != prey.tag:
                    worker.attack(prey)
                self._militia[tag] = -_MILITIA_REORDER_SECONDS  # on with the rest once it is dead
            elif worker.is_idle or now - last >= _MILITIA_REORDER_SECONDS:
                worker.attack(chase[tag] if tag in chase else goals[share[tag]])
                self._militia[tag] = now

    def _follow_visitors(self) -> None:
        """Put one SCV behind each Protoss Probe that stays in our base early,
        and three on any enemy worker that fights ours.

        What a Probe builds is then seen as it is placed. A Photon Cannon takes
        29 seconds and the SCVs need most of that, so it is the first ten that
        decide.
        """
        b = self.bot
        now = float(b.time)
        workers = {w.tag: w for w in b.workers}
        early = [] if now > _FOLLOW_UNTIL else [
            e for e in b.enemy_units.of_type(_ENEMY_WORKERS)
            if not e.is_snapshot and e.distance_to(b.start_location) < _FOLLOW_WITHIN
        ]
        self._note_fighters(early, workers, now)
        fighting = {
            e.tag for e in early
            if now - self._fighters.get(e.tag, float("-inf")) < _FIGHTER_SECONDS
            and any(e.distance_to(th) < _FIGHTERS_WITHIN for th in b.townhalls)
        }
        visitors = {e.tag: e for e in early if e.type_id is U.PROBE or e.tag in fighting}
        for tag in visitors:
            self._visitors.setdefault(tag, now)
        gone = [
            t for t, e in self._followers.items()
            if t not in workers or e not in visitors or workers[t].health < _MILITIA_LEAVE_HEALTH
        ]
        self._stand_down(workers, [t for t in gone if t in workers])
        for t in gone:
            del self._followers[t]
        for tag, visitor in sorted(visitors.items(), key=lambda v: v[0] not in fighting):
            if tag in fighting:
                wanted, most = _AGAINST_A_FIGHTER, _AGAINST_FIGHTERS_MAX
            else:
                wanted, most = int(now - self._visitors[tag] >= _FOLLOW_AFTER), _FOLLOWERS_MAX
            on_it = [t for t, e in self._followers.items() if e == tag]
            if tag not in fighting and len(on_it) > 1:
                # It ran: one goes on watching it.
                self._stand_down(workers, on_it[1:])
                for t in on_it[1:]:
                    del self._followers[t]
            for _ in range(min(wanted - len(on_it), most - len(self._followers))):
                worker = self._free_worker(visitor.position, _MILITIA_JOIN_HEALTH)
                if worker is None:
                    break
                self._followers[worker.tag] = tag
        brawlers = [e for e in early if e.tag in fighting]
        for t, e in self._followers.items():
            scv = workers[t]
            prey = self._weakest_in_reach(scv, brawlers) or visitors[e]
            if scv.order_target != prey.tag:
                scv.attack(prey)

    @staticmethod
    def _weakest_in_reach(scv, enemies: list):
        """Whom ``scv`` can hit without taking a step, the closest to death."""
        near = [e for e in enemies if scv.distance_to(e) - scv.radius - e.radius < _SCV_REACH]
        return min(near, key=lambda e: (e.health + e.shield, e.tag)) if near else None

    def _note_fighters(self, enemies: list, workers: dict, now: float) -> None:
        """An enemy worker next to an SCV that just lost health is hitting it."""
        for tag, w in workers.items():
            if enemies and w.health < self._worker_health.get(tag, 0.0):
                at = min(enemies, key=w.distance_to)
                if w.distance_to(at) < 2.0:
                    self._fighters[at.tag] = now
        self._worker_health = {tag: w.health for tag, w in workers.items()}

    def _stand_down(self, workers: dict, tags: list[int]) -> None:
        b = self.bot
        for tag in tags:
            self._militia.pop(tag, None)
            worker = workers.get(tag)
            if worker is None:
                continue
            if b.townhalls and b.mineral_field:
                hall = b.townhalls.closest_to(worker)
                worker.gather(b.mineral_field.closest_to(hall))
            else:
                worker.stop()

    # ------------------------------------------------------------------
    # upkeep -- mechanical chores with no decision in them
    # ------------------------------------------------------------------

    def repair(self) -> None:
        """SCVs repair what is damaged near our bases, and a few of them go
        along with the vehicles. Off unless ``repairs`` or ``crew_wanted``."""
        if not self.repairs and self.crew_wanted <= 0:
            if self._repairing or self._crew:
                workers = {w.tag: w for w in self.bot.workers}
                self._stand_down(workers, list(set(self._repairing) | self._crew))
                self._repairing = {}
                self._crew = set()
            return
        b = self.bot
        workers = {w.tag: w for w in b.workers}
        self._crew &= set(workers)
        if b.minerals < 25:
            if self._repairing or self._crew:
                self._stand_down(workers, list(set(self._repairing) | self._crew))
                self._repairing = {}
                self._crew = set()
            return
        halls = b.townhalls.ready
        armed = [e for e in b.enemy_units if not e.is_structure and e.type_id not in _ENEMY_WORKERS]
        home, field = [], []
        for u in [*b.units.of_type(_MECHANICAL), *b.structures.ready]:
            if u.health >= u.health_max:
                continue
            d = Damaged(
                u.tag, u.type_id.name, u.position.x, u.position.y, 1.0 - u.health_percentage,
                building=u.is_structure,
                enemies_near=any(e.distance_to(u) < _REPAIR_ENEMY_NEAR for e in armed),
            )
            if any(u.distance_to(h) < _REPAIR_HOME for h in halls):
                home.append(d)
            elif not u.is_structure:
                field.append(d)
        jobs: dict[int, int] = {}
        if self.repairs:
            taken = self._busy() - set(self._repairing)
            at_home = {
                t: tuple(w.position) for t, w in workers.items()
                if t not in taken and not w.is_constructing_scv
            }
            now = {w: t for w, t in self._repairing.items() if w not in self._crew}
            jobs.update(assign(home, at_home, now, limit=_REPAIRERS_AT_HOME, reach=_REPAIR_REACH))
        anchor = self._call_crew(workers)
        crew = {t: tuple(workers[t].position) for t in self._crew}
        now = {w: t for w, t in self._repairing.items() if w in self._crew}
        jobs.update(assign([*field, *home], crew, now, limit=len(crew), reach=_CREW_REACH))
        targets = {u.tag: u for u in [*b.units, *b.structures]}
        for tag, target in jobs.items():
            if workers[tag].order_target != target:
                workers[tag].repair(targets[target])
        self._stand_down(workers, [t for t in self._repairing if t not in jobs and t not in self._crew])
        self._repairing = jobs
        for tag in list(self._crew - set(jobs)):
            w = workers.get(tag)
            if w is None:
                continue
            if anchor is None:
                self._stand_down(workers, [tag])
                self._crew.discard(tag)
            elif w.order_target != anchor.tag:
                # Re-issue move if idle or not following the anchor vehicle.
                w.move(anchor)

    def _call_crew(self, workers: dict):
        """Keep the crew up to strength; the vehicle they walk behind, if any."""
        b = self.bot
        vehicles = b.units.of_type(set(VEHICLES))
        enough = (
            sum(VEHICLES[v.type_id] for v in vehicles) >= _CREW_FROM_SUPPLY
            and len(workers) >= _CREW_FROM_WORKERS
        )
        if not enough or self.crew_wanted <= 0:
            if self._crew:
                self._stand_down(workers, list(self._crew))
                self._crew = set()
            return None
        if len(self._crew) < self.crew_wanted and b.time - self._crew_called >= _CREW_RECRUIT_SECONDS:
            worker = self._free_worker(b.townhalls.center if b.townhalls else b.start_location)
            if worker is not None:
                self._crew.add(worker.tag)
                self._crew_called = b.time
        return vehicles.closest_to(vehicles.center)

    def upkeep(self) -> None:
        """Lower Depots and resume abandoned construction.

        Raised Depots trap our own units inside the base, and a building whose
        SCV was killed otherwise stays half-built for the rest of the game while
        the planner counts it as pending.
        """
        b = self.bot
        for depot in b.structures(U.SUPPLYDEPOT).ready:
            depot(AbilityId.MORPH_SUPPLYDEPOT_LOWER)

        # Keep each finished Townhall's worker rally pointed at a live local mineral
        # patch so newly trained SCVs start mining on frame 0 instead of standing idle.
        rallied = getattr(self, "_hall_rallied", None)
        if rallied is None:
            rallied = self._hall_rallied = {}
        live_minerals = {m.tag for m in getattr(b, "mineral_field", ())}
        for th in getattr(b, "townhalls", ()).ready if hasattr(b, "townhalls") else ():
            if rallied.get(th.tag) in live_minerals:
                continue
            near_m = b.mineral_field.closer_than(10.0, th) if live_minerals else []
            if near_m:
                best_m = max(near_m, key=lambda m: m.mineral_contents)
                th(AbilityId.RALLY_WORKERS, best_m)
                rallied[th.tag] = best_m.tag

        if not b.workers:
            return
        busy = self._busy()
        builders = [w for w in b.workers if w.is_constructing_scv]
        builder_tags = {w.tag for w in builders}
        for s in b.structures.not_ready:
            if s.type_id in _ADDONS or self._under_fire(s.position):
                continue
            if any(w.position.distance_to(s.position) < s.radius + 2.5 for w in builders):
                continue
            avail = [w for w in b.workers if w.tag not in busy and w.tag not in builder_tags]
            if not avail:
                break
            worker = min(avail, key=lambda w: w.position.distance_to(s.position))
            worker.smart(s)
            builders.append(worker)
            builder_tags.add(worker.tag)

    # ------------------------------------------------------------------
    # placement
    # ------------------------------------------------------------------

    def _under_fire(self, p: Point2) -> bool:
        """Would an SCV building here be shot at by a gun next to our base?"""
        return under_fire(p.x, p.y, self.guns, margin=1.5)

    def _site_taken(self, key: tuple[float, float]) -> bool:
        now = self.bot.time
        self._recent_sites = {
            k: t for k, t in self._recent_sites.items() if now - t < _SITE_MEMORY_SECONDS
        }
        return key in self._recent_sites

    async def _build_at(self, building: UnitTypeId, site: Optional[Point2]) -> None:
        b = self.bot
        if site is None or not b.can_afford(building) or self._under_fire(site):
            return
        worker = b.select_build_worker(site)
        if worker is None:
            return
        worker.build(building, site)
        self._recent_sites[(site.x, site.y)] = b.time

    def _main_geometry(self) -> tuple[Point2, tuple[float, float], tuple[float, float]]:
        """Main townhall position, its resource centroid, and the production
        area origin (towards the map centre, away from the mineral line)."""
        b = self.bot
        hall = b.townhalls.closest_to(b.start_location) if b.townhalls else None
        hall_pos = hall.position if hall is not None else b.start_location
        res = b.resources.closer_than(12.0, hall_pos)
        if res:
            centroid = res.center
            resources = (centroid.x, centroid.y)
            # Straight away from the minerals is always open ground in a main.
            origin = hall_pos.towards(centroid, -10.0)
        else:
            resources = (hall_pos.x, hall_pos.y)
            origin = hall_pos.towards(b.game_info.map_center, 10.0)
        return hall_pos, resources, (origin.x, origin.y)

    async def _depot_site(self) -> Optional[Point2]:
        """Ramp corners first, then out of the way around the main.

        The two corner Depots narrow the ramp, which is disproportionately
        valuable against early melee aggression; the rest go where they block
        neither mining nor production.
        """
        b = self.bot
        ramp = getattr(b, "main_base_ramp", None)
        if ramp is not None:
            try:
                for pos in ramp.corner_depots:
                    if (
                        not b.structures.closer_than(1.0, pos)
                        and not self._site_taken((pos.x, pos.y)) and not self._under_fire(pos)
                    ):
                        return pos
            except Exception:
                pass
        if not b.townhalls:
            return None
        hall_pos, resources, origin = self._main_geometry()
        paths = self._worker_paths()
        rings = [((hall_pos.x, hall_pos.y), resources, origin)]
        for hall in b.townhalls.ready:
            # The main fills up; the API search below knows nothing of mining.
            near = b.resources.closer_than(10.0, hall)
            if near and hall.position != hall_pos:
                away = hall.position.towards(near.center, -10.0)
                rings.append((tuple(hall.position), tuple(near.center), tuple(away)))
        for ring in rings:
            candidates = [
                Point2(p) for p in placement.depot_sites(*ring)
                if not self._site_taken(p) and not self._under_fire(Point2(p))
                and not placement.blocks_mining(p, 1.0, paths)
            ]
            ok = await b.can_place(U.SUPPLYDEPOT, candidates) if candidates else []
            for pos, good in zip(candidates, ok):
                if good:
                    return pos
        return await b.find_placement(U.SUPPLYDEPOT, Point2(origin), placement_step=2)

    def _worker_paths(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """What SCVs walk between at every base we have: hall and resource."""
        b = self.bot
        return [
            ((th.position.x, th.position.y), (r.position.x, r.position.y))
            for th in b.townhalls for r in b.resources.closer_than(10.0, th)
        ]

    async def _bunker_site(self) -> Optional[Point2]:
        """In front of the base nearest the enemy; on one base, at the top of
        the ramp."""
        b = self.bot
        if not b.townhalls:
            return None
        enemy = b.enemy_start_locations[0]
        front = min(b.townhalls, key=lambda t: (t.position.distance_to(enemy), t.tag))
        on_one_base = front.position.distance_to(b.start_location) < 5.0
        if (
            on_one_base and self._pending(U.COMMANDCENTER) > 0
            and self.opening not in THREATENING
        ):
            # The expansion is on its way: wait and cover that instead. Not
            # when an early attack is coming, which arrives before it is done.
            return None
        ramp = getattr(b, "main_base_ramp", None)
        if on_one_base and ramp is not None:
            near = ramp.top_center.towards(front.position, 4.0)
        else:
            near = front.position.towards(b.game_info.map_center, 7.0)
        candidates = [
            Point2(p) for p in placement.nearby_sites((near.x, near.y), radius=6, step=1)
            if not self._site_taken(p)
        ]
        ok = await b.can_place(U.BUNKER, candidates)
        for pos, good in zip(candidates, ok):
            if good and not placement.makes_pocket(
                (pos.x, pos.y), self._open_cell, placement.TANK_BODY, addon=False
            ):
                return pos
        # A Bunker that shuts our own Siege Tanks in is worse than none.
        return None

    async def _turret_site(self) -> Optional[Point2]:
        """In the mineral line of the first base that has no Turret: that is
        where cloaked units and air raids do their damage."""
        b = self.bot
        turrets = b.structures(U.MISSILETURRET)
        for hall in b.townhalls.ready:
            if turrets and turrets.closer_than(10.0, hall):
                continue
            res = b.resources.closer_than(10.0, hall)
            near = hall.position.towards(res.center, 4.0) if res else hall.position
            if res:
                # Beside or behind the minerals: between them and the hall it
                # stands in the way of every SCV for the rest of the game.
                sites = [
                    Point2(p) for p in placement.turret_sites(
                        (near.x, near.y), (hall.position.x, hall.position.y), self._worker_paths())
                    if not self._site_taken(p)
                ]
                ok = await b.can_place(U.MISSILETURRET, sites) if sites else []
                for pos, good in zip(sites, ok):
                    if good:
                        return pos
            return await b.find_placement(U.MISSILETURRET, near, max_distance=5, placement_step=1)
        return None

    def _open_cell(self, x: int, y: int) -> bool:
        """Can units walk on this cell now? The game's grid has the buildings."""
        grid = self.bot.game_info.pathing_grid
        return 0 <= x < grid.width and 0 <= y < grid.height and grid[(x, y)] == 1

    async def _production_site(self, building: UnitTypeId) -> Optional[Point2]:
        """A lattice site with room for an add-on and a lane to walk out by."""
        b = self.bot
        if not b.townhalls:
            return None
        hall_pos, resources, origin = self._main_geometry()
        hall = (hall_pos.x, hall_pos.y)
        existing = [
            (s.position.x, s.position.y)
            for s in b.structures
            if s.type_id in (U.BARRACKS, U.FACTORY, U.STARPORT, U.ENGINEERINGBAY, U.ARMORY)
        ] + list(self._recent_sites)
        # Build production lattices at the main AND on the non-mineral side of
        # every ready expansion, checking mineral lines across ALL bases so
        # Barracks and their add-ons never land in an expansion's mineral lane.
        paths = self._worker_paths()
        base_lines: list[tuple[tuple[float, float], tuple[float, float]]] = [(hall, resources)]
        origins: list[tuple[float, float]] = [origin]
        resources_obj = getattr(b, "resources", None)
        for th in b.townhalls.ready:
            near_res = resources_obj.closer_than(10.0, th) if resources_obj is not None else []
            if near_res:
                th_xy = (th.position.x, th.position.y)
                rc = (near_res.center.x, near_res.center.y)
                if math.dist(th_xy, hall) > 3.0:
                    base_lines.append((th_xy, rc))
                    away = th.position.towards(near_res.center, -10.0)
                    origins.append((away.x, away.y))

        # Reserve future expansion mineral lanes (nearest 2 unbuilt bases) so a
        # mid-game Barracks (like the AutomatonLE 05:18 Barracks at (52,65) before
        # the 06:00 3rd base at (56,65)) never lands in a future mineral line.
        exp_list = getattr(b, "expansion_locations_list", ()) or ()
        if exp_list and resources_obj is not None:
            unbuilt = [
                p for p in exp_list
                if all(p.distance_to(th.position) > 6.0 for th in b.townhalls)
            ]
            unbuilt.sort(key=lambda p: p.distance_to(hall_pos))
            for exp_pos in unbuilt[:2]:
                near_res = resources_obj.closer_than(10.0, exp_pos)
                if near_res:
                    base_lines.append(((exp_pos.x, exp_pos.y), (near_res.center.x, near_res.center.y)))

        def clear_of_all_minerals(p: tuple[float, float]) -> bool:
            add = placement.addon_site(p)
            if placement.blocks_mining(p, 1.5, paths) or placement.blocks_mining(add, 1.0, paths):
                return False
            return not any(
                placement.in_mineral_line(p, th_xy, rc) or placement.in_mineral_line(add, th_xy, rc)
                for th_xy, rc in base_lines
            )

        lattice = [p for org in origins for p in placement.production_sites(org)]
        nearby = [p for org in origins for p in placement.nearby_sites(org)]
        for sites, body in (
            (lattice, placement.TANK_BODY), (nearby, placement.TANK_BODY), (lattice, 1), (nearby, 1)
        ):
            candidates = [
                Point2(p)
                for p in sites
                if not self._site_taken(p) and not self._under_fire(Point2(p))
                and clear_of_all_minerals(p)
                and not any(placement.footprints_clash(p, q) for q in existing)
            ]
            if candidates:
                ok = await b.can_place(building, candidates)
                candidates = [p for p, good in zip(candidates, ok) if good]
            if candidates:
                # The add-on spot must be free too, even for buildings that take
                # no add-on: it keeps the lattice regular and the lanes open.
                ok = await b.can_place(
                    U.SUPPLYDEPOT, [Point2(placement.addon_site((p.x, p.y))) for p in candidates]
                )
                for pos, good in zip(candidates, ok):
                    if good and not placement.makes_pocket((pos.x, pos.y), self._open_cell, body):
                        return pos
        # Nothing suitable: let the API search around non-mineral sides first.
        fallback = None
        search_roots = [Point2(org) for org in origins] + [
            th.position.towards(b.game_info.map_center, 9.0) for th in b.townhalls.ready
        ]
        for near in search_roots:
            spot = await b.find_placement(
                building, near, max_distance=30, placement_step=4, addon_place=True
            )
            if spot is not None and clear_of_all_minerals((spot.x, spot.y)):
                return spot
            fallback = fallback or spot
        return fallback

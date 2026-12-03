"""Execute macro intents against the StarCraft II API.

Mechanical counterpart to ``build_order.py``. All decisions were already made
there; this module only knows how to read the game into a ``MacroState``, how
to spend resources, and where to put buildings (asking ``placement.py`` for
candidate sites). Keeping it decision-free is what lets the build order be
tested without a game.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from sc2.bot_ai import BotAI
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from bot.macro import placement
from bot.macro.build_order import Intent, MacroState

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
_DEPOTS = {U.SUPPLYDEPOT, U.SUPPLYDEPOTLOWERED, U.SUPPLYDEPOTDROP}
_ADDONS = {
    U.BARRACKSTECHLAB, U.BARRACKSREACTOR, U.FACTORYTECHLAB, U.FACTORYREACTOR,
    U.STARPORTTECHLAB, U.STARPORTREACTOR, U.TECHLAB, U.REACTOR,
}
_RESEARCH_BUILDINGS = {U.BARRACKSTECHLAB, U.ENGINEERINGBAY, U.ARMORY}
_ENEMY_WORKERS = {U.SCV, U.DRONE, U.PROBE}
_WORKER_RUSH_COUNT = 4

_SITE_MEMORY_SECONDS = 12.0
"""How long a site handed to a worker stays reserved before the building has
appeared. Without it the next step picks the same spot for the next building."""

_ENEMY_MEMORY_SECONDS = 120.0
"""How long an enemy unit we lost sight of still counts towards the enemy army
we plan against. Long enough to remember the army that just beat us back; short
enough that units which died out of sight stop counting."""

_ADDON_ATTEMPTS = 6
"""Add-on orders that may fail on one Barracks before we accept its add-on
spot is blocked and just train from it instead."""


class MacroExecutor:
    """Reads game state into a ``MacroState`` and carries out intents."""

    def __init__(self, bot: BotAI):
        self.bot = bot
        self.threat_position: Optional[Point2] = None
        """Centre of the enemy units currently near one of our bases."""

        self._recent_sites: dict[tuple[float, float], float] = {}
        self._enemy_memory: dict[int, tuple[float, float]] = {}
        self._supply_cache: dict = {}
        self._scout_sent = False
        self._addon_attempts: Counter = Counter()
        self._addon_blocked: set[int] = set()
        # Per-step scratch, rebuilt by ``snapshot``.
        self._claimed: set[int] = set()
        self._rax_free: dict[int, int] = {}
        self._rax_kind: dict[int, str] = {}
        self._build_orders: Counter = Counter()
        self._research_orders: set = set()
        self._creation_ability: dict = {}
        self._research_ability: dict = {}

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
        addon_ready: set[int] = set()
        barracks_ready = []
        techlabs_idle = engineering_bays_idle = 0
        research_orders: set = set()
        for s in b.structures:
            if not s.is_ready:
                continue
            kind_id = s.type_id
            ready[kind_id] += 1
            if kind_id in _ADDONS:
                addon_ready.add(s.tag)
            if kind_id == U.BARRACKS:
                barracks_ready.append(s)
            elif kind_id in _RESEARCH_BUILDINGS:
                if s.is_idle:
                    techlabs_idle += kind_id == U.BARRACKSTECHLAB
                    engineering_bays_idle += kind_id == U.ENGINEERINGBAY
                else:
                    research_orders.update(o.ability.exact_id for o in s.orders)
        self._research_orders = research_orders

        marines = marauders = 0
        build_orders: Counter = Counter()
        for u in b.units:
            kind_id = u.type_id
            if kind_id == U.MARINE:
                marines += 1
            elif kind_id == U.MARAUDER:
                marauders += 1
            elif kind_id == U.SCV and not u.is_idle:
                for o in u.orders:
                    build_orders[o.ability.exact_id] += 1
        self._build_orders = build_orders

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

        townhalls_ready = b.townhalls.ready
        weapons_level = sum(1 for u in _WEAPONS if u in b.state.upgrades)
        armor_level = sum(1 for u in _ARMOR if u in b.state.upgrades)
        threat = self.base_threat()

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
            engineering_bays=ready[U.ENGINEERINGBAY],
            engineering_bays_pending=self._pending(U.ENGINEERINGBAY),
            engineering_bays_idle=engineering_bays_idle,
            armories=ready[U.ARMORY],
            armories_pending=self._pending(U.ARMORY),
            army_supply=marines * 1.0 + marauders * 2.0,
            enemy_army_supply_seen=float(self.enemy_army_supply()),
            enemy_army_supply_known=float(self.enemy_army_supply_known()),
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
            enemy_base_known=bool(b.enemy_structures),
            scout_sent=self._scout_sent,
            game_seconds=float(b.time),
        )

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
        return self._build_orders[ability]

    def _researching(self, upgrade: UpgradeId) -> bool:
        """Is the upgrade in some building's queue right now? Reads the
        orders collected by the current ``snapshot``."""
        if upgrade in self.bot.state.upgrades:
            return False
        ability = self._research_ability.get(upgrade)
        if ability is None:
            data = self.bot.game_data.upgrades[upgrade.value].research_ability
            ability = data.exact_id if data is not None else AbilityId.NULL_NULL
            self._research_ability[upgrade] = ability
        return ability in self._research_orders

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
        for unit in b.enemy_units:
            if unit.is_snapshot or unit.is_structure or unit.type_id in _ENEMY_WORKERS:
                continue
            cost = self._supply_cost(unit)
            if cost > 0.0:
                self._enemy_memory[unit.tag] = (cost, now)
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

    def base_threat(self, radius: float = 25.0) -> float:
        """Supply of the enemy fighting units near one of our townhalls.

        Also records where they are (``threat_position``) so the army can be
        sent at the attackers rather than at a fixed point. A lone enemy worker
        is a scout, not an attack, and is ignored; four or more are a worker
        rush and count.
        """
        b = self.bot
        self.threat_position = None
        if not b.townhalls or not b.enemy_units:
            return 0.0
        halls = [th.position for th in b.townhalls]
        total = 0.0
        sx = sy = 0.0
        n = 0
        workers = []
        for e in b.enemy_units:
            if e.is_snapshot or not e.can_attack:
                continue
            if not any(e.position.distance_to(h) < radius for h in halls):
                continue
            if e.type_id in _ENEMY_WORKERS:
                workers.append(e)
                continue
            total += self._supply_cost(e)
            sx += e.position.x
            sy += e.position.y
            n += 1
        if len(workers) >= _WORKER_RUSH_COUNT:
            for e in workers:
                total += 1.0
                sx += e.position.x
                sy += e.position.y
                n += 1
        if n:
            self.threat_position = Point2((sx / n, sy / n))
        return total

    def enemy_in_our_base(self, radius: float = 25.0) -> bool:
        """Any enemy fighting unit near one of our townhalls."""
        return self.base_threat(radius) > 0.0

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------

    async def execute(self, intents: list[Intent], state: MacroState) -> None:
        """Issue one order per intent, in priority order.

        Failures are silent by design: an intent that cannot be placed this
        frame will simply be re-proposed next frame. Raising here would end the
        match over a transient condition like a blocked build site.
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

        elif intent is Intent.BUILD_SUPPLY:
            await self._build_at(U.SUPPLYDEPOT, await self._depot_site())

        elif intent in (
            Intent.BUILD_BARRACKS,
            Intent.BUILD_FACTORY,
            Intent.BUILD_ENGINEERING_BAY,
            Intent.BUILD_ARMORY,
        ):
            building = {
                Intent.BUILD_BARRACKS: U.BARRACKS,
                Intent.BUILD_FACTORY: U.FACTORY,
                Intent.BUILD_ENGINEERING_BAY: U.ENGINEERINGBAY,
                Intent.BUILD_ARMORY: U.ARMORY,
            }[intent]
            await self._build_at(building, await self._production_site(building))

        elif intent is Intent.BUILD_REFINERY:
            self._build_refinery()

        elif intent is Intent.EXPAND:
            if b.can_afford(U.COMMANDCENTER):
                await b.expand_now()

        elif intent in (Intent.BUILD_TECHLAB, Intent.BUILD_REACTOR):
            addon = U.BARRACKSTECHLAB if intent is Intent.BUILD_TECHLAB else U.BARRACKSREACTOR
            for rax in b.structures(U.BARRACKS).ready:
                if (
                    self._rax_kind.get(rax.tag) == "bare"
                    and self._rax_free.get(rax.tag, 0) > 0
                    and rax.tag not in self._addon_blocked
                    and b.can_afford(addon)
                ):
                    rax.build(addon)
                    self._rax_free[rax.tag] = 0
                    self._addon_attempts[rax.tag] += 1
                    if self._addon_attempts[rax.tag] >= _ADDON_ATTEMPTS:
                        self._addon_blocked.add(rax.tag)
                    return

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

        elif intent is Intent.TRAIN_MARAUDER:
            self._train_from_barracks(U.MARAUDER, ("techlab",))
        elif intent is Intent.TRAIN_MARINE:
            # Reactors first so Tech Labs stay free for Marauders.
            self._train_from_barracks(U.MARINE, ("reactor", "bare", "techlab"))

        elif intent is Intent.SCOUT:
            self._scout()

    def _train_from_barracks(self, unit: UnitTypeId, kinds: tuple[str, ...]) -> None:
        b = self.bot
        if not b.can_afford(unit):
            return
        barracks = b.structures(U.BARRACKS).ready
        for kind in kinds:
            for rax in barracks:
                if self._rax_kind.get(rax.tag) == kind and self._rax_free.get(rax.tag, 0) > 0:
                    rax.train(unit)
                    self._rax_free[rax.tag] -= 1
                    return

    def _research(self, building: UnitTypeId, upgrade: UpgradeId) -> None:
        b = self.bot
        if not b.can_afford(upgrade):
            return
        for lab in b.structures(building).ready.idle:
            if lab.tag not in self._claimed:
                lab.research(upgrade)
                self._claimed.add(lab.tag)
                return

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
        """Send one worker to look at the enemy base, once.

        A worker rather than a Marine: the army is more valuable than 50 minerals
        of mining time, and Marines are needed at home for defence.
        """
        b = self.bot
        if self._scout_sent or not b.workers or not b.enemy_start_locations:
            return
        b.workers.random.move(b.enemy_start_locations[0])
        self._scout_sent = True

    # ------------------------------------------------------------------
    # upkeep -- mechanical chores with no decision in them
    # ------------------------------------------------------------------

    def upkeep(self) -> None:
        """Lower Depots and resume abandoned construction.

        Raised Depots trap our own units inside the base, and a building whose
        SCV was killed otherwise stays half-built for the rest of the game while
        the planner counts it as pending.
        """
        b = self.bot
        for depot in b.structures(U.SUPPLYDEPOT).ready:
            depot(AbilityId.MORPH_SUPPLYDEPOT_LOWER)

        if not b.workers:
            return
        builders = [w for w in b.workers if w.is_constructing_scv]
        for s in b.structures.not_ready:
            if s.type_id in _ADDONS:
                continue
            if any(w.position.distance_to(s.position) < s.radius + 2.5 for w in builders):
                continue
            worker = b.workers.closest_to(s.position)
            worker.smart(s)
            builders.append(worker)

    # ------------------------------------------------------------------
    # placement
    # ------------------------------------------------------------------

    def _site_taken(self, key: tuple[float, float]) -> bool:
        now = self.bot.time
        self._recent_sites = {
            k: t for k, t in self._recent_sites.items() if now - t < _SITE_MEMORY_SECONDS
        }
        return key in self._recent_sites

    async def _build_at(self, building: UnitTypeId, site: Optional[Point2]) -> None:
        b = self.bot
        if site is None or not b.can_afford(building):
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
                    if not b.structures.closer_than(1.0, pos) and not self._site_taken((pos.x, pos.y)):
                        return pos
            except Exception:
                pass
        if not b.townhalls:
            return None
        hall_pos, resources, origin = self._main_geometry()
        candidates = [
            Point2(p)
            for p in placement.depot_sites((hall_pos.x, hall_pos.y), resources, origin)
            if not self._site_taken(p)
        ]
        if candidates:
            ok = await b.can_place(U.SUPPLYDEPOT, candidates)
            for pos, good in zip(candidates, ok):
                if good:
                    return pos
        return await b.find_placement(U.SUPPLYDEPOT, Point2(origin), placement_step=2)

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
        candidates = [
            Point2(p)
            for p in placement.production_sites(origin)
            if not self._site_taken(p)
            and not placement.in_mineral_line(p, hall, resources)
            and not any(placement.footprints_clash(p, q) for q in existing)
        ]
        if candidates:
            ok = await b.can_place(building, candidates)
            candidates = [p for p, good in zip(candidates, ok) if good]
        if candidates:
            # The add-on spot must be free too, even for buildings that take no
            # add-on: it keeps the lattice regular and the lanes open.
            ok = await b.can_place(
                U.SUPPLYDEPOT, [Point2(placement.addon_site((p.x, p.y))) for p in candidates]
            )
            for pos, good in zip(candidates, ok):
                if good:
                    return pos
        # The lattice is full or the terrain is awkward: let the API search.
        return await b.find_placement(
            building, Point2(origin), max_distance=30, placement_step=4, addon_place=True
        )

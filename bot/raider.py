"""Carries out a drop: ``bot/tactics/drop.py`` decides, this gives the orders."""

from __future__ import annotations

from typing import Optional

from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from bot.micro.encoder import army_supply
from bot.tactics.drop import DropPlan, Phase, edge_route, landing, pick_hall

SHIPS = 2
SEATS = 8
"""Marines per Medivac: a full one."""
MIN_MARINES_LEFT = 8
"""So many stay with the army, or the drop is not worth weakening it."""
SHIP_MIN_HEALTH = 0.8
GATHER_RADIUS = 25.0
"""Marines further from the ships than this are not called back for a drop."""
PAUSE_SECONDS = 75.0
"""Between the end of one drop and the start of the next."""

AT_GOAL = 6.0
LAND_WITHIN = 18.0
"""Ships in trouble this near to the goal put the team down where they are."""
WAYPOINT_REACHED = 4.0
BOOST_WITHIN = 45.0
BOOST_EVERY = 15.0
SIGHT = 13.0
SNAP_AT_WORKERS = 7.0
"""Marines shoot workers this near before anything else that is not armed."""
STIM_HEALTH = 40.0

WORKERS = frozenset({UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE, UnitTypeId.MULE})
HALLS = frozenset({
    UnitTypeId.COMMANDCENTER, UnitTypeId.ORBITALCOMMAND, UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.NEXUS, UnitTypeId.HATCHERY, UnitTypeId.LAIR, UnitTypeId.HIVE,
})
GUNS = frozenset({
    UnitTypeId.PHOTONCANNON, UnitTypeId.SPINECRAWLER, UnitTypeId.BUNKER, UnitTypeId.PLANETARYFORTRESS,
})
AIR_GUNS = frozenset({UnitTypeId.PHOTONCANNON, UnitTypeId.SPORECRAWLER, UnitTypeId.MISSILETURRET})
GUN_SUPPLY = 4.0
"""What a building that shoots counts for when judging the defence."""


class Raider:
    """One drop at a time. ``tags`` are the units it has taken from the army."""

    def __init__(self, bot):
        self.bot = bot
        self.plan: Optional[DropPlan] = None
        self.marines: set[int] = set()
        self.ships: set[int] = set()
        self.done = 0
        self._ended = -1e9
        self._boosted = -1e9
        self._route: list[Point2] = []
        self._leg = 0
        self._goal: Optional[Point2] = None

    @property
    def tags(self) -> set[int]:
        return self.marines | self.ships

    @property
    def active(self) -> bool:
        return self.plan is not None

    def can_start(self) -> bool:
        return self._team() is not None

    def _team(self):
        """The ships and Marines of a drop starting now, or None."""
        bot = self.bot
        if self.active or float(bot.time) - self._ended < PAUSE_SECONDS:
            return None
        ships = [
            m for m in bot.units.of_type(UnitTypeId.MEDIVAC)
            if m.health_percentage >= SHIP_MIN_HEALTH and not m.has_cargo
        ]
        if len(ships) < SHIPS or bot.units.of_type(UnitTypeId.MARINE).amount < SHIPS * SEATS + MIN_MARINES_LEFT:
            return None
        ships = sorted(ships, key=lambda m: m.distance_to(bot.start_location))[:SHIPS]
        near = [
            m for m in bot.units.of_type(UnitTypeId.MARINE)
            if m.distance_to(ships[0]) < GATHER_RADIUS and m.tag not in bot._boarding
        ]
        if len(near) < SHIPS * SEATS:
            return None
        if self._around(ships)[1] > 0:
            return None  # not out of a battle
        near.sort(key=lambda m: m.distance_to(ships[0]))
        return ships, near[:SHIPS * SEATS]

    def start(self) -> bool:
        team = self._team()
        if team is None:
            return False
        ships, marines = team
        bot = self.bot
        self.ships = {s.tag for s in ships}
        self.marines = {m.tag for m in marines}
        self.plan = DropPlan(len(marines), float(bot.time))
        halls = [s.position for s in bot.enemy_structures if s.type_id in HALLS]
        halls = halls or [bot.enemy_start_locations[0]]
        army = [u for u in bot.units.of_type(UnitTypeId.MARINE) if u.tag not in self.marines]
        front = (
            (sum(u.position.x for u in army) / len(army), sum(u.position.y for u in army) / len(army))
            if army else tuple(bot.start_location)
        )
        guns = [s for s in bot.enemy_structures if s.type_id in AIR_GUNS]
        hall = pick_hall(
            [(h.x, h.y) for h in halls], [sum(g.distance_to(h) < 11 for g in guns) for h in halls], front)
        minerals = [(m.position.x, m.position.y) for m in bot.mineral_field if m.distance_to(Point2(hall)) < 10]
        self._goal = Point2(landing(hall, minerals))
        self._set_route(ships[0].position, self._goal)
        for tag in self.tags:
            bot._marching.pop(tag, None)
        print(f"DROP: {len(marines)} Marines to ({hall[0]:.0f}, {hall[1]:.0f}) at {bot.time:.0f}s")
        return True

    def _set_route(self, start: Point2, goal: Point2) -> None:
        route_order = getattr(getattr(getattr(self.bot, "planner", None), "orders", None), "route", "rules")
        if route_order == "direct":
            self._route = [goal]
            self._leg = 0
            return
        area = self.bot.game_info.playable_area
        self._route = [Point2(p) for p in edge_route(
            (start.x, start.y), (goal.x, goal.y),
            (area.x, area.y, area.x + area.width, area.y + area.height))]
        self._leg = 0

    def release(self) -> None:
        self.plan = None
        self.marines, self.ships = set(), set()
        self._ended = float(self.bot.time)
        self.done += 1

    # ------------------------------------------------------------------

    def step(self) -> None:
        if self.plan is None:
            return
        bot, now = self.bot, float(self.bot.time)
        ships = [u for u in bot.units.of_type(UnitTypeId.MEDIVAC) if u.tag in self.ships]
        ground = [u for u in bot.units.of_type(UnitTypeId.MARINE) if u.tag in self.marines]
        aboard = sum(len(s.passengers_tags) for s in ships)
        home = bot._rally_point()
        near, armed = self._around(ground or ships)
        before = self.plan.phase
        phase = self.plan.update(
            now, ships=len(ships), aboard=aboard, on_ground=len(ground),
            ship_health=min((s.health_percentage for s in ships), default=0.0),
            at_goal=any(s.distance_to(self._goal) < AT_GOAL for s in ships),
            can_land=any(
                s.distance_to(self._goal) < LAND_WITHIN and bot.in_pathing_grid(s.position) for s in ships),
            at_home=any(s.distance_to(home) < AT_GOAL for s in ships),
            team_supply=float(len(ground) + aboard), defenders=armed, prey=bool(near),
        )
        if phase is not before:
            print(f"DROP: {phase.name} at {now:.0f}s, {len(ground)} on the ground, {aboard} aboard, "
                  f"defenders {armed:.0f}")
            if phase is Phase.HOME and ships:
                self._set_route(ships[0].position, home)
        if phase is Phase.DONE:
            self.release()
        elif phase in (Phase.LOAD, Phase.PICKUP):
            self._board(ships, ground)
        elif phase is Phase.RAID:
            self._raid(ships, ground, near)
        else:
            self._fly(ships, now, boost=phase is Phase.HOME)
            self._walk_home(ground, home)

    def _around(self, team) -> tuple[list, float]:
        """What the team can see to shoot at, and how strong the defence is."""
        if not team:
            return [], 0.0
        centre = Point2((sum(u.position.x for u in team) / len(team), sum(u.position.y for u in team) / len(team)))
        units = [
            e for e in self.bot.enemy_units
            if not e.is_snapshot and e.can_be_attacked and e.distance_to(centre) < SIGHT
            and e.type_id not in (UnitTypeId.LARVA, UnitTypeId.EGG)
        ]
        buildings = [
            s for s in self.bot.enemy_structures if not s.is_snapshot and s.distance_to(centre) < SIGHT]
        guns = [s for s in buildings if s.type_id in GUNS and s.is_ready]
        armed = army_supply([e for e in units if e.type_id not in WORKERS]) + GUN_SUPPLY * len(guns)
        return units + buildings, float(armed)

    def _board(self, ships, ground) -> None:
        """Marines run to a ship with room, which waits for them."""
        room = {s.tag: s.cargo_left for s in ships}
        for marine in sorted(ground, key=lambda m: min(m.distance_to(s) for s in ships)):
            free = [s for s in ships if room[s.tag] > 0]
            if not free:
                break
            ship = min(free, key=marine.distance_to)
            room[ship.tag] -= 1
            if not any(o.target == ship.tag for o in marine.orders):
                marine.smart(ship)
        if not ground:
            return
        # Ships meet them in the middle and then stand still to be boarded.
        middle = Point2((
            sum(m.position.x for m in ground) / len(ground), sum(m.position.y for m in ground) / len(ground)))
        for ship in ships:
            if ship.cargo_left and ship.distance_to(middle) > 4:
                ship.move(middle)
            elif not ship.is_idle:
                ship.stop()

    def _fly(self, ships, now: float, *, boost: bool) -> None:
        lead = ships[0]
        while self._leg < len(self._route) - 1 and lead.distance_to(self._route[self._leg]) < WAYPOINT_REACHED:
            self._leg += 1
        last = self._leg == len(self._route) - 1
        if (boost or lead.distance_to(self._route[-1]) < BOOST_WITHIN) and now - self._boosted > BOOST_EVERY:
            self._boosted = now
            for ship in ships:
                ship(AbilityId.EFFECT_MEDIVACIGNITEAFTERBURNERS)
            return
        for ship in ships:
            if last and ship.distance_to(self._route[-1]) < AT_GOAL and ship.has_cargo:
                ship(AbilityId.UNLOADALLAT_MEDIVAC, self._route[-1])
            else:
                ship.move(self._route[self._leg])

    def _walk_home(self, ground, home: Point2) -> None:
        for marine in ground:
            if marine.is_idle:
                marine.attack(home)

    def _raid(self, ships, ground, near) -> None:
        """Workers first: they are what the drop came for. An armed enemy close
        by is shot by attack-move, the game choosing whom."""
        stim = bool(self.bot._state is not None and self.bot._state.stimpack_done)
        workers = [e for e in near if e.type_id in WORKERS]
        fighters = [e for e in near if e.type_id not in WORKERS and not e.is_structure]
        for ship in ships:
            if ship.has_cargo:
                here = ship.distance_to(self._goal) < LAND_WITHIN and self.bot.in_pathing_grid(ship.position)
                ship(AbilityId.UNLOADALLAT_MEDIVAC, ship.position if here else self._goal)
            elif ground:
                ship.attack(min(ground, key=ship.distance_to).position)
        for marine in ground:
            if marine.weapon_cooldown > 4 and marine.orders:
                continue
            if stim and near and marine.health > STIM_HEALTH and not marine.has_buff(BuffId.STIMPACK):
                marine(AbilityId.EFFECT_STIM_MARINE)
                continue
            close = [w for w in workers if marine.distance_to(w) < SNAP_AT_WORKERS]
            danger = any(marine.distance_to(f) < SNAP_AT_WORKERS for f in fighters)
            if close and not danger:
                marine.attack(min(close, key=lambda w: (w.health + w.shield, marine.distance_to(w))))
            else:
                goal = min(near, key=marine.distance_to).position if near else self._goal
                marine.attack(goal)

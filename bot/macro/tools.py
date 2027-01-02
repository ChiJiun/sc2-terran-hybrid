"""The macro decisions as tools: which of them the game allows right now.

What is *possible*, never what is *wise*: nothing here may hold a tool back
because it is a bad idea. That is for whoever picks, a model in the end.

A ``Toolbox`` also keeps count within one step, so that several tools can be
picked one after the other: ``use`` pays for one and takes up its building.
Pure logic, no ``sc2``.
"""

from __future__ import annotations

from bot.macro.build_order import STANCES, Intent, MacroState, price_key

I = Intent

TOOLS: tuple[Intent, ...] = tuple(i for i in Intent if i not in STANCES)
"""Everything to pick from, in a fixed order. The stances are not among them:
one of the three always holds, so that is a choice of its own."""

SUPPLY = {
    I.TRAIN_WORKER: 1, I.TRAIN_MARINE: 1, I.TRAIN_MARAUDER: 2, I.TRAIN_MEDIVAC: 2, I.TRAIN_VIKING: 2,
    I.TRAIN_RAVEN: 2, I.TRAIN_TANK: 3, I.TRAIN_HELLION: 2, I.TRAIN_THOR: 6,
    I.TRAIN_REAPER: 1, I.TRAIN_GHOST: 2, I.TRAIN_WIDOWMINE: 2, I.TRAIN_CYCLONE: 3,
    I.TRAIN_LIBERATOR: 3, I.TRAIN_BANSHEE: 3, I.TRAIN_BATTLECRUISER: 6,
}
GEYSERS_PER_BASE = 2

_NEEDS: dict[Intent, tuple[str, ...]] = {
    I.BUILD_SUPPLY: ("workers",),
    I.BUILD_BARRACKS: ("workers", "supply_depots"),
    I.BUILD_PROXY_BARRACKS: ("workers", "supply_depots"),
    I.BUILD_REFINERY: ("workers", "geysers"),
    I.BUILD_FACTORY: ("workers", "barracks"),
    I.BUILD_STARPORT: ("workers", "factories"),
    I.BUILD_ENGINEERING_BAY: ("workers", "bases"),
    I.BUILD_ARMORY: ("workers", "factories"),
    I.BUILD_BUNKER: ("workers", "barracks"),
    I.BUILD_MISSILE_TURRET: ("workers", "engineering_bays"),
    I.EXPAND: ("workers",),
    I.UPGRADE_ORBITAL: ("barracks",),
    I.RESEARCH_STIMPACK: ("stimpack",),
    I.RESEARCH_COMBAT_SHIELD: ("combat_shield",),
    I.RESEARCH_CONCUSSIVE: ("concussive",),
    I.RESEARCH_INFANTRY_WEAPONS: ("infantry_weapons",),
    I.RESEARCH_INFANTRY_ARMOR: ("infantry_armor",),
    I.RESEARCH_VEHICLE_WEAPONS: ("vehicle_weapons",),
    I.RESEARCH_VEHICLE_ARMOR: ("vehicle_armor",),
    I.TRAIN_THOR: ("armories",),
    I.BUILD_FUSION_CORE: ("workers", "starports"),
    I.BUILD_GHOST_ACADEMY: ("workers", "barracks"),
    I.BUILD_SENSOR_TOWER: ("workers", "engineering_bays"),
    I.UPGRADE_PLANETARY: ("engineering_bays",),
    I.TRAIN_GHOST: ("ghost_academies",),
    I.TRAIN_BATTLECRUISER: ("fusion_cores",),
    I.SCOUT: ("workers", "scout"),
    I.HOLD_TOWER: ("marines",),
    I.SCOUT_MAP: ("marines",),
}
"""What has to be there and stays there."""

_TAKES: dict[Intent, tuple[str, ...]] = {
    I.TRAIN_WORKER: ("townhalls_idle",),
    I.UPGRADE_ORBITAL: ("plain_command_centers_idle", "townhalls_idle"),
    I.CALL_MULE: ("orbital_energy_charges",),
    I.SCAN: ("orbital_energy_charges",),
    I.SCAN_ARMY: ("orbital_energy_charges",),
    I.BUILD_REFINERY: ("geysers",),
    I.BUILD_TECHLAB: ("barracks_bare_idle", "barracks_slots_free"),
    I.BUILD_REACTOR: ("barracks_bare_idle", "barracks_slots_free"),
    I.BUILD_FACTORY_TECHLAB: ("factories_bare_idle", "hellion_slots"),
    I.BUILD_FACTORY_REACTOR: ("factories_bare_idle", "hellion_slots"),
    I.BUILD_STARPORT_TECHLAB: ("starports_bare_idle", "starports_idle"),
    I.BUILD_STARPORT_REACTOR: ("starports_bare_idle", "starports_idle"),
    I.RESEARCH_STIMPACK: ("techlabs_idle", "stimpack"),
    I.RESEARCH_COMBAT_SHIELD: ("techlabs_idle", "combat_shield"),
    I.RESEARCH_CONCUSSIVE: ("techlabs_idle", "concussive"),
    I.RESEARCH_INFANTRY_WEAPONS: ("engineering_bays_idle", "infantry_weapons"),
    I.RESEARCH_INFANTRY_ARMOR: ("engineering_bays_idle", "infantry_armor"),
    I.RESEARCH_VEHICLE_WEAPONS: ("armories_idle", "vehicle_weapons"),
    I.RESEARCH_VEHICLE_ARMOR: ("armories_idle", "vehicle_armor"),
    I.TRAIN_MARINE: ("barracks_slots_free",),
    I.TRAIN_MARAUDER: ("barracks_techlab_slots_free", "barracks_slots_free"),
    I.TRAIN_MEDIVAC: ("starports_idle",),
    I.TRAIN_VIKING: ("starports_idle",),
    I.TRAIN_RAVEN: ("starports_techlab_idle", "starports_idle"),
    I.TRAIN_TANK: ("factory_techlab_slots_free",),
    I.TRAIN_THOR: ("factory_techlab_slots_free",),
    I.TRAIN_HELLION: ("hellion_slots",),
    I.UPGRADE_PLANETARY: ("plain_command_centers_idle", "townhalls_idle"),
    I.TRAIN_REAPER: ("barracks_slots_free",),
    I.TRAIN_GHOST: ("barracks_techlab_slots_free", "barracks_slots_free"),
    I.TRAIN_WIDOWMINE: ("hellion_slots",),
    I.TRAIN_CYCLONE: ("factory_techlab_slots_free",),
    I.TRAIN_LIBERATOR: ("starports_idle",),
    I.TRAIN_BANSHEE: ("starports_techlab_idle", "starports_idle"),
    I.TRAIN_BATTLECRUISER: ("starports_techlab_idle", "starports_idle"),
    I.SCOUT: ("scout",),
    I.MILITIA: ("workers",),
    I.HOLD_TOWER: ("watchtowers_unheld",),
    I.SCOUT_MAP: ("map_scout",),
}
"""What one use takes up."""

# Slots of one kind are part of all there are, so whoever fills the rest up
# also leaves fewer of that kind.
_PART_OF = {
    "barracks_techlab_slots_free": "barracks_slots_free",
    "barracks_bare_idle": "barracks_slots_free",
    "factories_bare_idle": "hellion_slots",
    "starports_bare_idle": "starports_idle",
    "starports_techlab_idle": "starports_idle",
    "plain_command_centers_idle": "townhalls_idle",
}


class Toolbox:
    def __init__(self, s: MacroState):
        self.state = s
        self.minerals, self.vespene, self.supply = s.minerals, s.vespene, s.supply_left
        names = {n for table in (_NEEDS, _TAKES) for needs in table.values() for n in needs}
        self._left = {n: getattr(s, n) for n in names if hasattr(s, n)}
        self._left["geysers"] = max(0, GEYSERS_PER_BASE * s.bases - s.refineries)
        self._left["scout"] = int(not s.scout_sent)
        self._left["map_scout"] = int(s.map_scout_ready)
        # ``MacroState`` counts a Factory that could grow an add-on apart.
        self._left["hellion_slots"] = s.factory_reactor_slots_free + s.factories_bare_idle
        for name in ("stimpack", "combat_shield", "concussive"):
            self._left[name] = int(not (getattr(s, name + "_done") or getattr(s, name + "_pending")))
        for name in ("infantry_weapons", "infantry_armor", "vehicle_weapons", "vehicle_armor"):
            level = getattr(s, name + "_level")
            # +2 and +3 for the infantry need an Armory.
            open_ = level < 3 and (level == 0 or s.armories > 0 or name.startswith("vehicle"))
            self._left[name] = int(open_ and not getattr(s, name + "_pending"))

    def price(self, tool: Intent) -> tuple[int, int]:
        return self.state.prices.get(price_key(tool, self.state), (0, 0))

    def can(self, tool: Intent) -> bool:
        minerals, gas = self.price(tool)
        return (
            (not minerals or self.minerals >= minerals) and (not gas or self.vespene >= gas)
            and self.supply >= SUPPLY.get(tool, 0)
            and all(self._left[n] > 0 for n in (*_NEEDS.get(tool, ()), *_TAKES.get(tool, ())))
        )

    def usable(self) -> list[bool]:
        """One entry for each of ``TOOLS``."""
        return [self.can(tool) for tool in TOOLS]

    def use(self, tool: Intent) -> None:
        if not self.can(tool):
            raise ValueError(f"{tool.name} is not possible now")
        minerals, gas = self.price(tool)
        self.minerals -= minerals
        self.vespene -= gas
        self.supply -= SUPPLY.get(tool, 0)
        for name in _TAKES.get(tool, ()):
            self._left[name] -= 1
        for part, whole in _PART_OF.items():
            self._left[part] = min(self._left[part], self._left[whole])

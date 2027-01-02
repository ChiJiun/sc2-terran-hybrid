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
from dataclasses import dataclass, field, replace
from enum import Enum, auto

from bot.macro.scouting import THREATENING, Composition, Opening, marauder_share
from bot.macro.strategy import RULES, Orders


class Intent(Enum):
    """One macro decision. An intent may appear several times in a plan, once
    per order the executor should issue this step (e.g. three Marines)."""

    TRAIN_WORKER = auto()
    BUILD_SUPPLY = auto()
    BUILD_BARRACKS = auto()
    BUILD_PROXY_BARRACKS = auto()
    """A Barracks near the enemy instead of at home."""
    BUILD_REFINERY = auto()
    BUILD_FACTORY = auto()
    BUILD_STARPORT = auto()
    BUILD_ENGINEERING_BAY = auto()
    BUILD_ARMORY = auto()
    BUILD_BUNKER = auto()
    BUILD_MISSILE_TURRET = auto()
    EXPAND = auto()
    UPGRADE_ORBITAL = auto()
    CALL_MULE = auto()
    SCAN = auto()
    SCAN_ARMY = auto()
    """A scan to find their army, rather than their tech or something hidden."""
    BUILD_TECHLAB = auto()
    BUILD_REACTOR = auto()
    RESEARCH_STIMPACK = auto()
    RESEARCH_COMBAT_SHIELD = auto()
    RESEARCH_CONCUSSIVE = auto()
    RESEARCH_INFANTRY_WEAPONS = auto()
    RESEARCH_INFANTRY_ARMOR = auto()
    TRAIN_MARINE = auto()
    TRAIN_MARAUDER = auto()
    TRAIN_MEDIVAC = auto()
    TRAIN_VIKING = auto()
    BUILD_STARPORT_TECHLAB = auto()
    BUILD_STARPORT_REACTOR = auto()
    TRAIN_RAVEN = auto()
    BUILD_FACTORY_TECHLAB = auto()
    BUILD_FACTORY_REACTOR = auto()
    TRAIN_TANK = auto()
    TRAIN_HELLION = auto()
    """A Hellion, or a Hellbat once there is an Armory."""
    TRAIN_THOR = auto()
    RESEARCH_VEHICLE_WEAPONS = auto()
    RESEARCH_VEHICLE_ARMOR = auto()
    ATTACK = auto()
    DEFEND = auto()
    RALLY = auto()
    SCOUT = auto()
    MILITIA = auto()
    """One SCV pulled off the mineral line to fight. Appears once per SCV; no
    occurrence means every SCV goes back to work."""
    HOLD_TOWER = auto()
    """Send one spare Marine to claim/hold an unheld Xel'Naga watch tower."""
    SCOUT_MAP = auto()
    """Send one spare Marine to patrol unseen expansion spots for map vision."""
    # Full Terran tech tree (appended at end to preserve legacy tool ordering):
    BUILD_FUSION_CORE = auto()
    BUILD_GHOST_ACADEMY = auto()
    BUILD_SENSOR_TOWER = auto()
    UPGRADE_PLANETARY = auto()
    TRAIN_REAPER = auto()
    TRAIN_GHOST = auto()
    TRAIN_WIDOWMINE = auto()
    TRAIN_CYCLONE = auto()
    TRAIN_LIBERATOR = auto()
    TRAIN_BANSHEE = auto()
    TRAIN_BATTLECRUISER = auto()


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
    bases_mined_out: int = 0
    """How many of ``bases`` have next to no minerals left."""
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
    factory_techlabs: int = 0
    factory_reactors: int = 0
    factories_bare_idle: int = 0
    factory_techlab_slots_free: int = 0
    factory_reactor_slots_free: int = 0
    """...and slots of a Factory with no add-on, which also builds Hellions."""
    tanks: int = 0
    """Tanks, Hellions and Thors alive plus those in production."""
    hellions: int = 0
    thors: int = 0
    starports: int = 0
    starports_pending: int = 0
    starports_idle: int = 0
    starport_techlabs: int = 0
    starports_bare_idle: int = 0
    starports_techlab_idle: int = 0
    starport_reactors_pending: int = 0
    ravens: int = 0
    vikings: int = 0
    fusion_cores: int = 0
    ghost_academies: int = 0
    sensor_towers: int = 0
    reapers: int = 0
    ghosts: int = 0
    widowmines: int = 0
    cyclones: int = 0
    liberators: int = 0
    banshees: int = 0
    battlecruisers: int = 0
    army_value_lost: float = 0.0
    """Minerals and gas of all army units lost so far, and of all we killed."""
    economy_value_lost: float = 0.0
    """Minerals and gas of workers and economy structures lost so far."""
    value_killed: float = 0.0
    worker_delta: float = 0.0
    """Change in our worker count over the last 60 seconds."""
    army_delta: float = 0.0
    """Change in our army supply over the last 60 seconds."""
    medivacs: int = 0
    can_drop: bool = False
    """Whether Medivacs and Marines stand ready for a drop."""
    """Medivacs alive plus those in production."""

    engineering_bays: int = 0
    engineering_bays_pending: int = 0
    engineering_bays_idle: int = 0
    armories: int = 0
    armories_pending: int = 0
    armories_idle: int = 0
    vehicle_weapons_level: int = 0
    vehicle_weapons_pending: bool = False
    vehicle_armor_level: int = 0
    vehicle_armor_pending: bool = False
    bunkers: int = 0
    bunkers_pending: int = 0
    missile_turrets: int = 0
    missile_turrets_pending: int = 0

    army_supply: float = 0.0
    garrison_supply: float = 0.0
    """Infantry sitting in Bunkers. Not in ``army_supply``: it holds its Bunker
    but goes nowhere."""
    enemy_army_supply_seen: float = 0.0
    enemy_army_supply_known: float = 0.0
    enemy_bases: int = 0
    recent_trade: float = 0.0
    enemy_high_tech: int = 0
    enemy_attack_upgrade: int = 0
    enemy_armor_upgrade: int = 0
    enemy_workers_seen: int = 0
    enemy_refineries: int = 0
    enemy_prod_buildings: int = 0
    enemy_tech_buildings: int = 0
    winrate_ema: float = 0.5
    """Smoothed ONNX win probability (0..1) fed to strategy/macro_tools (masked from winrate itself)."""
    winrate_delta_30s: float = 0.0
    """Change in ``winrate_ema`` over the last 30 seconds."""
    enemy_viking_tech: bool = False
    """A building seen that makes Colossi, Carriers or the like possible."""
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
    base_threat_melee_supply: float = 0.0
    """The part of ``base_threat_supply`` that pulled SCVs can reach and fight:
    Zerglings, Zealots, and the workers of a worker rush."""

    hidden_threat: bool = False
    """Something we cannot target is hurting us right now: a cloaked unit next
    to our units or bases, or damage with no visible attacker in range."""

    cloak_tech_seen: bool = False
    """The enemy has shown cloaked or burrowing attackers at some point."""

    enemy_opening: Opening = Opening.UNKNOWN
    enemy_composition: Composition = Composition()
    """The enemy army we know of, by what it takes to fight it."""

    enemy_army_unseen_seconds: float = 0.0
    """Time since we last saw any of the enemy's army."""
    enemy_army_delta: float = 0.0
    """Change in known enemy army supply over the last 60s."""

    proxies: int = 0
    """Enemy buildings standing near one of our bases..."""
    proxies_uncovered: int = 0
    """...of those, how many no finished gun protects."""
    proxy_guns: int = 0
    """...how many of them are finished and shoot..."""
    proxy_guns_on_base: int = 0
    proxy_bunkers: int = 0
    """...and how many of those SCVs can bring down (Cannons, not Bunkers) and
    reach one of our townhalls or its workers."""

    enemy_base_known: bool = False
    scout_sent: bool = False
    watchtowers_unheld: int = 0
    map_scout_ready: bool = False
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
    "STARPORT": (150, 100),
    "MEDIVAC": (100, 100),
    "VIKINGFIGHTER": (150, 75),
    "RAVEN": (100, 200),
    "ENGINEERINGBAY": (125, 0),
    "ARMORY": (150, 100),
    "BUNKER": (100, 0),
    "MISSILETURRET": (100, 0),
    "SCAN": (0, 0),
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
    "SIEGETANK": (150, 125),
    "HELLION": (100, 0),
    "THOR": (300, 200),
    "VEHICLEWEAPONS1": (100, 100),
    "VEHICLEWEAPONS2": (175, 175),
    "VEHICLEWEAPONS3": (250, 250),
    "VEHICLEARMOR1": (100, 100),
    "VEHICLEARMOR2": (175, 175),
    "VEHICLEARMOR3": (250, 250),
    "MULE": (0, 0),
    "FUSIONCORE": (150, 150),
    "GHOSTACADEMY": (150, 50),
    "SENSORTOWER": (125, 100),
    "PLANETARYFORTRESS": (150, 150),
    "REAPER": (50, 50),
    "GHOST": (150, 125),
    "WIDOWMINE": (75, 25),
    "CYCLONE": (150, 100),
    "LIBERATOR": (150, 150),
    "BANSHEE": (150, 100),
    "BATTLECRUISER": (400, 300),
}

_PRICE_KEYS: dict[Intent, str] = {
    Intent.TRAIN_WORKER: "SCV",
    Intent.BUILD_SUPPLY: "SUPPLYDEPOT",
    Intent.BUILD_BARRACKS: "BARRACKS",
    Intent.BUILD_PROXY_BARRACKS: "BARRACKS",
    Intent.BUILD_REFINERY: "REFINERY",
    Intent.BUILD_FACTORY: "FACTORY",
    Intent.BUILD_STARPORT: "STARPORT",
    Intent.TRAIN_MEDIVAC: "MEDIVAC",
    Intent.TRAIN_VIKING: "VIKINGFIGHTER",
    Intent.BUILD_STARPORT_TECHLAB: "TECHLAB",
    Intent.BUILD_STARPORT_REACTOR: "REACTOR",
    Intent.TRAIN_RAVEN: "RAVEN",
    Intent.BUILD_ENGINEERING_BAY: "ENGINEERINGBAY",
    Intent.BUILD_ARMORY: "ARMORY",
    Intent.BUILD_BUNKER: "BUNKER",
    Intent.BUILD_MISSILE_TURRET: "MISSILETURRET",
    Intent.SCAN: "SCAN",
    Intent.SCAN_ARMY: "SCAN",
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
    Intent.BUILD_FACTORY_TECHLAB: "TECHLAB",
    Intent.BUILD_FACTORY_REACTOR: "REACTOR",
    Intent.TRAIN_TANK: "SIEGETANK",
    Intent.TRAIN_HELLION: "HELLION",
    Intent.TRAIN_THOR: "THOR",
    Intent.BUILD_FUSION_CORE: "FUSIONCORE",
    Intent.BUILD_GHOST_ACADEMY: "GHOSTACADEMY",
    Intent.BUILD_SENSOR_TOWER: "SENSORTOWER",
    Intent.UPGRADE_PLANETARY: "PLANETARYFORTRESS",
    Intent.TRAIN_REAPER: "REAPER",
    Intent.TRAIN_GHOST: "GHOST",
    Intent.TRAIN_WIDOWMINE: "WIDOWMINE",
    Intent.TRAIN_CYCLONE: "CYCLONE",
    Intent.TRAIN_LIBERATOR: "LIBERATOR",
    Intent.TRAIN_BANSHEE: "BANSHEE",
    Intent.TRAIN_BATTLECRUISER: "BATTLECRUISER",
}

_LEVELS: dict[Intent, tuple[str, str]] = {
    Intent.RESEARCH_INFANTRY_WEAPONS: ("INFANTRYWEAPONS", "infantry_weapons_level"),
    Intent.RESEARCH_INFANTRY_ARMOR: ("INFANTRYARMOR", "infantry_armor_level"),
    Intent.RESEARCH_VEHICLE_WEAPONS: ("VEHICLEWEAPONS", "vehicle_weapons_level"),
    Intent.RESEARCH_VEHICLE_ARMOR: ("VEHICLEARMOR", "vehicle_armor_level"),
}


def price_key(intent: Intent, s: "MacroState") -> str:
    """The entry in ``prices`` for ``intent``; not in there if it is free."""
    if intent in _LEVELS:
        name, level = _LEVELS[intent]
        return f"{name}{getattr(s, level) + 1}"
    return _PRICE_KEYS.get(intent, "")


# Supply produced per second by one building working flat out. Used only to
# predict how soon we will be supply blocked, so approximate is fine.
_SUPPLY_RATE_TOWNHALL = 1 / 12  # one SCV every 12 s
_SUPPLY_RATE_BARRACKS = 1 / 18  # one Marine every 18 s
_SUPPLY_RATE_REACTOR = 2 / 18  # two Marines every 18 s
_SUPPLY_RATE_TECHLAB = 2 / 21  # one Marauder (2 supply) every 21 s
_SUPPLY_RATE_STARPORT = 2 / 30  # one Medivac (2 supply) every 30 s
_SUPPLY_RATE_FACTORY = 3 / 32  # one Tank (3 supply) every 32 s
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
    max_barracks_floating: int = 16
    rich_minerals: int = 1500
    """With this much banked and every Barracks busy, go past ``max_barracks``."""

    techlab_fraction: float = 0.4
    marauder_ratio: float = 0.3
    """Fraction of the army that should be Marauders, when gas allows."""

    marauder_reserve_gas: int = 100
    """With at least this much gas banked, save minerals for the Marauder."""

    engineering_bay_seconds: float = 240.0
    max_refineries_per_base: int = 2
    gas_float: int = 300
    """Stop adding Refineries while this much gas sits unspent."""
    gas_short_minerals: int = 600
    gas_short_vespene: int = 200
    """This many minerals over and less gas than that: open another geyser."""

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

    bad_trade_value: float = 2000.0
    bad_trade_ratio: float = 1.5
    """Also break off when the attack has lost this much, and this many times
    what it killed. Reinforcements keep the size of the army up, so its size
    alone does not show that they are walking into Siege Tanks one by one."""

    after_failure_factor: float = 1.3
    """After an attack that was broken off, wait for an army this much bigger."""

    recall_threat_supply: float = 6.0
    recall_share: float = 0.0
    """With more than 0, an attacking army only turns round for a raid of at
    least this share of its own supply; against less it sends some units."""
    """While attacking, an enemy force at home smaller than this is left to
    the reinforcements gathering there rather than recalling the army."""

    scout_at_seconds: float = 25.0
    """Early enough to be in the enemy main at about 1:10, which is when the
    difference between an expansion and an early attack becomes visible, and
    before our own first Barracks has to choose between a Reactor and Marines."""

    bunkers: int = 1
    """Bunkers in front of the forward base once the expansion is down. One is
    cheap insurance: it is finished before any early attack arrives, whereas a
    Bunker started when the attack is seen is not."""

    rush_bunkers: int = 2
    bunker_until_seconds: float = 480.0
    """After this a lost Bunker is not replaced; the army is the defence."""

    rush_window_seconds: float = 270.0
    """Enemy army units at our base before this are an early attack."""

    rush_threat_supply: float = 2.0
    rush_scout_seconds: float = 180.0
    rush_army_supply: float = 8.0
    """...and so is this much enemy army seen anywhere before
    ``rush_scout_seconds`` (16 Zerglings, 8 Marines, 4 Zealots): an economic
    opening has two Queens or a couple of units by then."""

    rush_read_until_seconds: float = 240.0
    """...and so is an opening the scout recognised as one, until this time."""

    proxy_until_seconds: float = 420.0
    militia_per_proxy: int = 6
    proxy_militia_max: int = 12
    """SCVs sent against buildings going up next to us: six kill a Photon
    Cannon in 13 seconds, less than half of what it takes to build."""

    storm_guns_max: int = 1
    militia_per_storm_gun: int = 8
    storm_keep_mining: int = 2
    """A finished gun that reaches our mineral line kills the SCVs that go on
    mining there. Up to this many are stormed by this many SCVs each; against
    more, and against Bunkers, SCVs stay away and the army has to do it."""

    army_per_proxy_gun: float = 8.0
    """Infantry needed per finished gun before attacking it."""

    rush_hold_seconds: float = 120.0
    """How long the alert lasts after the last sign of the rush."""

    rush_safe_army_supply: float = 16.0
    """Under an alert, no expansion until the army is this big, those in the
    Bunkers included..."""

    rush_idle_minerals: float = 475.0
    rush_idle_army_supply: float = 8.0
    """...or until there is money the Barracks have no use for. Kept in the bank
    it defends nothing, and the enemy is behind after an attack that failed."""

    militia_until_seconds: float = 330.0
    """SCVs only fight early. Later the attackers are too many and too strong
    for it to do anything but lose the economy as well."""

    militia_per_supply: float = 2.0
    """SCVs pulled per supply of ground attackers the army cannot match."""

    militia_max: int = 12
    militia_keep_mining: int = 6

    starports: int = 1
    min_medivacs: int = 2
    max_medivacs: int = 6
    army_supply_per_medivac: float = 12.0
    """One Medivac per this much infantry, between the two limits above. Gas
    otherwise piles up unspent, and healing is what lets a Stimpack army keep
    fighting after its first engagement."""

    max_vikings: int = 16
    vikings_on_tech: int = 4
    """Built on sight of the tech alone. Waiting for the first Colossus means
    meeting three of them without a Viking."""
    max_starports: int = 4
    whole_convoys: bool = False
    """Reinforcements built after a group has left wait for the next group."""
    tank_pace: bool = False
    """An attacking army does not run ahead of its Siege Tanks."""
    siege_first: bool = False
    """With Tanks of our own, nobody runs at dug-in enemy ones before ours are
    dug in within reach of them."""
    keep_posts: bool = False
    """Tanks stay dug in at their post while all that attacks a base flies."""
    evacuate: float = 0.0
    """SCVs leave a base for a while when at least this much enemy army is in
    it and more than ours; 0 is never. Two Adepts are 4, a real attack 6."""
    air_response: bool = True
    """A second Starport as soon as big flyers can come, Reactors on them, and
    Medivacs alongside the Vikings instead of after them."""
    max_ravens: int = 0
    """Ravens to have with the army: they see what is cloaked or burrowed."""
    repairs: bool = False
    """SCVs repair vehicles and buildings near our bases."""
    repair_crew: int = 0
    """SCVs that go along with the vehicles to repair them in the field."""

    min_vikings: int = 0
    """Built against an enemy that shows nothing in the air too, once there are
    two Factories: whoever rules the air sees what the Siege Tanks shoot at."""

    scan_cooldown_seconds: float = 9.0
    """A scan lasts about twelve seconds; do not stack them."""

    scan_reserve: int = 1
    """Orbital energy charges kept back from MULEs once the enemy has shown
    cloaked units. A MULE is worth about 225 minerals; an army that cannot
    shoot what is killing it is worth nothing."""

    turrets_per_base: int = 1
    """Missile Turrets in each mineral line once cloaked units or an air force
    have been seen."""

    air_threat_supply: float = 6.0

    recon_from_seconds: float = 330.0
    recon_every_seconds: float = 150.0
    recon_unseen_seconds: float = 75.0
    """From then on, spend a scan on the enemy this often, but only if their
    army has not been seen for a while anyway. Costs one MULE each time."""

    recon_save_seconds: float = 60.0
    """Keep a charge of energy from this long before a scan is due. MULEs take
    every charge the moment it is there, and the scan would never happen."""

    look_unseen_seconds: float = 45.0
    look_scans: int = 2
    look_wait_seconds: float = 45.0
    look_result_seconds: float = 3.0
    """Before setting out, look for an army not seen for this long: with up to
    this many scans, and without waiting longer than this for them."""

    proxy_barracks: int = 0
    """The first Barracks go up near the enemy, this many of them."""

    max_tanks: int = 0
    """Siege Tanks to build up to. 0 keeps the Factory as a tech building."""

    max_barracks_with_mech: int = 0
    """Above 0 the army is made in Factories, and Barracks stop at this many."""

    max_factories: int = 1
    max_factories_floating: int = 10
    """With an all-Factory army, money that piles up buys Factories up to this
    many, one at a time."""

    float_vespene: int = 300
    third_refinery_workers: int = 28
    all_refineries_workers: int = 34
    tanks_per_thor: int = 3
    thors_max: int = 8
    hellions_max: int = 14
    tank_air_limit: float = 0.5
    """No more Tanks once this much of the enemy army flies."""

    expand_from_seconds: float = 0.0
    refinery_from_seconds: float = 0.0
    until_seconds: float = math.inf

    # Changing the army in the middle of a game (``MacroPlanner.change_army``).
    change_from_seconds: float = 480.0
    bank_minerals: int = 1000
    bank_vespene: int = 400
    late_tanks: int = 6
    air_force_supply: float = 16.0
    air_force_share: float = 0.5
    """An opening ends here; the standard build takes over."""


OPENINGS: dict[str, MacroConfig] = {
    "standard": MacroConfig(),
    # Two Barracks next to the enemy, Marines straight into their mineral line,
    # and an expansion behind it.
    "proxy": MacroConfig(
        proxy_barracks=2, one_base_barracks=3, bunkers=0, marauder_ratio=0.0,
        expand_at_supply=17, expand_from_seconds=165.0, refinery_from_seconds=150.0,
        attack_army_supply=5.0, attack_enemy_margin=0.8, attack_requires_stim_until=0.0,
        retreat_army_supply=3.0, retreat_fraction=0.3, until_seconds=300.0,
    ),
    # Four Barracks at home on one base, one push before the enemy has teched.
    "marines": MacroConfig(
        one_base_barracks=4, bunkers=0, marauder_ratio=0.0,
        expand_from_seconds=230.0, refinery_from_seconds=200.0,
        attack_army_supply=14.0, attack_enemy_margin=1.0, attack_requires_stim_until=0.0,
        retreat_army_supply=6.0, retreat_fraction=0.35, until_seconds=330.0,
    ),
    # The standard infantry with Siege Tanks behind it.
    "tanks": MacroConfig(max_tanks=8, max_factories=2),
    # Tanks, Hellbats and Thors, with a few Marines to hold the start.
    "mech": MacroConfig(
        max_tanks=16, max_factories=6, max_barracks_with_mech=2, marauder_ratio=0.0,
        attack_army_supply=65.0, attack_army_supply_max=120.0, attack_requires_stim_until=0.0,
        starports=0,
    ),
    # The standard game with the third base two minutes earlier, which is when
    # professional Terrans take it against Zerg.
    "greedy": MacroConfig(third_base_workers=28, third_base_seconds=225.0),
}
"""Ways to play. The ones with ``until_seconds`` are openings that turn into the
standard game; the others last the whole game."""
# Mech with Vikings from the start: professional Terrans have a good part of
# their army in the air when the enemy is Terran too.
OPENINGS["mech_air"] = replace(OPENINGS["mech"], min_vikings=4)

SOME_VIKINGS = 4
LEAVE_FROM_SUPPLY = 4.0
"""Two Adepts."""
LOOK_AGAIN_SECONDS = 30.0

AGAINST: dict[str, str] = {"Terran": "mech"}
"""What ``auto`` plays against each race, where measurements told two ways to
play apart (docs/reports/macro.md); the standard game against the others."""


def with_changes(cfg: MacroConfig, text: str) -> MacroConfig:
    """``cfg`` with some settings changed, such as ``repairs=1,repair_crew=3``:
    how one way to play is compared with another."""
    changes = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, value = part.split("=")
        changes[name] = type(getattr(cfg, name))(float(value))
    return replace(cfg, **changes)


def choose_opening(name: str, enemy_race: str) -> str:
    """The way to play for a requested ``name``: ``auto`` goes by the enemy
    race, as the game names it, and an unknown name is the standard game."""
    if name == "auto":
        return AGAINST.get(enemy_race, "standard")
    return name if name in OPENINGS else "standard"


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

    def __init__(self, config: MacroConfig | None = None, changes: str = ""):
        self.changes = changes
        """Settings that hold whatever is played, see ``with_changes``."""
        self.cfg = with_changes(config or MacroConfig(), changes)
        self._last_recon = 0.0
        self._looks = 0
        self._look_from: float | None = None
        self._scan_for_army = False
        # The stance has memory: an attack, once begun, continues until the
        # army has taken real losses rather than until it dips under the
        # threshold that started it.
        self.attacking = False
        self._attack_peak = 0.0
        self._failed_peak = 0.0
        self._trade_from = (0.0, 0.0)
        # So does the rush alert: it outlives the sighting that raised it.
        self.rush_active = False
        self._rush_until = -1.0
        self._guess_until = -1.0
        self._last_scan = -1e9
        # What a strategy model asks for; the rules decide the rest.
        self.orders = Orders()
        self._army_ordered = RULES

    # ------------------------------------------------------------------

    def plan(self, s: MacroState) -> list[Intent]:
        if s.game_seconds >= self.cfg.until_seconds:
            self.cfg = with_changes(MacroConfig(), self.changes)
        self.change_army(s)
        intents: list[Intent] = []
        budget = _Budget(s.minerals, s.vespene, s.prices)

        def want(intent: Intent, *, reserve: bool = True, key: str | None = None) -> bool:
            if budget.take(key or _PRICE_KEYS[intent], reserve=reserve):
                intents.append(intent)
                return True
            return False

        emergency = self.is_emergency(s)
        self.rush_active = self.rush_alert(s)

        # Supply first and unconditionally. Being supply-blocked stalls every
        # other decision, and the cost of an extra Depot is trivial next to the
        # cost of idle production.
        for _ in range(self.depots_wanted(s)):
            want(Intent.BUILD_SUPPLY)

        self._note_readiness(s)
        scans = self.scans_wanted(s)
        if scans:
            intents.append(Intent.SCAN_ARMY if self._scan_for_army else Intent.SCAN)

        if emergency:
            # The base is under real pressure: army before economy, and nothing
            # that only pays off in three minutes.
            intents.append(Intent.DEFEND)
            intents.extend([Intent.MILITIA] * self.militia_wanted(s))
            if s.enemy_composition.viking_prey >= 2.0 or s.cloak_tech_seen:
                self._plan_starports(s, want)
            self._plan_factories(s, want)
            self._plan_army(s, want, bare_reserved=0)
            self._plan_workers(s, want, orbitals=0)
            if self.bunkers_wanted(s):
                want(Intent.BUILD_BUNKER, reserve=False)
            if self.barracks_wanted(s):
                want(self._barracks_intent(s), reserve=False)
            intents.append(self.stance(s))
            return intents

        orbitals = 0
        if s.barracks >= 1:
            for _ in range(s.plain_command_centers_idle):
                if want(Intent.UPGRADE_ORBITAL):
                    orbitals += 1
        self._plan_workers(s, want, orbitals=orbitals)

        for _ in range(self.mules_wanted(s, scans)):
            want(Intent.CALL_MULE)

        if s.enemy_in_our_base or s.proxies:
            # A small raid: keep the economy going but put the army on it.
            intents.append(Intent.DEFEND)
            intents.extend([Intent.MILITIA] * self.militia_wanted(s))

        army_first = self.rush_active
        if army_first:
            # Under a rush alert Marines are bought before any building, and no
            # Barracks stops producing for half a minute to grow an add-on.
            self._plan_army(s, want, bare_reserved=0)

        if self.should_expand(s):
            want(Intent.EXPAND)

        if self.bunkers_wanted(s):
            want(Intent.BUILD_BUNKER)
        if self.turrets_wanted(s):
            want(Intent.BUILD_MISSILE_TURRET)

        for n in range(self.barracks_wanted(s)):
            want(self._barracks_intent(s, n))

        if self.needs_refinery(s):
            want(Intent.BUILD_REFINERY)

        addons = 0 if army_first else self._plan_addons(s, want)
        self._plan_research(s, want)
        self._plan_tech_buildings(s, want)
        air_urgent = (
            s.enemy_composition.viking_prey >= 4.0
            or s.cloak_tech_seen
            or self.viking_target(s) > s.vikings
        )
        if air_urgent:
            self._plan_starports(s, want)
        self._plan_factories(s, want)
        self._plan_infantry_upgrades(s, want)
        self._plan_vehicle_upgrades(s, want)
        if not air_urgent:
            self._plan_starports(s, want)
        if not army_first:
            self._plan_army(s, want, bare_reserved=addons)

        if not s.enemy_base_known and not s.scout_sent and s.game_seconds >= self.cfg.scout_at_seconds:
            intents.append(Intent.SCOUT)
        if (
            s.watchtowers_unheld > 0
            and s.marines >= 6
            and not s.enemy_in_our_base
            and s.game_seconds >= 150.0
        ):
            intents.append(Intent.HOLD_TOWER)
        if (
            s.map_scout_ready
            and s.marines >= 6
            and not s.enemy_in_our_base
            and s.enemy_army_unseen_seconds >= 25.0
            and s.game_seconds >= 180.0
        ):
            intents.append(Intent.SCOUT_MAP)

        intents.append(self.stance(s))
        return intents

    # ------------------------------------------------------------------
    # economy
    # ------------------------------------------------------------------

    def advice(self, s: MacroState, race: str, *, start: bool = False) -> dict[str, str]:
        """What the rules would pick for each head of the strategy model, for
        it to read. Asking changes nothing."""
        if start:
            return {"opening": AGAINST.get(race, "standard")}
        asked, self.orders = self.orders, Orders()
        try:
            vikings = self.viking_target(s)
            if self.cfg.until_seconds < math.inf:
                tempo_adv = "all_in"
            elif (
                s.enemy_opening is Opening.ECONOMIC
                and s.bases == 2
                and not self.rush_active
                and s.game_seconds < 260.0
            ):
                tempo_adv = "greedy"
            else:
                tempo_adv = "standard"
            route_adv = (
                "flank"
                if (s.enemy_army_supply_known >= 20.0 or s.enemy_bases >= 3)
                else "direct"
            )
            return {
                "army": "mech" if self.is_mech else "tanks" if self.cfg.max_tanks else "standard",
                "growth": (
                    "expand" if self.should_expand(s)
                    else "barracks" if self.barracks_wanted(s) else "army"
                ),
                "stance": "attack" if self.attacking or self.ready_to_attack(s) else "hold",
                "air": "none" if not vikings else "vikings" if vikings <= SOME_VIKINGS else "fleet",
                "workers": "leave" if self.cfg.evacuate else "stay",
                "energy": "look" if self._must_look(s) else "mules",
                "tempo": tempo_adv,
                "route": route_adv,
            }
        finally:
            self.orders = asked

    @property
    def evacuate_from(self) -> float:
        """Enemy supply in a base from which its SCVs leave; 0 is never."""
        return {"stay": 0.0, "leave": LEAVE_FROM_SUPPLY}.get(self.orders.workers, self.cfg.evacuate)

    @property
    def air_response(self) -> bool:
        return self.cfg.air_response or self.orders.air == "fleet"

    def change_army(self, s: MacroState) -> None:
        """Switch to other units when the game has gone past the ones we make.

        Both changes are for good: Factories are too dear to go back and forth.
        Safety transitions (pivoting Mech out against mass air, or spending
        massive late-game gas banks on Siege Tanks) still apply on top of a
        model-chosen ``standard``/``mech`` order so pure Bio never floats 1500+
        gas with 0 Tanks.
        """
        if self.cfg.until_seconds == math.inf and self.orders.army != RULES:
            if self.orders.army != self._army_ordered:
                self._army_ordered = self.orders.army
                self.cfg = with_changes(replace(OPENINGS[self.orders.army]), self.changes)
        else:
            self._army_ordered = RULES
        cfg = self.cfg
        if s.game_seconds < cfg.change_from_seconds or cfg.until_seconds < math.inf:
            return
        c = s.enemy_composition
        air_force = c.air >= cfg.air_force_supply and c.air >= cfg.air_force_share * c.total
        if self.is_mech:
            if air_force:
                # Tanks cannot shoot up. Marines can, and the Thors stay.
                self.cfg = with_changes(replace(OPENINGS["standard"]), self.changes)
        elif not cfg.max_tanks and not air_force:
            gas_overflow = s.bases >= 3 and s.vespene >= 650
            if (s.minerals >= cfg.bank_minerals and s.vespene >= cfg.bank_vespene) or gas_overflow:
                # More money/gas than Barracks alone can spend: add Siege Tanks.
                self.cfg = replace(
                    cfg,
                    max_tanks=cfg.late_tanks,
                    max_factories=max(cfg.max_factories, 2),
                )

    def is_emergency(self, s: MacroState) -> bool:
        if not s.enemy_in_our_base:
            return False
        if s.base_threat_supply < self.cfg.emergency_threat_supply:
            return False
        return s.base_threat_supply >= self.cfg.emergency_threat_ratio * s.army_supply

    def rush_alert(self, s: MacroState) -> bool:
        """Is the enemy attacking early? Updates the alert's memory, so call it
        once per step (``plan`` does) and read ``rush_active`` elsewhere.

        Raised by enemy army units at our base, or by a large army seen
        anywhere, before an economic opening could have produced them. It then
        holds for a while: the first wave dying is not the end of a rush.

        An empty main read as "building next to us" is only a guess, and it is
        dropped once their second base is found: the money went there.
        """
        cfg = self.cfg
        now = s.game_seconds
        if now < cfg.rush_window_seconds:
            at_home = s.enemy_in_our_base and s.base_threat_supply >= cfg.rush_threat_supply
            scouted = now < cfg.rush_scout_seconds and s.enemy_army_supply_known >= cfg.rush_army_supply
            read = now < cfg.rush_read_until_seconds and s.enemy_opening in THREATENING
            guess = read and s.enemy_opening is Opening.PROXY
            if at_home or scouted or (read and not guess):
                self._rush_until = now + cfg.rush_hold_seconds
            if guess:
                self._guess_until = now + cfg.rush_hold_seconds
        if s.enemy_opening is Opening.ECONOMIC:
            self._guess_until = -1.0
        if s.proxies and now < cfg.proxy_until_seconds:
            self._rush_until = now + cfg.rush_hold_seconds
        return now <= max(self._rush_until, self._guess_until)

    def bunkers_wanted(self, s: MacroState) -> int:
        """1 when a Bunker should be started now, else 0."""
        cfg = self.cfg
        if s.barracks < 1 or s.bunkers_pending > 0 or s.game_seconds > cfg.bunker_until_seconds:
            return 0
        if self.rush_active:
            target = cfg.rush_bunkers
        elif s.bases + s.bases_pending >= 2:
            target = cfg.bunkers
        else:
            target = 0
        return 1 if s.bunkers < target else 0

    def scans_wanted(self, s: MacroState) -> int:
        """1 when an Orbital should scan now. Remembers when it last asked, so
        call it once per step (``plan`` does)."""
        if s.orbital_energy_charges < 1:
            return 0
        if s.game_seconds - self._last_scan < self.cfg.scan_cooldown_seconds:
            return 0
        self._scan_for_army = False
        if not s.hidden_threat:
            if self.orders.energy == "mules":
                return 0
            if self.orders.energy == "look":
                if s.enemy_army_unseen_seconds < LOOK_AGAIN_SECONDS:
                    return 0
                self._scan_for_army = True
                self._last_recon = s.game_seconds
            elif self._must_look(s) and self._looks < self.cfg.look_scans:
                self._scan_for_army = True
                self._looks += 1
                self._last_recon = s.game_seconds
            elif not self._recon_due(s):
                return 0
        self._last_scan = s.game_seconds
        return 1

    def _recon_due(self, s: MacroState) -> bool:
        """Is it worth a scan to see what the enemy is making? Never while a
        charge is being kept for cloaked units and it is the last one."""
        cfg = self.cfg
        now = s.game_seconds
        if now < cfg.recon_from_seconds or self.attacking or s.enemy_in_our_base:
            return False
        if now - self._last_recon < cfg.recon_every_seconds:
            return False
        if s.enemy_army_unseen_seconds < cfg.recon_unseen_seconds:
            return False
        if s.cloak_tech_seen and s.orbital_energy_charges <= cfg.scan_reserve:
            return False
        self._last_recon = now
        return True

    def air_threat(self, s: MacroState) -> bool:
        return s.enemy_composition.air >= self.cfg.air_threat_supply

    def mules_wanted(self, s: MacroState, scans: int = 0) -> int:
        """Energy charges to spend on MULEs: all of them, until the enemy has
        shown something that takes a scan to kill."""
        cfg = self.cfg
        reserve = cfg.scan_reserve if s.cloak_tech_seen else 0
        now = s.game_seconds
        soon = now + cfg.recon_save_seconds
        if self.orders.energy != RULES:
            if self.orders.energy == "look" and s.enemy_army_unseen_seconds >= LOOK_AGAIN_SECONDS:
                reserve = max(reserve, 1)
            return max(0, s.orbital_energy_charges - scans - reserve)
        if not self.attacking and s.enemy_army_unseen_seconds >= cfg.look_unseen_seconds and (
            self._look_from is not None
            or soon >= max(cfg.recon_from_seconds, self._last_recon + cfg.recon_every_seconds)
        ):
            reserve = max(reserve, 1)
        return max(0, s.orbital_energy_charges - scans - reserve)

    def turrets_wanted(self, s: MacroState) -> int:
        """1 when a Missile Turret should be started now, else 0."""
        if not (s.cloak_tech_seen or self.air_threat(s)):
            return 0
        if s.engineering_bays < 1 or s.missile_turrets_pending > 0:
            return 0
        return 1 if s.missile_turrets < s.bases * self.cfg.turrets_per_base else 0

    def militia_wanted(self, s: MacroState) -> int:
        """How many SCVs should be fighting right now.

        Only early, only against ground units, and only for the part of the
        attack the army cannot match: pulling SCVs costs the income that the
        defence is meant to protect.
        """
        cfg = self.cfg
        spare = max(0, s.workers - cfg.militia_keep_mining)
        if (
            s.proxies and s.game_seconds < cfg.proxy_until_seconds
            and s.army_supply < cfg.army_per_proxy_gun * max(1, s.proxy_guns)
        ):
            if (s.proxies_uncovered or not s.proxy_guns) and not s.enemy_in_our_base:
                # What is still going up comes first, whatever stands elsewhere:
                # the next gun covers this one, and then neither can be reached.
                going_up = s.proxies_uncovered or s.proxies
                return min(going_up * cfg.militia_per_proxy, cfg.proxy_militia_max, spare)
            guns = s.proxy_guns_on_base
            if 0 < guns <= cfg.storm_guns_max:
                # Mining under a gun is over anyway, so hardly anyone stays.
                attackers = max(0, s.workers - cfg.storm_keep_mining)
                return min(guns * cfg.militia_per_storm_gun, attackers)
        if not s.enemy_in_our_base or s.game_seconds > cfg.militia_until_seconds:
            return 0
        if s.proxy_bunkers:
            return 0  # the workers around it are bait: the Marines inside shoot
        deficit = s.base_threat_melee_supply - s.army_supply - s.garrison_supply
        if deficit <= 0.0:
            return 0
        return min(math.ceil(deficit * cfg.militia_per_supply), cfg.militia_max, spare)

    def supply_growth_per_second(self, s: MacroState) -> float:
        """Supply our production adds per second when nothing is idle."""
        bare = max(0, s.barracks - s.barracks_reactors - s.barracks_techlabs)
        return (
            s.bases * _SUPPLY_RATE_TOWNHALL
            + bare * _SUPPLY_RATE_BARRACKS
            + s.barracks_reactors * _SUPPLY_RATE_REACTOR
            + s.barracks_techlabs * _SUPPLY_RATE_TECHLAB
            + s.starports * _SUPPLY_RATE_STARPORT
            + (s.factory_techlabs + s.factory_reactors) * _SUPPLY_RATE_FACTORY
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
        if total - s.bases_mined_out >= cfg.max_bases or s.bases_pending > 0:
            return False
        if s.bases_mined_out > 0:
            # Without a new base the income ends, so neither a small raid nor
            # an early warning is a reason to wait.
            return not self.is_emergency(s)
        if self.orders.tempo == "all_in" and total >= 2 and s.game_seconds < 540.0:
            return False
        if self.orders.growth in ("barracks", "army"):
            return False
        if self.orders.growth == "expand" and s.barracks >= 1:
            return not (s.enemy_in_our_base or s.proxies or self.rush_active)
        if s.enemy_in_our_base or s.game_seconds < cfg.expand_from_seconds:
            return False
        if self.rush_active:
            army = s.army_supply + s.garrison_supply
            idle_money = (
                s.minerals >= cfg.rush_idle_minerals and army >= cfg.rush_idle_army_supply
                and not s.proxies
            )
            if army < cfg.rush_safe_army_supply and not idle_money:
                return False
        if total <= 1:
            return s.supply_used >= cfg.expand_at_supply and (s.barracks + s.barracks_pending) >= 1
        if total == 2:
            if self.orders.tempo == "greedy":
                return s.workers >= 26 or s.game_seconds >= 215.0
            return s.workers >= cfg.third_base_workers or s.game_seconds >= cfg.third_base_seconds
        # Later bases: when mining is saturated or running dry, or money piles up.
        saturated = s.ideal_workers > 0 and s.workers >= s.ideal_workers
        return saturated or s.minerals >= cfg.later_base_minerals

    def needs_refinery(self, s: MacroState) -> bool:
        cfg = self.cfg
        if s.barracks + s.barracks_pending < 1 or s.game_seconds < cfg.refinery_from_seconds:
            return False
        if s.refineries >= cfg.max_refineries_per_base * max(1, s.bases):
            return False
        if s.vespene >= cfg.gas_float:
            return False
        if s.refineries < 1:
            return True
        if s.minerals >= cfg.gas_short_minerals and s.vespene < cfg.gas_short_vespene:
            return True
        if cfg.max_tanks and s.factories + s.factories_pending >= 1:
            # Tanks are paid for in gas, but SCVs on gas early are Marines not
            # made: a third geyser once the second base is working, and with an
            # all-Factory army every geyser there is after that.
            if s.refineries < 2:
                return s.bases + s.bases_pending >= 2
            if s.refineries < 3:
                return s.workers >= cfg.third_refinery_workers
            if self.is_mech and s.refineries < 2 * s.bases:
                return s.workers >= cfg.all_refineries_workers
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
            late = self.rush_active or s.game_seconds >= cfg.one_base_deadline_seconds
            target = cfg.one_base_barracks_late if late else cfg.one_base_barracks
        elif s.bases >= 3:
            target = cfg.three_base_barracks
        elif s.workers >= cfg.two_base_late_workers or total_bases >= 3:
            target = cfg.two_base_barracks_late
        else:
            target = cfg.two_base_barracks
        if self.orders.tempo == "all_in" and total_bases == 2 and s.game_seconds < 540.0 and not self.is_mech:
            target = max(target, cfg.two_base_barracks_late + 1)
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
        if self.is_mech:
            # Early trouble is met with Marines whatever the plan is.
            target = min(target, cfg.max_barracks_with_mech + self.rush_active)
        if self.orders.growth == "barracks" and not self.rush_active and not self.is_mech:
            return min(have + (s.barracks_pending == 0), cfg.max_barracks_floating)
        if self.orders.growth == "army" and not self.rush_active:
            return min(target, have)
        rich = s.minerals >= cfg.rich_minerals and not self.is_mech
        return min(target, cfg.max_barracks_floating if rich else cfg.max_barracks)

    @property
    def is_mech(self) -> bool:
        return self.cfg.max_barracks_with_mech > 0

    def factory_target(self, s: MacroState) -> int:
        """Factories to have for their production; 0 when none are for that."""
        cfg = self.cfg
        if not cfg.max_tanks or s.bases + s.bases_pending < 2 or s.barracks < 1:
            return 0
        if self.is_mech:
            target = 1 if s.workers < 26 else 3 if s.bases < 3 else cfg.max_factories
            if (
                s.factories >= cfg.max_factories
                and s.minerals >= 2 * cfg.float_minerals
                and s.vespene >= cfg.float_vespene
                and s.factory_techlab_slots_free + s.factories_bare_idle == 0
                and s.factories_pending == 0
            ):
                return min(s.factories + 1, cfg.max_factories_floating)
        else:
            if s.barracks < 2:
                return 0
            target = 1 if s.bases < 3 else cfg.max_factories
        return min(target, cfg.max_factories)

    def barracks_wanted(self, s: MacroState) -> int:
        missing = self.barracks_target(s) - (s.barracks + s.barracks_pending)
        room = self.cfg.max_barracks_pending - s.barracks_pending
        return max(0, min(missing, room))

    def _barracks_intent(self, s: MacroState, ordered: int = 0) -> Intent:
        have = s.barracks + s.barracks_pending + ordered
        return Intent.BUILD_PROXY_BARRACKS if have < self.cfg.proxy_barracks else Intent.BUILD_BARRACKS

    def techlab_target(self, s: MacroState) -> int:
        if s.barracks < 2 or self.is_mech:
            return 0
        return max(1, round(self.cfg.techlab_fraction * s.barracks))

    def _plan_addons(self, s: MacroState, want) -> int:
        """Give every Barracks an add-on. Returns how many bare Barracks were
        claimed, so army production does not also try to use them."""
        claimed = 0
        techlabs = s.barracks_techlabs
        reactors = s.barracks_reactors
        for _ in range(s.barracks_bare_idle):
            # Reaper-safe opening: train at least 1 Marine before attaching the
            # very first Reactor unless the opponent is confirmed economic, so a
            # 02:13 Reaper never meets an empty mineral line.
            if (
                s.barracks == 1
                and reactors == 0
                and techlabs == 0
                and s.marines < 1
                and s.enemy_opening is not Opening.ECONOMIC
                and s.game_seconds < 180.0
            ):
                break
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

    def _plan_factories(self, s: MacroState, want) -> None:
        """Add-ons, then Thors, Tanks and Hellions. Nothing without ``max_tanks``."""
        cfg = self.cfg
        c = s.enemy_composition
        heavy_ground = (
            not self.is_mech
            and s.game_seconds >= 390.0
            and s.starports >= 1
            and s.vespene >= 150
            and c.viking_prey < 2.0
            and (c.total - c.air) >= 20.0
            and c.air < 0.4 * max(c.total, 1.0)
        )
        max_tanks = cfg.max_tanks if cfg.max_tanks else (4 if heavy_ground else 0)
        if not max_tanks:
            return
        techlabs, reactors = s.factory_techlabs, s.factory_reactors
        reserve_tank = bool(cfg.max_tanks)
        for _ in range(s.factories_bare_idle):
            # Every third Factory makes Hellions, which cost no gas.
            if self.is_mech and techlabs >= 2 * (reactors + 1):
                if not want(Intent.BUILD_FACTORY_REACTOR):
                    break
                reactors += 1
            else:
                if not want(Intent.BUILD_FACTORY_TECHLAB, reserve=reserve_tank):
                    break
                techlabs += 1

        flying = c.total >= 8.0 and c.air / c.total > cfg.tank_air_limit
        tanks, thors = s.tanks, s.thors
        for _ in range(s.factory_techlab_slots_free):
            thor = (
                self.is_mech and s.armories >= 1 and thors < cfg.thors_max
                and (flying or tanks >= max_tanks or thors < tanks // cfg.tanks_per_thor)
            )
            if thor:
                want(Intent.TRAIN_THOR)
                thors += 1
            elif tanks < max_tanks and not flying:
                want(Intent.TRAIN_TANK, reserve=reserve_tank)
                tanks += 1
        for _ in range(min(s.factory_reactor_slots_free, cfg.hellions_max - s.hellions)):
            if not want(Intent.TRAIN_HELLION, reserve=False):
                break

    def _plan_vehicle_upgrades(self, s: MacroState, want) -> None:
        if not self.is_mech:
            return
        free = s.armories_idle
        for intent, level, pending, name in (
            (Intent.RESEARCH_VEHICLE_WEAPONS, s.vehicle_weapons_level, s.vehicle_weapons_pending, "VEHICLEWEAPONS"),
            (Intent.RESEARCH_VEHICLE_ARMOR, s.vehicle_armor_level, s.vehicle_armor_pending, "VEHICLEARMOR"),
        ):
            if free <= 0:
                break
            if pending or level >= 3:
                continue
            want(intent, key=f"{name}{level + 1}")
            free -= 1

    def _plan_research(self, s: MacroState, want) -> None:
        free = s.techlabs_idle
        if free <= 0 or self.is_mech:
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
        if total_bases >= 2 and s.barracks >= 3 and stim_started and not self.is_mech:
            if s.game_seconds >= cfg.engineering_bay_seconds:
                bay_target = 2 if s.bases >= 3 else 1
        if (s.cloak_tech_seen or self.air_threat(s)) and (s.barracks >= 1 or s.factories >= 1):
            # Turrets need it, and the scans will not last (works for both Bio and 1-Rax Mech!).
            bay_target = max(bay_target, 1)
        if bays < bay_target:
            want(Intent.BUILD_ENGINEERING_BAY)

        # The Factory exists to unlock the Armory, which gates +2 and +3.
        upgrades_started = (
            s.infantry_weapons_level >= 1
            or s.infantry_weapons_pending
            or s.infantry_armor_level >= 1
            or s.infantry_armor_pending
        )
        # ...and the Starport, for Medivacs, once the infantry they are for exists
        # (never let a rush-delayed Stimpack lock Bio out of Medivacs past 5:00).
        air = (stim_started or s.game_seconds >= 300.0) and total_bases >= 2 and s.barracks >= 3
        factories = max(self.factory_target(s), int(upgrades_started or air or self.viking_target(s) > 0))
        if s.factories + s.factories_pending < factories and s.factories_pending < 2:
            want(Intent.BUILD_FACTORY)
        if air and s.factories >= 1 and s.starports + s.starports_pending < cfg.starports:
            want(Intent.BUILD_STARPORT)
        elif s.factories >= 1 and s.starports_pending == 0:
            ports = math.ceil(self.viking_target(s) / 4)
            if (self.is_mech and s.factories >= 3 and s.tanks >= 3) or s.cloak_tech_seen:
                # Keep 1 Starport ready once 3-Factory Mech is up or when cloaked/burrowed
                # threats are seen, so Viking/Raven response never lags by 36 seconds.
                ports = max(ports, 1)
            if self.air_response and (s.enemy_viking_tech or self.orders.air == "fleet"):
                ports = max(ports, 2)
            if s.starports < min(cfg.max_starports, ports):
                want(Intent.BUILD_STARPORT)
        armories = int(upgrades_started and s.factories >= 1)
        if self.is_mech and s.factories >= 2:
            armories = 2 if s.bases >= 3 else 1
        if s.armories + s.armories_pending < armories:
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

    def medivac_target(self, s: MacroState) -> int:
        cfg = self.cfg
        if s.starports < 1:
            return 0
        infantry = s.army_supply - 3 * s.tanks - 2 * s.hellions - 6 * s.thors
        if self.is_mech and infantry < 8.0:
            return 0
        by_army = int(infantry // cfg.army_supply_per_medivac)
        return min(cfg.max_medivacs, max(cfg.min_medivacs, by_army))

    def viking_target(self, s: MacroState) -> int:
        prey = s.enemy_composition.viking_prey
        prey_floor = 2.0 if self.is_mech else 4.0
        seen = min(self.cfg.max_vikings, 2 + int(prey // 3)) if prey >= prey_floor else 0
        if self.orders.air == "none":
            # Safety floor: protect Mech (or Bio once >=2 Medivacs are out) against live Banshees/BCs/Colossi.
            return seen if (self.is_mech or s.medivacs >= 2) else 0
        if self.orders.air == "vikings":
            return max(seen, SOME_VIKINGS)
        if self.orders.air == "fleet":
            return max(seen, 2 * SOME_VIKINGS)
        mech_vision = (
            4 if (self.is_mech and s.starports >= 2)
            else (2 if (self.is_mech and s.starports >= 1) else 0)
        )
        unasked = max(self.cfg.min_vikings if s.factories >= 2 else 0, mech_vision)
        return max(seen, unasked, self.cfg.vikings_on_tech if s.enemy_viking_tech else 0)

    def _plan_starports(self, s: MacroState, want) -> None:
        idle = s.starports_idle
        bare_idle = s.starports_bare_idle
        # In Bio, never lock our single Starport onto a TechLab/Raven before core Medivacs are out;
        # in Mech, build 1 Raven on cloak_tech_seen once at least 2 Vikings (or target) are up.
        spare = self.is_mech or (s.medivacs >= 3 and s.starports >= 2)
        raven_target = max(self.cfg.max_ravens, 1 if (s.cloak_tech_seen and spare) else 0)
        viking_gate = min(2, self.viking_target(s)) if s.cloak_tech_seen else self.viking_target(s)
        if s.ravens < raven_target and viking_gate <= s.vikings:
            if s.starports_techlab_idle and want(Intent.TRAIN_RAVEN):
                idle -= 1
            elif not s.starport_techlabs and bare_idle > 0 and want(Intent.BUILD_STARPORT_TECHLAB):
                idle -= 1
                bare_idle -= 1
        if self.air_response:
            self._plan_air_response(s, want, idle, bare_idle=bare_idle)
            return
        vikings = max(0, min(idle, self.viking_target(s) - s.vikings))
        for _ in range(vikings):
            want(Intent.TRAIN_VIKING)
        missing = self.medivac_target(s) - s.medivacs
        for _ in range(max(0, min(idle - vikings, missing))):
            want(Intent.TRAIN_MEDIVAC)

    def _plan_air_response(self, s: MacroState, want, idle: int, *, bare_idle: int | None = None) -> None:
        """Vikings first, but every third ship a Medivac: against a fleet that
        keeps killing Vikings, "Vikings before Medivacs" meant no Medivac in
        the whole game."""
        vikings, medivacs, liberators = s.vikings, s.medivacs, s.liberators
        to_come = max(0, self.viking_target(s) - vikings) + max(0, self.medivac_target(s) - medivacs)
        in_need = s.enemy_composition.viking_prey >= 4.0 and vikings < 2
        bare = s.starports_bare_idle if bare_idle is None else bare_idle
        if idle > 0 and to_come >= 4 and not in_need and bare > 0 and not s.starport_reactors_pending:
            if want(Intent.BUILD_STARPORT_REACTOR):
                idle -= 1
        for _ in range(idle):
            viking = vikings < self.viking_target(s)
            medivac = medivacs < self.medivac_target(s)
            if medivac and (not viking or medivacs < vikings // 2):
                medivacs += 1
                want(Intent.TRAIN_MEDIVAC)
            elif viking:
                vikings += 1
                want(Intent.TRAIN_VIKING)
            elif self.is_mech and s.starports >= 2 and s.vikings >= 4 and liberators < 4:
                liberators += 1
                want(Intent.TRAIN_LIBERATOR, reserve=False)

    def _plan_army(self, s: MacroState, want, *, bare_reserved: int) -> None:
        """Marauders from Tech Labs up to a ratio, Marines from everything else.

        Marauders are the better unit against armour but gas-limited; mixing by
        ratio keeps production continuous instead of stalling on gas, which is
        what a naive "always build Marauders" rule does.
        """
        slots = max(0, s.barracks_slots_free - bare_reserved)
        techlab_slots = min(s.barracks_techlab_slots_free, slots)
        marines, marauders = s.marines, s.marauders
        wanted = marauder_share(s.enemy_composition, self.cfg.marauder_ratio)
        for _ in range(techlab_slots):
            total = marines + marauders
            share = (marauders / total) if total else 0.0
            if share >= wanted:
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
        base_attack = (
            cfg.attack_army_supply * 0.68
            if (self.orders.tempo == "all_in" and s.game_seconds < 540.0)
            else cfg.attack_army_supply
        )
        needed = max(
            base_attack,
            cfg.attack_enemy_margin * s.enemy_army_supply_known,
            cfg.after_failure_factor * self._failed_peak,
        )
        return min(cfg.attack_army_supply_max, needed)

    def ready_to_attack(self, s: MacroState) -> bool:
        return self._big_enough_to_attack(s) and not self._must_look(s)

    def _must_look(self, s: MacroState) -> bool:
        """Is the army ready to go, without knowing what it would run into?"""
        cfg = self.cfg
        if self._look_from is None or s.enemy_army_unseen_seconds < cfg.look_unseen_seconds:
            return False
        if self._looks >= cfg.look_scans:
            return s.game_seconds - self._last_recon < cfg.look_result_seconds
        return s.game_seconds - self._look_from < cfg.look_wait_seconds

    def _note_readiness(self, s: MacroState) -> None:
        """Start the clock for the look before an attack. Once per step."""
        if self.attacking or s.supply_used >= self.cfg.max_out_supply:
            self._look_from, self._looks = None, 0
        elif s.game_seconds < self.cfg.recon_from_seconds:
            pass  # an early push goes before there is energy for a scan
        elif not self._big_enough_to_attack(s):
            self._look_from, self._looks = None, 0
        elif self._look_from is None:
            self._look_from, self._looks = s.game_seconds, 0

    def _big_enough_to_attack(self, s: MacroState) -> bool:
        cfg = self.cfg
        if s.supply_used >= cfg.max_out_supply:
            return True
        if not s.stimpack_done and s.game_seconds < cfg.attack_requires_stim_until:
            return False
        return s.army_supply >= self.attack_threshold(s)

    def _trading_badly(self, s: MacroState) -> bool:
        """Whether the attack loses far more than it kills. Judged in blocks of
        ``bad_trade_value`` lost, so that an early success is not lived off."""
        cfg = self.cfg
        lost = s.army_value_lost - self._trade_from[0]
        if lost < cfg.bad_trade_value:
            return False
        killed = s.value_killed - self._trade_from[1]
        self._trade_from = (s.army_value_lost, s.value_killed)
        return lost > cfg.bad_trade_ratio * killed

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
            not self.attacking
            or s.base_threat_supply
            >= max(cfg.recall_threat_supply, cfg.recall_share * s.army_supply)
        ):
            self.attacking = False
            return Intent.DEFEND
        if s.proxies and not self.attacking and s.game_seconds < cfg.proxy_until_seconds:
            # Guns next to our base are taken out in one go or not at all:
            # Marines walking into them one by one is how a Cannon rush wins.
            # Those no gun covers are shot at as soon as there is anyone to.
            strong = s.army_supply >= s.proxy_guns * cfg.army_per_proxy_gun
            return Intent.DEFEND if strong or s.proxies_uncovered else Intent.RALLY
        if self.attacking:
            self._attack_peak = max(self._attack_peak, s.army_supply)
            floor = max(cfg.retreat_army_supply, cfg.retreat_fraction * self._attack_peak)
            beaten = s.army_supply < floor and s.supply_used < cfg.max_out_supply
            if self._trading_badly(s) or beaten:
                self.attacking = False
                self._failed_peak = self._attack_peak
                if self.orders.stance == "attack":
                    # Carried out and beaten: not the same order again.
                    self.orders = replace(self.orders, stance=RULES)
                return Intent.RALLY
            if self.orders.stance == "hold" and s.supply_used < cfg.max_out_supply:
                self.attacking = False
                return Intent.RALLY
            return Intent.ATTACK
        if self.orders.stance == "hold" and s.supply_used < cfg.max_out_supply:
            return Intent.RALLY
        ordered = self.orders.stance == "attack" and s.army_supply > cfg.retreat_army_supply
        if ordered or self.ready_to_attack(s):
            self.attacking = True
            self._attack_peak = s.army_supply
            self._trade_from = (s.army_value_lost, s.value_killed)
            return Intent.ATTACK
        return Intent.RALLY

    # ------------------------------------------------------------------

    def can_afford(self, s: MacroState, key: str) -> bool:
        minerals, gas = s.prices.get(key, (0, 0))
        return s.minerals >= minerals and s.vespene >= gas

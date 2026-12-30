"""Tests for reading the enemy's opening and for the answers to it."""

from __future__ import annotations

import math

import pytest

from bot.macro.build_order import (
    OPENINGS,
    STANCES,
    Intent,
    MacroConfig,
    MacroPlanner,
    MacroState,
)
from bot.macro.scouting import (
    GUNS,
    STORMABLE,
    Composition,
    EnemyMemory,
    EnemyView,
    Opening,
    Route,
    Sighting,
    armed,
    clear_spot,
    composition,
    first_target,
    marauder_share,
    nearly_down,
    read_opening,
    ring,
    share_out,
    tear_down_order,
    uncovered,
    under_fire,
)

HOME, ENEMY = (30.0, 30.0), (150.0, 150.0)


def early(**kw) -> MacroState:
    """1:30 into the game: one Barracks done, nothing in the way."""
    base = dict(
        minerals=400, vespene=50, supply_used=19, supply_cap=23, supply_left=4,
        workers=18, ideal_workers=16, bases=1, supply_depots=1, refineries=1,
        barracks=1, barracks_bare_idle=1, barracks_slots_free=1, game_seconds=90.0,
    )
    base.update(kw)
    return MacroState(**base)


# --------------------------------------------------------------------------
# reading the opening
# --------------------------------------------------------------------------


def test_nothing_seen_is_unknown_for_every_race():
    for race in ("Zerg", "Terran", "Protoss", "Random", ""):
        assert read_opening(EnemyView(race=race, now=100.0)) is Opening.UNKNOWN


def test_an_early_pool_is_a_rush_and_a_normal_one_is_not():
    assert read_opening(EnemyView("Zerg", 70.0, townhalls=1, production=1,
                                  first_production_started=18.0)) is Opening.RUSH
    assert read_opening(EnemyView("Zerg", 70.0, townhalls=2, production=1,
                                  first_production_started=48.0)) is Opening.ECONOMIC


def test_a_missing_natural_only_counts_when_we_looked_late_enough():
    looked = dict(race="Zerg", now=100.0, townhalls=1, production=1, first_production_started=45.0)
    assert read_opening(EnemyView(**looked, natural_seen_at=60.0)) is Opening.UNKNOWN
    assert read_opening(EnemyView(**looked, natural_seen_at=95.0)) is Opening.RUSH


@pytest.mark.parametrize("race", ["Terran", "Protoss"])
def test_production_without_an_expansion_is_a_rush(race: str):
    assert read_opening(EnemyView(race, 150.0, townhalls=1, production=3)) is Opening.RUSH
    assert read_opening(EnemyView(race, 130.0, townhalls=1, production=2,
                                  natural_seen_at=125.0)) is Opening.RUSH
    assert read_opening(EnemyView(race, 130.0, townhalls=1, production=2,
                                  natural_seen_at=80.0)) is Opening.UNKNOWN
    assert read_opening(EnemyView(race, 150.0, townhalls=2, production=3)) is Opening.ECONOMIC


def test_an_empty_main_means_the_buildings_are_elsewhere():
    empty = dict(race="Terran", townhalls=1, main_seen_seconds=20.0)
    assert read_opening(EnemyView(now=95.0, **empty)) is Opening.PROXY
    assert read_opening(EnemyView(now=60.0, **empty)) is Opening.UNKNOWN
    glance = dict(empty, main_seen_seconds=3.0)
    assert read_opening(EnemyView(now=95.0, **glance)) is Opening.UNKNOWN


def test_a_forge_and_no_gateway_is_the_start_of_a_cannon_rush():
    v = EnemyView("Protoss", 65.0, townhalls=1, forge=True, main_seen_seconds=15.0)
    assert read_opening(v) is Opening.PROXY


def test_enemy_buildings_next_to_us_are_a_proxy_whatever_else_was_seen():
    v = EnemyView("Protoss", 100.0, townhalls=2, production=2, proxies=1)
    assert read_opening(v) is Opening.PROXY
    assert read_opening(EnemyView("Protoss", 600.0, townhalls=3, proxies=1)) is Opening.ECONOMIC


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------


def test_memory_tells_a_proxy_from_an_enemy_base():
    m = EnemyMemory(HOME, ENEMY)
    m.observe(80.0, [
        Sighting("PYLON", 45.0, 40.0),
        Sighting("GATEWAY", 140.0, 150.0),
        Sighting("ASSIMILATOR", 33.0, 25.0),
        Sighting("NEXUS", *ENEMY),
    ], sees_main=True, sees_natural=False)
    assert [p.name for p in m.proxies()] == ["PYLON"]
    v = m.view("Protoss", 80.0)
    assert (v.proxies, v.production, v.townhalls, v.natural_seen_at) == (1, 1, 1, -1.0)


def test_a_building_seen_twice_is_one_building_and_can_be_forgotten():
    m = EnemyMemory(HOME, ENEMY)
    for now, progress in ((60.0, 0.2), (75.0, 0.5)):
        m.observe(now, [Sighting("PHOTONCANNON", 40.0, 40.0, progress)],
                  sees_main=False, sees_natural=False)
    assert len(m.proxies()) == 1 and m.proxies()[0].progress == 0.5
    m.forget(40.0, 40.0)
    assert m.proxies() == []


def test_the_pool_is_dated_from_its_progress():
    m = EnemyMemory(HOME, ENEMY)
    m.observe(64.0, [Sighting("SPAWNINGPOOL", 145.0, 150.0, 1.0)], sees_main=True, sees_natural=False)
    assert m.view("Zerg", 64.0).first_production_started == pytest.approx(18.0)
    m = EnemyMemory(HOME, ENEMY)
    m.observe(70.0, [Sighting("SPAWNINGPOOL", 145.0, 150.0, 0.5)], sees_main=True, sees_natural=False)
    assert m.view("Zerg", 70.0).first_production_started == pytest.approx(47.0)


def test_time_in_the_enemy_main_adds_up_only_while_we_see_it():
    m = EnemyMemory(HOME, ENEMY)
    for now, sees in ((60.0, True), (65.0, True), (70.0, False), (75.0, True)):
        m.observe(now, [], sees_main=sees, sees_natural=False)
    assert m.view("Terran", 75.0).main_seen_seconds == pytest.approx(10.0)


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------


def test_a_route_goes_through_its_points_and_ends():
    r = Route([(0.0, 0.0), (10.0, 0.0)], arrive=1.0)
    assert r.next((5.0, 5.0), 0.0) == (0.0, 0.0)
    assert r.next((0.5, 0.0), 1.0) == (10.0, 0.0)
    assert r.next((9.5, 0.0), 2.0) is None


def test_a_point_that_cannot_be_reached_is_given_up():
    r = Route([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)], arrive=1.0, limit=5.0)
    r.next((0.0, 0.0), 0.0)
    assert r.next((3.0, 0.0), 4.0) == (10.0, 0.0)
    assert r.next((3.0, 0.0), 5.1) == (20.0, 0.0)


def test_a_ring_starts_on_the_side_we_come_from():
    points = ring((0.0, 0.0), 10.0, (50.0, 0.0), points=4)
    assert points[0] == pytest.approx((10.0, 0.0))
    assert all(math.hypot(*p) == pytest.approx(10.0) for p in points)


# --------------------------------------------------------------------------
# what the planner makes of it
# --------------------------------------------------------------------------


@pytest.mark.parametrize("opening", [Opening.RUSH, Opening.PROXY])
def test_a_scouted_rush_changes_the_build_before_anyone_arrives(opening: Opening):
    rich = dict(minerals=900)
    calm = MacroPlanner().plan(early(**rich))
    assert Intent.EXPAND in calm and Intent.BUILD_BUNKER not in calm
    # Reaper-safe opening trains a first Marine before attaching a Reactor
    # when the enemy is not yet confirmed economic.
    assert Intent.TRAIN_MARINE in calm
    p = MacroPlanner()
    plan = p.plan(early(enemy_opening=opening, **rich))
    assert p.rush_active
    assert Intent.EXPAND not in plan
    assert Intent.TRAIN_MARINE in plan and Intent.BUILD_REACTOR not in plan
    assert Intent.BUILD_BUNKER in plan and Intent.BUILD_BARRACKS in plan


def test_an_economic_or_unknown_opening_changes_nothing():
    for opening in (Opening.ECONOMIC, Opening.UNKNOWN):
        assert MacroPlanner().plan(early(enemy_opening=opening)) == MacroPlanner().plan(early())


def test_an_old_read_does_not_hold_the_build_back_for_ever():
    p = MacroPlanner()
    p.plan(early(enemy_opening=Opening.RUSH, game_seconds=200.0))
    assert p.rush_alert(early(enemy_opening=Opening.RUSH, game_seconds=239.0))
    assert not p.rush_alert(early(enemy_opening=Opening.RUSH, game_seconds=360.0))


def test_a_guessed_proxy_is_dropped_once_their_second_base_is_found():
    p = MacroPlanner()
    p.plan(early(enemy_opening=Opening.PROXY, game_seconds=76.0))
    assert p.rush_alert(early(enemy_opening=Opening.UNKNOWN, game_seconds=80.0))
    assert not p.rush_alert(early(enemy_opening=Opening.ECONOMIC, game_seconds=81.0))
    assert not p.rush_alert(early(enemy_opening=Opening.UNKNOWN, game_seconds=90.0))


@pytest.mark.parametrize("sign", [
    dict(enemy_opening=Opening.PROXY, proxies=1),
    dict(enemy_opening=Opening.RUSH),
    dict(enemy_opening=Opening.PROXY, enemy_in_our_base=True, base_threat_supply=4.0),
])
def test_what_was_really_seen_keeps_the_alert_up_whatever_they_build_at_home(sign):
    p = MacroPlanner()
    p.plan(early(game_seconds=76.0, **sign))
    assert p.rush_alert(early(enemy_opening=Opening.ECONOMIC, game_seconds=81.0))


def test_scvs_go_for_buildings_next_to_us_until_a_gun_is_finished():
    p = MacroPlanner()
    assert p.militia_wanted(early(proxies=1)) == 6
    assert p.militia_wanted(early(proxies=5)) == 12
    assert p.militia_wanted(early(proxies=5, workers=9)) == 3
    assert p.militia_wanted(early(proxies=2, proxy_guns=1)) == 0
    assert p.militia_wanted(early(proxies=1, army_supply=10.0)) == 0
    assert p.militia_wanted(early(proxies=1, game_seconds=500.0)) == 0


def test_a_single_gun_on_our_mineral_line_is_stormed_but_not_more():
    p = MacroPlanner()
    assert p.militia_wanted(early(proxies=2, proxy_guns=1, proxy_guns_on_base=1, workers=16)) == 8
    assert p.militia_wanted(early(proxies=1, proxy_guns=1, proxy_guns_on_base=1, workers=9)) == 7
    assert p.militia_wanted(early(proxies=1, proxy_guns=1, proxy_guns_on_base=1, workers=5)) == 3
    assert p.militia_wanted(early(proxies=3, proxy_guns=2, proxy_guns_on_base=2, workers=16)) == 0
    assert p.militia_wanted(early(proxies=4, proxy_guns=3, proxy_guns_on_base=3, workers=16)) == 0


def test_what_no_gun_covers_is_torn_down_however_many_guns_stand_elsewhere():
    """A person put Cannons on two sides of the main. With two of them up the
    SCVs stood by while the next ones were built beside the townhall."""
    p = MacroPlanner()
    up = dict(proxies=5, proxy_guns=2, workers=19)
    assert p.militia_wanted(early(**up)) == 0
    assert p.militia_wanted(early(**up, proxies_uncovered=1)) == 6
    assert p.militia_wanted(early(**up, proxies_uncovered=2)) == 12
    assert p.stance(early(**up)) == Intent.RALLY
    assert p.stance(early(**up, proxies_uncovered=1)) == Intent.DEFEND
    outside, inside = at("PHOTONCANNON", 13), at("PYLON", 0, 8)
    assert uncovered([outside, inside], [outside]) == [inside]
    assert uncovered([outside, at("PYLON", 9, 3)], [outside]) == []


def test_scvs_split_over_two_building_sites():
    near, far = (10.0, 0.0), (-30.0, 0.0)
    workers = {i: (-29.0, float(i)) for i in range(4)} | {i: (0.0, float(i)) for i in range(4, 12)}
    plan = share_out(workers, [near, far], each=8)
    assert [plan[i] for i in range(4)] == [1] * 4
    assert [plan[i] for i in range(4, 12)] == [0] * 8
    assert share_out(workers, [near], each=8) == dict.fromkeys(workers, 0)
    assert share_out({}, [near], each=8) == {}


def test_every_building_going_up_is_listed_most_urgent_first():
    home = (0.0, 0.0)
    pylon, a, b = at("PYLON", 10), at("PHOTONCANNON", 12, 0, 0.4), at("PHOTONCANNON", 8, 0, 0.2)
    alone = at("PYLON", -25)
    order = tear_down_order([alone, a, b, pylon], home)
    assert order[0] is pylon and order[-1] is alone and len(order) == 4
    assert tear_down_order([], home) == []


def test_a_building_about_to_fall_is_finished_under_fire():
    assert nearly_down(150.0, 8)
    assert not nearly_down(400.0, 8)
    assert not nearly_down(20.0, 1)


def test_the_army_does_not_wait_under_a_gun():
    gun = at("PHOTONCANNON", 9, 9)
    assert clear_spot((7.0, 3.0), (0.0, 0.0), []) == (7.0, 3.0)
    x, y = clear_spot((7.0, 3.0), (0.0, 0.0), [gun])
    assert not under_fire(x, y, [gun], 1.5) and math.hypot(x, y) < 9.0


def test_a_finished_bunker_is_left_to_the_army():
    """Marines inside kill SCVs as fast as they come: the executor does not
    count a Bunker as one to storm, and then none are sent."""
    assert "BUNKER" not in STORMABLE and "BUNKER" in GUNS
    p = MacroPlanner()
    bunker = dict(proxies=1, proxy_guns=1, proxy_guns_on_base=0, workers=22)
    assert p.militia_wanted(early(**bunker)) == 0
    assert p.stance(early(**bunker, army_supply=4.0)) is Intent.RALLY
    assert p.stance(early(**bunker, army_supply=8.0)) is Intent.DEFEND


def at(name, x, y=0.0, progress=1.0):
    return Sighting(name, x, y, progress)


def test_what_flies_over_or_times_out_is_not_a_proxy():
    m = EnemyMemory(HOME, ENEMY)
    m.observe(200.0, [at("BARRACKSFLYING", 30, 30), at("AUTOTURRET", 32, 30)],
              sees_main=False, sees_natural=False)
    assert m.proxies() == []
    m.observe(200.0, [at("BARRACKS", 30, 30)], sees_main=False, sees_natural=False)
    assert len(m.proxies()) == 1


def test_barracks_in_the_open_can_be_forgotten_once_destroyed():
    m = EnemyMemory(HOME, ENEMY)
    m.observe(80.0, [at("BARRACKS", 70, 70)], sees_main=False, sees_natural=False)
    assert m.proxies() == [] and len(m.on_our_side()) == 1
    m.forget(70.0, 70.0)
    assert m.view("Terran", 100.0).forward == 0


def test_barracks_in_the_open_on_our_side_are_a_proxy():
    m = EnemyMemory(HOME, ENEMY)
    m.observe(75.0, [Sighting("BARRACKS", 70.0, 70.0, 0.5)], sees_main=False, sees_natural=False)
    v = m.view("Terran", 75.0)
    # Too far away to send SCVs at, near enough to know what is coming.
    assert (v.proxies, v.forward) == (0, 1)
    assert read_opening(v) is Opening.PROXY
    m = EnemyMemory(HOME, ENEMY)
    m.observe(75.0, [Sighting("BARRACKS", 120.0, 120.0, 0.5)], sees_main=False, sees_natural=False)
    assert m.view("Terran", 75.0).forward == 0


def test_a_cannon_shoots_only_when_finished_and_powered():
    ready, growing = at("PHOTONCANNON", 12), at("PHOTONCANNON", 13, progress=0.9)
    # Finished with no Pylon known: it stands on one we have not seen.
    assert armed([ready, growing]) == [ready]
    # Its Pylon is gone: that one we do know about.
    assert armed([ready, growing], lost=[at("PYLON", 10)]) == []
    assert armed([ready, at("PYLON", 9)], lost=[at("PYLON", 10)]) == [ready]
    assert armed([ready, at("PYLON", 10, progress=0.9)]) == []
    assert armed([ready, growing, at("PYLON", 10)]) == [ready]
    assert armed([ready, at("PYLON", 30)]) == [ready]
    assert armed([at("BUNKER", 10)]) == [at("BUNKER", 10)]


def test_killing_the_pylon_is_remembered():
    m = EnemyMemory(HOME, ENEMY)
    x, y = HOME[0] + 10.0, HOME[1]
    pylon, gun = Sighting("PYLON", x, y), Sighting("PHOTONCANNON", x + 2.0, y)
    m.observe(100.0, [pylon, gun], sees_main=False, sees_natural=False)
    assert armed(m.proxies(), m.lost_pylons) == [gun]
    m.forget(x, y)
    assert armed(m.proxies(), m.lost_pylons) == []


def test_a_proxy_nobody_has_seen_for_a_minute_stops_holding_us_back():
    m = EnemyMemory(HOME, ENEMY)
    gun = Sighting("PHOTONCANNON", HOME[0] + 10.0, HOME[1])
    m.observe(100.0, [gun], sees_main=False, sees_natural=False)
    m.observe(150.0, [], sees_main=False, sees_natural=False)
    assert m.proxies() == [gun]
    m.observe(170.0, [], sees_main=False, sees_natural=False)
    assert m.proxies() == []
    m.observe(171.0, [gun], sees_main=False, sees_natural=False)
    assert m.proxies() == [gun]


def test_scvs_are_not_baited_into_a_bunker_by_the_workers_around_it():
    p = MacroPlanner()
    raid = dict(enemy_in_our_base=True, base_threat_supply=5.0, base_threat_melee_supply=5.0, workers=20)
    assert p.militia_wanted(early(**raid)) > 0
    assert p.militia_wanted(early(**raid, proxies=1, proxy_guns=1, proxy_bunkers=1)) == 0


def test_the_pylon_that_alone_powers_the_guns_goes_first():
    home = (0.0, 0.0)
    pylon, a, b = at("PYLON", 10), at("PHOTONCANNON", 12, progress=0.2), at("PHOTONCANNON", 8, progress=0.8)
    assert first_target([a, pylon, b], home) is pylon
    # A second Pylon that is not finished powers nothing yet.
    assert first_target([a, pylon, b, at("PYLON", 9, 3, 0.5)], home) is pylon
    # Once it is, neither is worth it any more: the gun nearest to done.
    assert first_target([a, pylon, b, at("PYLON", 9, 3)], home) is b
    assert first_target([a, pylon], home) is a
    assert first_target([pylon, at("PYLON", 5, progress=0.5)], home) is pylon
    assert first_target([], home) is None


def test_scvs_finish_the_building_they_started_on():
    home = (0.0, 0.0)
    pylon, second = at("PYLON", 10), at("PYLON", 9, 3)
    a, b = at("PHOTONCANNON", 12, progress=0.2), at("PHOTONCANNON", 8, progress=0.8)
    assert first_target([a, pylon, b, second], home, current=pylon) is pylon
    assert first_target([a, pylon, b, second], home, current=a) is a
    assert first_target([a, pylon, b], home, current=a) is pylon
    assert first_target([a, b, second, pylon], home, current=at("PYLON", 40)) is b
    # ... unless something has started to shoot in the meantime.
    ready = at("PHOTONCANNON", 11)
    assert first_target([a, ready, pylon, second], home, current=a) is ready


def test_marines_do_not_walk_into_finished_guns_one_by_one():
    p = MacroPlanner()
    few = early(proxies=2, proxy_guns=2, army_supply=10.0)
    many = early(proxies=2, proxy_guns=2, army_supply=16.0)
    assert p.stance(few) is Intent.RALLY
    assert p.stance(many) is Intent.DEFEND
    assert p.stance(early(proxies=1, army_supply=2.0)) is Intent.DEFEND


def test_marines_in_a_bunker_count_when_deciding_whether_scvs_must_fight():
    raid = dict(enemy_in_our_base=True, base_threat_supply=4.0, base_threat_melee_supply=4.0)
    assert MacroPlanner().militia_wanted(early(**raid)) == 8
    assert MacroPlanner().militia_wanted(early(**raid, garrison_supply=4.0)) == 0


# --------------------------------------------------------------------------
# later: composition, scans, air
# --------------------------------------------------------------------------


def test_composition_sorts_by_what_can_fight_it():
    c = composition({"ROACH": 10.0, "MUTALISK": 6.0, "ZERGLING": 4.0})
    assert (c.armored, c.air, c.other, c.total) == (10.0, 6.0, 4.0, 20.0)


def test_marauders_follow_the_enemy_army():
    assert marauder_share(Composition(), 0.3) == 0.3
    assert marauder_share(Composition(other=5.0), 0.3) == 0.3, "too little seen to judge"
    assert marauder_share(Composition(armored=20.0), 0.3) == pytest.approx(0.5)
    assert marauder_share(Composition(air=20.0), 0.3) == pytest.approx(0.12)
    mixed = marauder_share(Composition(armored=10.0, other=10.0), 0.3)
    assert 0.12 < mixed < 0.5


def late(**kw) -> MacroState:
    base = dict(minerals=100, supply_used=80, supply_cap=120, supply_left=40, workers=44,
                ideal_workers=44, bases=2, supply_depots=9, refineries=3, bunkers=1, barracks=5,
                engineering_bays=1, army_supply=30.0, stimpack_done=True, game_seconds=420.0,
                enemy_base_known=True, scout_sent=True, enemy_army_unseen_seconds=120.0,
                orbital_energy_charges=1)
    base.update(kw)
    return MacroState(**base)


def test_a_scan_looks_at_the_enemy_now_and_then():
    p = MacroPlanner()
    plan = p.plan(late())
    assert plan.count(Intent.SCAN) == 1 and Intent.CALL_MULE not in plan
    assert Intent.SCAN not in p.plan(late(game_seconds=500.0)), "too soon after the last"
    assert Intent.SCAN in p.plan(late(game_seconds=575.0))


@pytest.mark.parametrize("kw", [
    dict(game_seconds=200.0),
    dict(enemy_army_unseen_seconds=10.0),
    dict(orbital_energy_charges=0),
    dict(cloak_tech_seen=True),
    dict(enemy_in_our_base=True, base_threat_supply=1.0),
])
def test_no_scan_when_it_is_not_worth_one(kw: dict):
    assert Intent.SCAN not in MacroPlanner().plan(late(**kw))


def test_an_air_force_gets_missile_turrets():
    p = MacroPlanner()
    assert p.turrets_wanted(late()) == 0
    assert p.turrets_wanted(late(enemy_composition=Composition(air=8.0))) == 1


# --------------------------------------------------------------------------
# our own openings
# --------------------------------------------------------------------------


def test_the_standard_opening_is_the_default_config():
    assert OPENINGS["standard"] == MacroConfig()


def test_the_proxy_opening_builds_two_barracks_forward_and_the_rest_at_home():
    p = MacroPlanner(OPENINGS["proxy"])
    first = p.plan(early(barracks=0, barracks_bare_idle=0, barracks_slots_free=0, game_seconds=45.0))
    assert first.count(Intent.BUILD_PROXY_BARRACKS) == 2 and Intent.BUILD_BARRACKS not in first
    third = p.plan(early(barracks=2, barracks_slots_free=0, barracks_bare_idle=0))
    assert Intent.BUILD_PROXY_BARRACKS not in third and Intent.BUILD_BARRACKS in third


def test_an_early_attack_opening_attacks_early_and_the_standard_one_does_not():
    s = early(army_supply=15.0, marines=15, game_seconds=200.0)
    assert MacroPlanner().stance(s) is Intent.RALLY
    for name in ("proxy", "marines"):
        assert MacroPlanner(OPENINGS[name]).stance(s) is Intent.ATTACK


@pytest.mark.parametrize("name", ["standard", "proxy", "marines"])
def test_every_opening_hands_over_to_the_standard_build(name: str):
    p = MacroPlanner(OPENINGS[name])
    plan = p.plan(late(game_seconds=400.0))
    assert p.cfg == MacroConfig()
    assert plan[-1] in STANCES


def test_after_a_rush_that_failed_the_money_goes_into_a_base():
    def expands(**kw):
        p = MacroPlanner()
        p.plan(early(proxies=1, game_seconds=140.0))
        return p.should_expand(early(**{**dict(
            game_seconds=220.0, supply_used=33, barracks=3, workers=19, minerals=200), **kw}))
    assert not expands(army_supply=10.0)
    assert expands(army_supply=10.0, garrison_supply=8.0)
    assert expands(army_supply=10.0, minerals=500)
    assert not expands(army_supply=4.0, minerals=500)
    assert not expands(army_supply=10.0, minerals=500, proxies=1)

"""Examples for the strategy model from replays: read off the right moment."""

from __future__ import annotations

import numpy as np
import pytest

from bot.macro.strategy import FEATURES, HEADS, SIZES
from train.replays import LEFT_OUT, Log, Side, Unit, _follow, _Reader, one_replay

HOME, FOE = (20.0, 20.0), (120.0, 120.0)
GROWTH, ARMY, STANCE, TRICK, AIR = (list(HEADS).index(h) for h in ("growth", "army", "stance", "trick", "air"))


def stat(**changes) -> list[int]:
    row = [0] * 31
    row[0], row[4], row[29], row[30] = 100, 30, 60 * 4096, 80 * 4096
    return row


def game(*units: Unit, end: float = 900.0, fighting=()) -> Log:
    log = Log(races={1: "Terran", 2: "Protoss"}, winner=1)
    log.units = [Unit(1, "CommandCenter", 0.0, HOME, 0.0), Unit(2, "Nexus", 0.0, FOE, 0.0),
                 # An enemy with nothing to see would read as one building next to us.
                 Unit(2, "Gateway", 30.0, FOE, 76.0), Unit(2, "Nexus", 60.0, (100.0, 120.0), 131.0),
                 Unit(1, "Barracks", 40.0, HOME, 86.0), *units]
    log.stats = {p: [(float(t), stat()) for t in range(0, int(end) + 1, 10)] for p in (1, 2)}
    log.fighting = list(fighting)
    return log


def made(name: str, n: int, since: float, every: float = 5.0) -> list[Unit]:
    return [Unit(1, name, since + i * every, HOME, since + i * every) for i in range(n)]


def picked(rows, t: float, head: int) -> str | None:
    i = int(rows["choice"][np.flatnonzero(rows["t"] == t)[0], head])
    return None if i == LEFT_OUT else list(HEADS.values())[head][i]


def test_numbers_are_read_as_the_replay_stores_them():
    assert _Reader(bytes([9, 0b10])).value() == 1
    assert _Reader(bytes([9, 0b11])).value() == -1
    assert _Reader(bytes([9, 0x80, 0x01])).value() == 64
    assert _Reader(bytes([0, 4, 9, 2, 2, 4, 72, 105])).value() == [1, b"Hi"]
    with pytest.raises(EOFError):
        _Reader(bytes([2, 20, 1])).value()


def test_units_are_followed_from_birth_to_death_and_fight_where_they_stand():
    log = Log(races={1: "Terran", 2: "Zerg"}, winner=1)
    _follow(log, [
        (10.0, 1, [7, 1, b"Marine", 1, 1, 50, 60]), (12.0, 6, [9, 1, b"Barracks", 1, 1, 40, 44]),
        (13.0, 1, [11, 1, b"Egg", 2, 2, 90, 90]), (20.0, 4, [11, 1, b"Zergling"]),
        (58.0, 7, [9, 1]), (60.0, 8, [7, [0, 52, 61, 4, 53, 62]]), (61.0, 2, [7, 1, 2, 53, 61]),
        (70.0, 5, [1, b"Stimpack", 1]),
    ])
    marine, barracks, ling = log.units
    assert (marine.at, marine.died) == ((50, 60), 61.0) and (barracks.born, barracks.ready) == (12.0, 58.0)
    assert ling.name == "Zergling" and log.upgrades[1] == {"Stimpack": 70.0}
    assert [(u.name, at) for _, u, at in log.fighting] == [("Marine", (52, 61)), ("Zergling", (53, 62))]


def test_a_base_begun_soon_after_is_the_choice_to_expand_and_not_before_or_once_begun():
    rows = Side(game(Unit(1, "CommandCenter", 200.0, (30.0, 50.0), 271.0)), 1).examples()
    assert picked(rows, 180.0, GROWTH) == "expand"
    assert picked(rows, 120.0, GROWTH) == "army"
    assert picked(rows, 210.0, GROWTH) == "army", "it is under way already"


def test_only_what_is_over_by_now_tells_what_the_player_is_doing():
    tanks = made("SiegeTank", 12, 400.0, 20.0)
    rows = Side(game(*made("Marine", 40, 100.0, 7.0), *tanks), 1).examples()
    row = lambda t: dict(zip(FEATURES, rows["x"][np.flatnonzero(rows["t"] == t)[0]]))
    assert picked(rows, 390.0, ARMY) == "mech"
    assert row(390.0)["makes_mech"] == 0 == row(390.0)["rule_army_mech"], "that would give the answer away"
    assert row(600.0)["makes_mech"] == 1


def test_most_of_the_army_fighting_at_their_place_is_an_attack_and_a_few_are_not():
    army = made("Marine", 30, 100.0)
    out = [(520.0, u, (100.0, 100.0)) for u in army[:20]]
    assert picked(Side(game(*army, fighting=out), 1).examples(), 480.0, STANCE) == "attack"
    raid = [(520.0, u, (100.0, 100.0)) for u in army[:6]]
    assert picked(Side(game(*army, fighting=raid), 1).examples(), 480.0, STANCE) is None
    at_home = [(520.0, u, (30.0, 30.0)) for u in army]
    assert picked(Side(game(*army, fighting=at_home), 1).examples(), 480.0, STANCE) == "hold"


def test_a_few_marines_in_their_mineral_line_are_a_drop_when_there_were_ships_for_it():
    marines, ships = made("Marine", 40, 100.0), made("Medivac", 2, 350.0)
    few = [(520.0, u, (118.0, 116.0)) for u in marines[:12]]
    all_of_them = [(520.0, u, (118.0, 116.0)) for u in marines]
    at = lambda units, fighting: picked(Side(game(*units, fighting=fighting), 1).examples(), 480.0, TRICK)
    assert at(marines + ships, few) == "drop"
    assert at(marines + ships, all_of_them) == "rules" == at(marines + ships, [])
    assert at(marines, few) is None, "our bot could not have dropped"


def test_vikings_are_counted_and_the_enemy_is_seen_late():
    vikings = made("VikingFighter", 7, 400.0)
    carrier = Unit(2, "Carrier", 410.0, FOE, 410.0)
    side = Side(game(*vikings, carrier), 1)
    assert picked(side.examples(), 360.0, AIR) == "fleet"
    assert side.state(420.0).enemy_composition.air == 0 < side.state(450.0).enemy_composition.air


def test_rows_fit_the_model_and_the_first_teaches_nothing():
    rows = Side(game(), 1).examples()
    assert rows["x"].shape[1] == len(FEATURES) and rows["masks"].shape[1] == sum(SIZES)
    assert (rows["choice"][0] == LEFT_OUT).all() and rows["masks"][0, 1:SIZES[0]].all()
    assert rows["won"].all()


def test_a_broken_file_is_reported_and_does_not_stop_the_run():
    pytest.importorskip("mpyq")
    assert isinstance(one_replay(b"not a replay"), str)

"""Choosing how to take a battle, learning it, and what the choices rest on."""

from __future__ import annotations

import numpy as np
import pytest

from bot.macro.evacuate import STAY_AWAY_SECONDS, Evacuation
from bot.tactics.battle import (
    CHARGE, DECIDE_EVERY_SECONDS, DIVE, FALL_BACK, FEATURES, OPTIONS, RULES, SET_UP, SPARE_VIKINGS,
    Battle, BattleChoice, BattleNet, encode, legal,
)
from bot.tactics.siege import ASSAULT_LASTS, ASSAULT_PATIENCE, Assault

GUN = np.array([[20.0, 0.0]])


def test_what_cannot_be_done_is_not_offered():
    assert not legal(Battle(tanks=1), at_home=False)[SET_UP]
    assert legal(Battle(tanks=2, infantry=5, flyers=6, enemy_air=6, vikings=1), at_home=False).all()
    assert not legal(Battle(infantry=5, enemy_air=6), at_home=False)[DIVE], "nothing big to dive at"
    assert not legal(Battle(enemy_air=6), at_home=False)[SPARE_VIKINGS]
    assert not legal(Battle(tanks=2), at_home=True)[FALL_BACK]


def test_every_feature_has_a_scale():
    assert encode(Battle()).shape == (len(FEATURES),)


def net(best: int) -> BattleNet:
    b2 = np.zeros(len(OPTIONS))
    b2[best] = 1.0
    n = len(FEATURES)
    return BattleNet({"w1": np.zeros((n, 2)), "b1": np.zeros(2),
                      "w2": np.zeros((2, len(OPTIONS))), "b2": b2})


def test_the_best_legal_option_is_taken_and_stood_by():
    choice = BattleChoice(net(SET_UP))
    assert choice.pick(Battle(tanks=3), at_home=False, now=10.0) == SET_UP
    choice.net = net(CHARGE)
    assert choice.pick(Battle(tanks=3), at_home=False, now=12.0) == SET_UP
    assert choice.pick(Battle(tanks=0), at_home=False, now=13.0) == CHARGE, "the Tanks are gone"
    choice.net = net(FALL_BACK)
    later = 13.0 + DECIDE_EVERY_SECONDS
    assert choice.pick(Battle(), at_home=True, now=later) == RULES


def test_recorded_choices_are_random_and_carry_their_probability(tmp_path):
    choice = BattleChoice(net(CHARGE), explore=True, seed=1)
    seen = [choice.pick(Battle(tanks=3, infantry=5, flyers=6, enemy_air=6, vikings=1), at_home=False, now=10.0 * i) for i in range(300)]
    assert set(seen) == set(range(len(OPTIONS)))
    assert {round(row[4], 3) for row in choice.rows} == {0.05, 0.75}
    choice.note_score(0.0, 0, 0)
    choice.save_game(str(tmp_path / "a.npz"), won=1.0)
    path = tmp_path / "m.npz"
    choice.net.save(str(path))
    assert np.allclose(BattleNet.load(str(path)).worth(encode(Battle())), choice.net.worth(encode(Battle())))


def test_it_learns_to_set_up_against_guns_and_to_charge_without(tmp_path):
    pytest.importorskip("torch")
    from train.battle import fit, load, report

    rng = np.random.default_rng(0)
    for game in range(12):
        choice = BattleChoice(explore=True, seed=game)
        balance = 0.0
        for i in range(60):
            now = 40.0 * i
            guns = float(rng.integers(0, 2) * 4)
            choice.note_score(now, balance, 0.0)
            pick = choice.pick(Battle(tanks=4, guns=guns), at_home=False, now=now)
            balance += 1000.0 if pick == (SET_UP if guns else CHARGE) else -500.0
            choice.note_score(now + 20.0, balance, 0.0)
        choice.save_game(str(tmp_path / f"{game}.npz"), won=0.5)
    data = load([str(tmp_path)])
    learned = fit(data)
    assert learned.worth(encode(Battle(tanks=4, guns=4))).argmax() == SET_UP
    assert learned.worth(encode(Battle(tanks=4))).argmax() == CHARGE
    told = report(data)
    assert told["model"] > 0.8 > told["always rules"]


def test_nobody_storms_before_our_tanks_are_dug_in_within_reach():
    assault = Assault(enough=3)
    tanks = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    no, yes = np.zeros(3, dtype=bool), np.ones(3, dtype=bool)
    assert not assault.go(GUN, tanks, no, 0.0)
    assert not assault.go(GUN, tanks, yes, 1.0), "dug in, but too far back"
    assert assault.go(GUN, tanks + [6.0, 0.0], yes, 2.0)
    assert assault.go(GUN, tanks, no, 2.0 + ASSAULT_LASTS - 1), "seen through"


def test_it_does_not_wait_for_tanks_that_are_few_or_never_come():
    far = np.zeros((3, 2))
    no = np.zeros(3, dtype=bool)
    assert Assault(enough=3).go(GUN, far[:2], no[:2], 0.0)
    assault = Assault(enough=3)
    waited = [t for t in range(60) if assault.go(GUN, far, no, float(t))]
    assert waited[0] == ASSAULT_PATIENCE + 1


def test_scvs_leave_a_base_that_cannot_be_held_and_come_back():
    e = Evacuation()
    assert e.update({1: (0, 0), 2: (10, 4)}, 0.0) == {2}
    assert e.update({1: (0, 0), 2: (0, 0)}, STAY_AWAY_SECONDS - 1) == {2}
    assert e.update({1: (0, 0), 2: (0, 0)}, STAY_AWAY_SECONDS + 1) == set()


def test_scvs_stay_with_an_army_a_small_raid_or_nowhere_to_go():
    assert Evacuation().update({1: (0, 0), 2: (10, 12)}, 0.0) == set()
    assert Evacuation().update({1: (0, 0), 2: (4, 0)}, 0.0) == set()
    assert Evacuation().update({1: (20, 0), 2: (20, 0)}, 0.0) == set()


def test_games_from_before_an_option_was_added_still_count(tmp_path):
    pytest.importorskip("torch")
    from train.battle import load

    n, known = 3, len(FEATURES) - 3
    np.savez(tmp_path / "old.npz", t=np.arange(n), x=np.ones((n, known)), masks=np.ones((n, 4), dtype=bool),
             choice=np.zeros(n, dtype=int), p=np.full(n, 0.25), scores=np.array([[0.0, 0, 0], [99.0, 0, 0]]),
             features=np.array(FEATURES[:known]), options=np.array(OPTIONS[:4]))
    data = load([str(tmp_path)])
    assert data.x.shape == (n, len(FEATURES)) and not data.masks[:, DIVE:].any()
    assert np.allclose(data.x[0, known:], encode(Battle())[known:])


def test_a_lower_danger_also_clears_the_base_for_two_adepts():
    assert Evacuation().update({1: (0, 0), 2: (4, 0)}, 0.0, danger=4.0) == {2}

"""The strategy model and how the planner carries out its orders."""

from __future__ import annotations

import numpy as np
import pytest

from bot.macro.build_order import OPENINGS, Intent, MacroPlanner, MacroState
from bot.macro.scouting import Opening
from bot.macro.strategy import (
    DECIDE_EVERY_SECONDS, FEATURES, HEADS, KEEP_ARMY_SECONDS, RULES, SIZES,
    Orders, Strategist, StrategyNet, features, legal,
)
from tests.test_build_order import state


def ordered(**orders) -> MacroPlanner:
    planner = MacroPlanner()
    planner.orders = Orders(**orders)
    return planner


def option(head: str, name: str) -> int:
    return HEADS[head].index(name)


def favouring(**wanted: str) -> StrategyNet:
    """A network that all but always picks these options."""
    net = StrategyNet.fresh()
    at = 0
    for head, options in HEADS.items():
        if head in wanted:
            net.weights["b2"][at + options.index(wanted[head])] = 50.0
        at += len(options)
    return net


def test_the_features_are_as_many_as_their_names_and_bounded():
    x = features(state(minerals=99999), MacroPlanner(), "Zerg", 140.0)
    assert x.shape == (len(FEATURES),)
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 3


def test_the_features_tell_the_race_and_the_scouted_opening():
    x = dict(zip(FEATURES, features(state(enemy_opening=Opening.PROXY), MacroPlanner(), "Protoss", 1.0)))
    assert x["against_protoss"] == 1 and x["against_zerg"] == 0
    assert x["reads_proxy"] == 1 and x["reads_unknown"] == 0


def test_a_fresh_model_mostly_leaves_it_to_the_rules_but_tries_everything_legal():
    s, planner = state(game_seconds=600.0, army_supply=40.0), MacroPlanner()
    for p in StrategyNet.fresh().probabilities(
        features(s, planner, "Zerg", 140.0), legal(s, planner, start=False)
    ):
        assert p.sum() == pytest.approx(1.0) and p[0] > 0.7


def test_without_exploring_a_fresh_model_plays_exactly_the_rules():
    strategist = Strategist(StrategyNet.fresh(), seed=1)
    planner = MacroPlanner()
    assert strategist.open(MacroState(), planner, "Zerg", 140.0) == RULES
    for t in range(0, 1200, 30):
        orders = strategist.orders(state(game_seconds=float(t)), planner, "Zerg", 140.0)
        assert orders == Orders()


def test_a_choice_that_is_not_legal_is_never_drawn():
    strategist = Strategist(favouring(stance="attack"), explore=True, seed=1)
    s = state(army_supply=0.0, game_seconds=400.0)
    for i in range(50):
        strategist._next = 0.0
        assert strategist.orders(s, MacroPlanner(), "Zerg", 140.0).stance != "attack"


def test_the_opening_is_only_chosen_at_the_start():
    s, planner = state(game_seconds=600.0), MacroPlanner()
    assert legal(s, planner, start=True)[0].all()
    assert legal(s, planner, start=False)[0].tolist() == [True] + [False] * (SIZES[0] - 1)


def test_orders_stand_until_the_next_decision():
    strategist = Strategist(StrategyNet.fresh(), seed=1)
    planner = MacroPlanner()
    assert strategist.orders(state(game_seconds=100.0), planner, "Zerg", 1.0) is not None
    assert strategist.orders(state(game_seconds=101.0), planner, "Zerg", 1.0) is None
    later = state(game_seconds=100.0 + DECIDE_EVERY_SECONDS)
    assert strategist.orders(later, planner, "Zerg", 1.0) is not None


def test_a_saved_model_answers_the_same_and_a_foreign_one_is_refused(tmp_path):
    net, path = StrategyNet.fresh(3), str(tmp_path / "net.npz")
    net.weights["w2"] += 0.1
    net.save(path)
    s, planner = state(), MacroPlanner()
    x, masks = features(s, planner, "Zerg", 1.0), legal(s, planner, start=False)
    for a, b in zip(net.probabilities(x, masks), StrategyNet.load(path).probabilities(x, masks)):
        np.testing.assert_allclose(a, b)
    np.savez(path, features=np.array(["other"]), sizes=np.array(SIZES), **net.weights)
    with pytest.raises(ValueError):
        StrategyNet.load(path)


def test_a_recorded_game_holds_every_decision_and_the_outcome(tmp_path):
    strategist = Strategist(StrategyNet.fresh(), explore=True, seed=1)
    planner = MacroPlanner()
    strategist.open(MacroState(), planner, "Zerg", 1.0)
    for t in (0.0, 30.0, 60.0):
        strategist.orders(state(game_seconds=t), planner, "Zerg", 1.0)
    path = str(tmp_path / "game.npz")
    strategist.save_game(path, won=1.0, race="Zerg")
    with np.load(path, allow_pickle=False) as data:
        assert data["x"].shape == (4, len(FEATURES))
        assert data["choice"].shape == (4, len(HEADS))
        assert data["masks"].shape == (4, sum(SIZES))
        assert float(data["won"]) == 1.0 and np.isfinite(data["log_p"]).all()


# -- carrying the orders out ------------------------------------------------


def test_the_model_can_change_the_army_and_change_it_back():
    planner = ordered(army="mech")
    planner.plan(state(game_seconds=400.0))
    assert planner.is_mech
    planner.orders = Orders(army="standard")
    planner.plan(state(game_seconds=430.0))
    assert planner.cfg == OPENINGS["standard"]


def test_an_opening_is_played_out_before_the_army_changes():
    planner = MacroPlanner(OPENINGS["proxy"])
    planner.orders = Orders(army="mech")
    planner.plan(state(game_seconds=100.0))
    assert not planner.is_mech


def test_the_model_can_expand_before_the_rules_would():
    s = state(workers=20, bases=2, game_seconds=200.0, minerals=500)
    assert not MacroPlanner().should_expand(s)
    assert ordered(growth="expand").should_expand(s)


def test_it_cannot_expand_into_an_attack():
    s = state(enemy_in_our_base=True, base_threat_supply=4.0, game_seconds=200.0)
    assert not ordered(growth="expand").should_expand(s)


def test_spending_on_units_stops_new_bases_and_barracks_but_replaces_a_dry_base():
    planner = ordered(growth="army")
    s = state(workers=60, ideal_workers=32, minerals=2000)
    assert MacroPlanner().should_expand(s)
    assert not planner.should_expand(s)
    assert planner.barracks_wanted(s) == 0
    assert planner.should_expand(state(bases_mined_out=1))


def test_barracks_are_added_one_at_a_time():
    planner = ordered(growth="barracks")
    assert planner.barracks_wanted(state(barracks=6)) == 1
    assert planner.barracks_wanted(state(barracks=6, barracks_pending=1)) == 0


def test_the_model_can_attack_early_and_hold_back():
    s = state(army_supply=20.0, stimpack_done=False, game_seconds=250.0)
    assert MacroPlanner().stance(s) is Intent.RALLY
    assert ordered(stance="attack").stance(s) is Intent.ATTACK
    big = state(army_supply=150.0, game_seconds=900.0)
    assert MacroPlanner().stance(big) is Intent.ATTACK
    assert ordered(stance="hold").stance(big) is Intent.RALLY


def test_a_beaten_attack_is_not_ordered_again_at_once():
    planner = ordered(stance="attack")
    assert planner.stance(state(army_supply=40.0, game_seconds=400.0)) is Intent.ATTACK
    beaten = state(army_supply=7.0, game_seconds=410.0)
    assert planner.stance(beaten) is Intent.RALLY
    assert planner.stance(beaten) is Intent.RALLY


def test_holding_does_not_stop_the_defence():
    s = state(enemy_in_our_base=True, base_threat_supply=10.0)
    assert ordered(stance="hold").stance(s) is Intent.DEFEND


def test_an_army_plan_stands_for_a_while_and_the_other_orders_do_not_wait_for_it():
    strategist = Strategist(StrategyNet.fresh(), explore=True, seed=3)
    planner, seen = MacroPlanner(), []
    at = sum(SIZES[:list(HEADS).index("army")])
    for step in range(200):
        t = 300.0 + step * DECIDE_EVERY_SECONDS
        orders = strategist.orders(state(game_seconds=t, army_supply=40.0), planner, "Zerg", 140.0)
        free = strategist.rows[-1][2][at:at + len(HEADS["army"])].sum() > 1
        seen.append((t, orders.army, free))
    asked = [t for t, _, free in seen if free]
    assert all(b - a == KEEP_ARMY_SECONDS for a, b in zip(asked, asked[1:])) and len(asked) == 40
    for (_, before, _), (_, after, free) in zip(seen, seen[1:]):
        assert free or after == before
    assert len({army for _, army, _ in seen}) > 1, "it does change its mind when asked"


def test_a_model_from_before_a_new_option_goes_on_as_it_was(tmp_path):
    net = StrategyNet.fresh(3)
    net.weights["w2"] += np.random.default_rng(3).normal(size=net.weights["w2"].shape).astype(np.float32)
    old = sum(SIZES[:-1])
    path = str(tmp_path / "old.npz")
    np.savez(path, features=np.array(FEATURES), sizes=np.array(SIZES[:-1]), w1=net.weights["w1"],
             b1=net.weights["b1"], w2=net.weights["w2"][:, :old], b2=net.weights["b2"][:old])
    s, planner = state(game_seconds=400.0, army_supply=30.0, can_drop=True), MacroPlanner()
    x, masks = features(s, planner, "Zerg", 1.0), legal(s, planner, start=False)
    was, now = net.probabilities(x, masks), StrategyNet.load(path).probabilities(x, masks)
    for a, b in zip(was[:-1], now[:-1]):
        np.testing.assert_allclose(a, b, atol=1e-6)
    assert now[-1][0] > 0.9 and now[-1][1] > 0.0


def test_a_drop_can_only_be_asked_for_when_a_team_stands_ready():
    planner = MacroPlanner()
    ready = state(game_seconds=400.0, army_supply=30.0, can_drop=True)
    assert legal(ready, planner, start=False)[-1].tolist() == [True, True]
    for changes in (dict(can_drop=False), dict(can_drop=True, enemy_in_our_base=True)):
        s = state(game_seconds=400.0, army_supply=30.0, **changes)
        assert legal(s, planner, start=False)[-1].tolist() == [True, False]

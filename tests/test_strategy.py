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
    heads = list(HEADS).index("trick")
    old = sum(SIZES[:heads])
    path = str(tmp_path / "old.npz")
    np.savez(path, features=np.array(FEATURES), sizes=np.array(SIZES[:heads]), w1=net.weights["w1"],
             b1=net.weights["b1"], w2=net.weights["w2"][:, :old], b2=net.weights["b2"][:old])
    s, planner = state(game_seconds=400.0, army_supply=30.0, can_drop=True), MacroPlanner()
    x, masks = features(s, planner, "Zerg", 1.0), legal(s, planner, start=False)
    was, now = net.probabilities(x, masks), StrategyNet.load(path).probabilities(x, masks)
    for a, b in zip(was[:heads], now[:heads]):
        np.testing.assert_allclose(a, b, atol=1e-6)
    for p in now[heads:]:
        assert p[0] > 0.8 and p[1] > 0.0


def test_a_drop_can_only_be_asked_for_when_a_team_stands_ready():
    planner, trick = MacroPlanner(), list(HEADS).index("trick")
    ready = state(game_seconds=400.0, army_supply=30.0, can_drop=True)
    assert legal(ready, planner, start=False)[trick].tolist() == [True, True]
    for changes in (dict(can_drop=False), dict(can_drop=True, enemy_in_our_base=True)):
        s = state(game_seconds=400.0, army_supply=30.0, **changes)
        assert legal(s, planner, start=False)[trick].tolist() == [True, False]


# -- a model that decides, with the rules as advice ---------------------------


def test_a_deciding_model_never_leaves_it_to_the_rules_but_mostly_takes_their_advice():
    net, planner = StrategyNet.fresh().deciding(), MacroPlanner()
    s = state(game_seconds=600.0, army_supply=40.0, workers=60, ideal_workers=32, minerals=900)
    advice = planner.advice(s, "Zerg")
    masks = legal(s, planner, start=False, decides=True)
    for (head, options), p in zip(HEADS.items(), net.probabilities(features(s, planner, "Zerg", 140.0), masks)):
        if head in advice:
            assert p[0] == 0.0 and options[int(p.argmax())] == advice[head]
            assert (p[1:] > 0).all(), "the others are still tried"


def test_a_deciding_model_opens_as_the_rules_advise_against_each_race():
    for race, name in (("Terran", "mech"), ("Protoss", "standard")):
        assert Strategist(StrategyNet.fresh().deciding(), seed=1).open(MacroState(), MacroPlanner(), race, 1.0) == name


def test_advice_can_be_unlearned_and_asking_for_it_changes_nothing():
    planner = ordered(growth="army", stance="hold", air="none")
    s = state(workers=60, ideal_workers=32, minerals=900, army_supply=150.0, game_seconds=900.0)
    before = planner.orders
    assert planner.advice(s, "Zerg")["growth"] == "expand" and planner.advice(s, "Zerg")["stance"] == "attack"
    assert planner.orders is before and not planner.attacking


def test_a_deciding_model_stays_one_when_saved(tmp_path):
    net, path = StrategyNet.fresh(2).deciding(), str(tmp_path / "d.npz")
    net.save(path)
    again = StrategyNet.load(path)
    assert again.decides
    np.testing.assert_allclose(again.weights["w3"], net.weights["w3"])


def test_models_and_win_rates_from_before_the_advice_still_answer(tmp_path):
    from bot.macro.winrate import WinRate

    known = FEATURES.index("rule_opening_standard")
    net, path = StrategyNet.fresh(3), str(tmp_path / "old.npz")
    np.savez(path, features=np.array(FEATURES[:known]), sizes=np.array(SIZES), w1=net.weights["w1"][:known],
             b1=net.weights["b1"], w2=net.weights["w2"], b2=net.weights["b2"])
    assert StrategyNet.load(path).weights["w1"].shape == net.weights["w1"].shape
    np.savez(path, features=np.array(FEATURES[:known]), give_up_below=0.04, w1=np.ones((known, 2)),
             b1=np.zeros(2), w2=np.ones((2, 1)), b2=np.zeros(1))
    assert 0 < float(WinRate.load(path).chance(np.zeros(len(FEATURES)))) < 1


def test_the_air_order_sets_the_vikings():
    fleet = state(enemy_viking_tech=True)
    assert ordered(air="none").viking_target(fleet) == 0
    assert ordered(air="vikings").viking_target(state()) == 4
    assert ordered(air="fleet").viking_target(state()) == 8 and ordered(air="fleet").air_response


def test_the_worker_order_decides_whether_scvs_leave():
    assert MacroPlanner().evacuate_from == 0.0
    assert ordered(workers="leave").evacuate_from > 0 == ordered(workers="stay").evacuate_from


def test_the_energy_order_spends_it_on_mules_or_keeps_one_to_look():
    s = state(orbital_energy_charges=1, enemy_army_unseen_seconds=99.0, game_seconds=600.0)
    assert ordered(energy="mules").scans_wanted(s) == 0 and ordered(energy="mules").mules_wanted(s) == 1
    look = ordered(energy="look")
    assert look.scans_wanted(s) == 1 and look.mules_wanted(s, 1) == 0
    assert ordered(energy="mules").scans_wanted(state(orbital_energy_charges=1, hidden_threat=True)) == 1


def test_late_game_gas_overflow_and_air_pivot_work_even_when_model_orders_army():
    from bot.macro.scouting import Composition

    planner = ordered(army="standard")
    rich_gas = state(game_seconds=600.0, bases=3, minerals=350, vespene=900)
    planner.plan(rich_gas)
    assert planner.cfg.max_tanks == planner.cfg.late_tanks
    assert planner.cfg.max_factories >= 2

    mech_vs_sky = ordered(army="mech")
    sky = state(game_seconds=600.0, enemy_composition=Composition(air=24.0, other=4.0))
    mech_vs_sky.plan(sky)
    assert not mech_vs_sky.is_mech


def test_mech_builds_standby_starport_at_three_factories_and_reacts_to_single_air_prey():
    from bot.macro.scouting import Composition

    planner = MacroPlanner(OPENINGS["mech"])
    assert planner.viking_target(state(enemy_composition=Composition(air=2.0, viking_prey=2.0))) == 2
    s = state(
        game_seconds=360.0,
        minerals=600,
        vespene=400,
        bases=2,
        barracks=2,
        factories=3,
        tanks=3,
        starports=0,
    )
    assert Intent.BUILD_STARPORT in planner.plan(s)


def test_mixed_strategy_keeps_opening_variety_without_midgame_stance_flipping():
    net = StrategyNet.fresh().deciding()
    # Set opening logits close (standard=1.0, tanks=0.55 -> ratio ~0.64 >= 0.45)
    net.weights["w3"][:] = 0.0
    net.weights["b2"][:] = 0.0
    net.weights["b2"][1] = 1.0   # opening: standard
    net.weights["b2"][4] = 0.55  # opening: tanks
    at_stance = sum(SIZES[:list(HEADS).index("stance")])
    net.weights["b2"][at_stance + 1] = 1.0   # stance: attack
    net.weights["b2"][at_stance + 2] = 0.45  # stance: hold (~36% vs 64%, ratio 0.58 < 0.92)

    openings = {
        Strategist(net, explore=False, seed=k).open(MacroState(), MacroPlanner(), "Protoss", 130.0)
        for k in range(40)
    }
    assert {"standard", "tanks"} <= openings

    stances = {
        Strategist(net, explore=False, seed=k).orders(
            state(game_seconds=400.0, army_supply=40.0), MacroPlanner(), "Protoss", 130.0
        ).stance
        for k in range(40)
    }
    assert stances == {"attack"}

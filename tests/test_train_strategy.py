"""The strategy trainer, on games whose best answer is known."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from bot.macro.build_order import MacroPlanner, MacroState
from bot.macro.strategy import FEATURES, HEADS, Strategist, StrategyNet, features, legal
from tests.test_build_order import state
from train.strategy import Trainable, expected_result, load_games, update

MECH = HEADS["opening"].index("mech")
PROXY = HEADS["opening"].index("proxy")


def play(net, folder, games: int, rng) -> None:
    """Mech wins against Terrans and a proxy against Zergs; the rest rarely do."""
    folder.mkdir()
    for i in range(games):
        race = ("Terran", "Zerg")[i % 2]
        strategist = Strategist(net, explore=True, seed=int(rng.integers(1 << 30)))
        opening = strategist.open(MacroState(), MacroPlanner(), race, 140.0)
        for t in (0.0, 60.0, 240.0, 400.0):
            strategist.orders(state(game_seconds=t, army_supply=20.0), MacroPlanner(), race, 140.0)
        good = opening == ("mech" if race == "Terran" else "proxy")
        strategist.save_game(str(folder / f"{i:04}.npz"), won=float(rng.random() < (0.9 if good else 0.3)), race=race)


def opening_chances(net, race):
    s, planner = MacroState(), MacroPlanner()
    return net.probabilities(features(s, planner, race, 140.0), legal(s, planner, start=True))[0]


def test_the_trainer_and_the_bot_agree_on_the_probabilities(tmp_path):
    rng = np.random.default_rng(0)
    net = StrategyNet.fresh(1)
    net.weights["w2"] += rng.normal(size=net.weights["w2"].shape).astype(np.float32) * 0.1
    play(net, tmp_path / "g", 6, rng)
    g = load_games(tmp_path / "g")
    with torch.no_grad():
        log_p, _ = Trainable(net)(g.x, g.masks, g.choice)
    np.testing.assert_allclose(log_p.numpy(), g.log_p.numpy(), atol=1e-4)
    assert g.count == 6 and g.x.shape[1] == len(FEATURES)


def test_it_learns_a_different_opening_against_each_race(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = StrategyNet.fresh()
    before = opening_chances(net, "Terran")[MECH]
    for step in range(5):
        folder = tmp_path / str(step)
        play(net, folder, 200, rng)
        net, _ = update(net, load_games(folder))
    terran, zerg = opening_chances(net, "Terran"), opening_chances(net, "Zerg")
    assert terran[MECH] > 2 * before and terran[MECH] > terran[PROXY]
    assert zerg[PROXY] > 2 * before and zerg[PROXY] > zerg[MECH]


def test_one_step_stays_close_to_the_model_that_played(tmp_path):
    torch.manual_seed(0)
    net = StrategyNet.fresh()
    play(net, tmp_path / "g", 60, np.random.default_rng(1))
    better, report = update(net, load_games(tmp_path / "g"))
    assert report["games"] == 60
    assert abs(opening_chances(better, "Zerg") - opening_chances(net, "Zerg")).max() < 0.25


def test_earlier_games_sharpen_the_judgement_but_are_not_learned_from(tmp_path):
    net, rng = StrategyNet.fresh(), np.random.default_rng(2)
    for name, games in (("new", 20), ("old1", 100), ("old2", 100)):
        play(net, tmp_path / name, games, rng)
    new, old = load_games(tmp_path / "new"), load_games(tmp_path / "old1", tmp_path / "old2")
    assert old.count == 200 and len(set(old.game.tolist())) == 200
    # The true chance hardly depends on the position, so a good judgement is a flat one.
    assert expected_result(new, old).std() < expected_result(new).std()
    assert update(net, new, old)[1]["games"] == 20

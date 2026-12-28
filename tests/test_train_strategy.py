"""The strategy trainer, on games whose best answer is known."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from bot.macro.build_order import MacroPlanner, MacroState
from bot.macro.strategy import FEATURES, HEADS, SIZES, Strategist, StrategyNet, features, legal
from tests.test_build_order import state
from train.strategy import (
    Games, Lessons, Trainable, agreement, credit, expected_result, imitate, load_games, per_head, update,
    _situation,
)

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
    np.testing.assert_allclose(log_p.sum(1).numpy(), g.log_p.numpy(), atol=1e-4)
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


def _two_games() -> Games:
    n = 6
    return Games(
        x=torch.zeros(n, len(FEATURES)), masks=torch.zeros(n, 1, dtype=torch.bool), choice=torch.zeros(n, 1, dtype=torch.long),
        log_p=torch.zeros(n), won=torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]), game=torch.tensor([0, 0, 0, 0, 1, 1]),
    )


def test_a_good_decision_keeps_its_credit_though_the_game_is_lost_later():
    # The second decision takes the first game from even to nearly won; the
    # third throws it away.
    chance = torch.tensor([0.5, 0.5, 0.9, 0.1, 0.5, 0.5])
    points = credit(chance, _two_games(), 0.0)
    np.testing.assert_allclose(points.numpy(), [0.0, 0.4, -0.8, -0.1, 0.0, 0.5], atol=1e-6)


def test_with_a_full_trace_only_the_result_counts():
    chance = torch.tensor([0.5, 0.2, 0.9, 0.1, 0.3, 0.6])
    g = _two_games()
    np.testing.assert_allclose(credit(chance, g, 1.0).numpy(), (g.won - chance).numpy(), atol=1e-6)


def test_attacking_earns_nothing_by_itself():
    rng = np.random.default_rng(3)
    g = _two_games()
    many = 200
    x = torch.tensor(rng.random((many, len(FEATURES))), dtype=torch.float32)
    won = torch.tensor(rng.integers(0, 2, many), dtype=torch.float32)
    x[:, FEATURES.index("attacking")] = won
    g = Games(x, g.masks, g.choice, g.log_p, won, torch.arange(many))
    flipped = Games(x.clone(), g.masks, g.choice, g.log_p, won, g.game)
    flipped.x[:, FEATURES.index("attacking")] = 1 - won
    torch.testing.assert_close(expected_result(g), expected_result(flipped))


def test_games_from_before_a_head_was_added_can_still_be_learned_from(tmp_path):
    net = StrategyNet.fresh()
    last = list(HEADS)[-1]
    at = sum(SIZES[:-1])
    net.weights["b2"][at + 1:] = -99.0
    play(net, tmp_path / "g", 6, np.random.default_rng(4))
    for path in (tmp_path / "g").glob("*.npz"):
        with np.load(path) as d:
            old = {k: d[k] for k in d.files}
        # The last head had only the rules to pick in these games.
        assert (old["choice"][:, -1] == 0).all()
        old["masks"], old["choice"] = old["masks"][:, :-len(HEADS[last])], old["choice"][:, :-1]
        np.savez(path, **old)
    g = load_games(tmp_path / "g")
    with torch.no_grad():
        log_p, _ = Trainable(net)(g.x, g.masks, g.choice)
    np.testing.assert_allclose(log_p.sum(1).numpy(), g.log_p.numpy(), atol=1e-4)


def test_it_learns_from_players_and_keeps_what_they_say_nothing_about():
    """Players expand with money in hand and otherwise build units."""
    rng = np.random.default_rng(0)
    net, planner, rows, masks, choice = StrategyNet.fresh().deciding(), MacroPlanner(), [], [], []
    growth = list(HEADS).index("growth")
    start = MacroState()
    for i in range(400):
        money = float(rng.integers(0, 900))
        s = state(minerals=money, game_seconds=300.0)
        rows.append(features(s, planner, "Zerg", 140.0))
        masks.append(np.concatenate(legal(s, planner, start=False, decides=True)))
        told = [-1] * len(HEADS)
        told[growth] = HEADS["growth"].index("expand" if money > 450 else "army")
        choice.append(told)
        if i % 10 == 0:
            rows.append(features(start, planner, "Zerg", 140.0, start=True))
            masks.append(np.concatenate(legal(start, planner, start=True, decides=True)))
            choice.append([-1] * len(HEADS))
    n = len(rows)
    lessons = Lessons(torch.tensor(np.array(rows)), torch.tensor(np.array(masks)), torch.tensor(choice),
                      torch.ones(n), torch.ones(n, dtype=torch.bool), torch.arange(n))
    taught = imitate(net, lessons, steps=300, batch=256)
    assert taught.decides
    right = agreement(taught, lessons)["growth"]
    assert right["expand"][0] > 0.85 and right["army"][0] > 0.85
    x, m = features(start, planner, "Zerg", 140.0, start=True), legal(start, planner, start=True, decides=True)
    np.testing.assert_allclose(net.probabilities(x, m)[0], taught.probabilities(x, m)[0], atol=0.05)



def test_each_head_is_told_only_about_its_own_choices():
    free = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    out = per_head(torch.tensor([1.0, 3.0, -1.0, 1.0]), free)
    assert out[0, 1] == out[3, 1] == 0, "nothing to choose, nothing to learn"
    np.testing.assert_allclose(out.sum(0).numpy(), [0.0, 0.0], atol=1e-6)
    assert out[1, 1] > 0 > out[2, 1]


def test_a_position_is_judged_by_race_and_not_by_what_was_ordered():
    x = torch.zeros(2, len(FEATURES))
    x[:, FEATURES.index("army_supply")] = 0.5
    x[0, FEATURES.index("against_terran")] = x[1, FEATURES.index("against_zerg")] = 1.0
    apart = _situation(x)
    assert not torch.equal(apart[0], apart[1])
    x[:, FEATURES.index("attacking")] = 1.0
    assert torch.equal(_situation(x), apart)

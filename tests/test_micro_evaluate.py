"""Tests for the offline half of the micro evaluation protocol.

Playing the episodes needs the game. Deciding which episodes to play, and what
may be claimed from their results, does not -- and that half is what makes two
rows of the results table comparable.
"""

from __future__ import annotations

import random

import pytest

from train.episode import sample_episode
from train.evaluate import (
    DEFAULT_SCENARIOS,
    build_parser,
    episode_seed,
    format_table,
    parse_policy,
    summarise,
    wilson_interval,
)
from train.scenarios import SCENARIOS


def test_wilson_interval_matches_a_known_value():
    # 50/100 at 95%: the textbook Wilson interval is [0.404, 0.596].
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)


def test_wilson_interval_is_not_degenerate_at_zero_wins():
    """0/100 is not '0% +- 0%'. This is the cell the outnumbered stage produces."""
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0
    assert 0.03 < hi < 0.04
    lo, hi = wilson_interval(100, 100)
    assert hi == pytest.approx(1.0) and 0.96 < lo < 0.97


def test_wilson_interval_narrows_with_more_episodes():
    narrow = wilson_interval(140, 200)
    wide = wilson_interval(14, 20)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_wilson_interval_with_no_data_claims_nothing():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_episode_seeds_are_stable_and_distinct():
    assert episode_seed(1, "even_fight", 0) == episode_seed(1, "even_fight", 0)
    seeds = {episode_seed(1, s, i) for s in DEFAULT_SCENARIOS for i in range(100)}
    assert len(seeds) == 300
    assert episode_seed(1, "even_fight", 0) != episode_seed(2, "even_fight", 0)


def test_episode_seed_does_not_use_pythons_randomised_string_hash():
    # Pinned value: would change from process to process if hash() were used.
    assert episode_seed(20261117, "outnumbered", 7) == 1280457246


def test_every_policy_is_given_the_same_fights():
    """The protocol's fairness claim, end to end on the offline side."""
    for scenario in DEFAULT_SCENARIOS:
        for i in range(5):
            a = sample_episode(SCENARIOS[scenario], random.Random(episode_seed(9, scenario, i)))
            b = sample_episode(SCENARIOS[scenario], random.Random(episode_seed(9, scenario, i)))
            assert a == b


def _outcomes(wins, losses, timeouts=0, draws=0):
    def one(kind):
        return {"outcome": kind, "seconds": 10.0, "allies_left": 2, "enemies_left": 1}

    return (
        [one("win")] * wins + [one("loss")] * losses
        + [one("timeout")] * timeouts + [one("draw")] * draws
    )


def test_summarise_counts_only_wins_as_wins():
    cell = summarise("p", "even_fight", _outcomes(60, 30, timeouts=7, draws=3))
    assert cell["episodes"] == 100
    assert (cell["wins"], cell["losses"], cell["timeouts"], cell["draws"]) == (60, 30, 7, 3)
    assert cell["win_rate"] == pytest.approx(0.6)
    assert cell["wilson_lo"] < 0.6 < cell["wilson_hi"]
    assert len(cell["outcomes"]) == 100 and set(cell["outcomes"]) == {"W", "L", "T", "D"}


def test_summarise_of_nothing_does_not_divide_by_zero():
    cell = summarise("p", "even_fight", [])
    assert cell["episodes"] == 0 and cell["win_rate"] == 0.0


def test_table_has_a_row_per_policy_and_a_column_per_scenario():
    cells = [
        summarise("attack", "even_fight", _outcomes(55, 45)),
        summarise("attack", "outnumbered", _outcomes(0, 100)),
        summarise("new", "even_fight", _outcomes(90, 10)),
    ]
    table = format_table(cells).splitlines()
    assert table[0] == "| policy | even_fight | outnumbered |"
    assert table[2].startswith("| attack | 55% [")
    assert "(0/100)" in table[2]
    assert table[3].endswith("| - |")  # a cell that was not run is shown as missing


def test_policy_arguments_parse_with_and_without_a_name():
    assert parse_policy("scripted") == ("scripted", "scripted")
    assert parse_policy("old=ckpt:/x/ckpt_001085550.pt") == ("old", "ckpt:/x/ckpt_001085550.pt")
    assert parse_policy("onnx:models/policy.onnx") == ("policy", "onnx:models/policy.onnx")


def test_the_default_protocol_is_the_ladder_condition():
    """Deterministic, 100 episodes, the three scenarios the report compares,
    Stim researched, and the ladder bot's decision interval."""
    args = build_parser().parse_args(["--policy", "scripted"])
    assert args.episodes >= 100
    assert args.scenarios.split(",") == ["even_fight", "slight_disadvantage", "outnumbered"]
    assert args.stim == "on"
    assert args.decision_frames == 8
    assert not args.no_rotate


# --------------------------------------------------------------------------
# the "step back while reloading" reference
# --------------------------------------------------------------------------


def _unit(tag, x, y, *, cooldown=0.0, kind="MARINE"):
    from bot.common.unit_types import FakeUnit, Vec2

    return FakeUnit(tag=tag, position=Vec2(x, y), weapon_cooldown=cooldown, _type_name=kind)


def _masks(n, *, stim=False):
    import numpy as np

    from bot.micro.actions import ACTION_DIM, MicroAction

    masks = np.ones((n, ACTION_DIM), dtype=bool)
    masks[:, int(MicroAction.STIM)] = stim
    return masks


def test_kite_shoots_when_the_weapon_is_ready_however_close_the_enemy():
    from bot.micro.actions import MicroAction
    from train.evaluate import kite_actions

    units = [_unit(1, 0.0, 0.0)]
    foe = [_unit(50, 0.5, 0.0, kind="ZEALOT")]
    assert kite_actions(units, foe, _masks(1), radius=2.5) == [int(MicroAction.ATTACK_NEAREST)]


def test_kite_steps_away_from_a_close_enemy_while_reloading():
    from bot.micro.actions import MicroAction
    from train.evaluate import kite_actions

    foe = [_unit(50, 1.0, 0.0, kind="ZEALOT")]
    assert kite_actions([_unit(1, 0.0, 0.0, cooldown=4.0)], foe, _masks(1), radius=2.5) == [
        int(MicroAction.MOVE_W)
    ]
    foe = [_unit(50, 0.0, -1.0, kind="ZEALOT")]
    assert kite_actions([_unit(1, 0.0, 0.0, cooldown=4.0)], foe, _masks(1), radius=2.5) == [
        int(MicroAction.MOVE_N)
    ]


def test_kite_stands_its_ground_against_an_enemy_at_shooting_distance():
    """What keeps it from giving up shots in a ranged fight."""
    from bot.micro.actions import MicroAction
    from train.evaluate import kite_actions

    foe = [_unit(50, 5.0, 0.0)]
    assert kite_actions([_unit(1, 0.0, 0.0, cooldown=4.0)], foe, _masks(1), radius=2.5) == [
        int(MicroAction.ATTACK_NEAREST)
    ]


def test_kite_stims_whenever_the_mask_allows():
    from bot.micro.actions import MicroAction
    from train.evaluate import kite_actions

    units = [_unit(1, 0.0, 0.0, cooldown=4.0), _unit(2, 0.0, 1.0)]
    foe = [_unit(50, 1.0, 0.0, kind="ZEALOT")]
    assert kite_actions(units, foe, _masks(2, stim=True), radius=2.5) == [int(MicroAction.STIM)] * 2


def test_kite_is_a_policy_spec_with_an_optional_radius():
    from train.evaluate import KitePolicy, load_policy

    assert parse_policy("kite:3.5") == ("kite_3.5", "kite:3.5")
    assert parse_policy("kite") == ("kite", "kite")
    assert isinstance(load_policy("kite"), KitePolicy) and load_policy("kite").radius == 2.5
    assert load_policy("kite:3.5").radius == 3.5


def test_the_protocol_accepts_matchups_by_name():
    from train.scenarios import all_scenarios

    args = build_parser().parse_args(["--policy", "attack", "--scenarios", "vs_zealots,even_fight"])
    assert all(name in all_scenarios() for name in args.scenarios.split(","))

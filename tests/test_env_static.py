"""Static guards on ``train/env.py``, which cannot be imported without the game.

Every check here corresponds to a way the training environment differed from
the ladder bot without anything failing. They read the source rather than run
it, the same way ``test_architecture.py`` guards the deployed package.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_SOURCE = (PROJECT_ROOT / "train" / "env.py").read_text(encoding="utf-8")
ENV_TREE = ast.parse(ENV_SOURCE)
BOT_SOURCE = (PROJECT_ROOT / "bot" / "hybrid_bot.py").read_text(encoding="utf-8")


def _calls(name: str) -> list[ast.Call]:
    found = []
    for node in ast.walk(ENV_TREE):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if called == name:
                found.append(node)
    return found


def _constant(source: str, name: str) -> int:
    match = re.search(rf"^{name}\s*=\s*(\d+)", source, re.MULTILINE)
    assert match, f"{name} not found"
    return int(match.group(1))


def test_the_trainer_does_not_build_its_own_action_mask():
    """It used to call legal_mask(..., is_stimmed=False) for every unit."""
    assert not _calls("legal_mask")
    assert len(_calls("group_masks")) == 1
    assert "is_stimmed=False" not in ENV_SOURCE


def test_the_trainer_reports_supply_not_unit_counts():
    (call,) = _calls("encode_group")
    kwargs = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert kwargs["own_supply"].startswith("army_supply(")
    assert kwargs["enemy_supply"].startswith("army_supply(")


def test_a_truncated_rollout_is_bootstrapped():
    """compute() with no argument scores every cut-off trajectory as if the
    episode ended there."""
    (call,) = _calls("compute")
    assert len(call.args) == 1 and ast.unparse(call.args[0]) == "last_values"


def test_training_decides_as_often_as_the_ladder_bot():
    """Training ran at 16 frames per decision while the bot acts every 8. In a
    fight the bot now asks the model every 4 as well (``quick_micro``): the same
    model wins more fights that way, though it was trained on 8."""
    ladder_game_step = 4  # python-sc2's default for a ladder game; run.py does not change it
    every = _constant(BOT_SOURCE, "MICRO_EVERY_N_STEPS")
    assert _constant(ENV_SOURCE, "DECISION_FRAMES") == every * ladder_game_step


def test_scenario_enemies_do_not_belong_to_the_built_in_ai():
    """Units given to player 2 are taken over by the computer opponent, which
    walks them home instead of fighting."""
    assert _constant(ENV_SOURCE, "SCENARIO_ENEMY_OWNER") == 3
    assert "debug_control_enemy" in ENV_SOURCE


def test_an_environment_bug_cannot_pass_as_a_lost_game():
    """python-sc2 swallows exceptions from on_step and resigns."""
    assert "raise SystemExit(3)" in ENV_SOURCE


def test_a_lowered_depot_is_still_the_placeholder():
    """The built-in AI lowers its depot immediately. Matching only the raised
    type made the environment kill the one structure keeping the game going."""
    assert "SUPPLYDEPOTLOWERED" in ENV_SOURCE
    assert "!= PLACEHOLDER_STRUCTURE" not in ENV_SOURCE
    assert ENV_SOURCE.count("not in PLACEHOLDER_TYPES") >= 2


def test_the_trainer_pays_units_through_the_shared_reward_function():
    """The per-unit split lives in train/reward.py, where it is tested. The
    environment only has to hand it the two snapshots of the step being paid,
    and the snapshots have to carry the cooldowns the split reads shots from."""
    (call,) = _calls("unit_rewards")
    assert ast.unparse(call.args[0]) == "*self._transition"
    assert "np.full(n, breakdown.total" not in ENV_SOURCE
    assert "ally_cooldown=" in ENV_SOURCE
    assert ENV_SOURCE.index("self._transition = (self._prev_snapshot, snapshot)") < ENV_SOURCE.index(
        "self.on_transition(breakdown, done)"
    )

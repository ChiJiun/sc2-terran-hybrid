"""Tests for the offline half of imitation: weighting, scoring and the fit.

Recording the data needs the game. Whether a network actually ends up doing
what the labels say does not, and an imitation that quietly learned "always
attack" would look fine by its overall accuracy.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bot.micro.actions import ACTION_DIM, MicroAction  # noqa: E402
from bot.micro.encoder import OBS_DIM  # noqa: E402
from train.imitate import (  # noqa: E402
    agreement,
    build_parser,
    class_weights,
    fit_actor,
    merge_datasets,
    relabel,
)
from train.mappo import MAPPO, MAPPOConfig  # noqa: E402

ATTACK = int(MicroAction.ATTACK_NEAREST)
BACK = int(MicroAction.MOVE_W)


def test_rare_labels_are_weighted_up_and_the_mean_weight_is_one():
    labels = np.array([ATTACK] * 95 + [BACK] * 5)
    w = class_weights(labels, ACTION_DIM)
    assert w[BACK] > w[ATTACK] > 0.0
    assert w[BACK] / w[ATTACK] == pytest.approx(19.0)
    assert float(w[labels].mean()) == pytest.approx(1.0)
    # Classes that never occur get no weight rather than an infinite one.
    assert w[int(MicroAction.HOLD)] == 0.0


def test_the_weight_of_a_very_rare_label_is_capped():
    labels = np.array([ATTACK] * 9999 + [BACK])
    w = class_weights(labels, ACTION_DIM, cap=20.0)
    assert w[BACK] / w[ATTACK] < 9999.0


def test_agreement_is_reported_per_label():
    labels = np.array([ATTACK, ATTACK, ATTACK, BACK])
    pred = np.array([ATTACK, ATTACK, ATTACK, ATTACK])
    score = agreement(pred, labels, ACTION_DIM)
    assert score["all"] == 0.75 and score[ATTACK] == 1.0 and score[BACK] == 0.0
    assert int(MicroAction.STIM) not in score


def _rule_data(n: int, seed: int) -> dict:
    """Labels that depend on the observation the way the kite rule does: step
    back when reloading (obs[1] > 0) with the nearest enemy close (obs[40])."""
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1.0, 1.0, size=(n, OBS_DIM)).astype(np.float32)
    obs[:, 1] = rng.uniform(0.0, 1.0, size=n) * (rng.random(n) < 0.5)
    back = (obs[:, 1] > 0.0) & (np.abs(obs[:, 40]) < 0.2)
    label = np.where(back, BACK, ATTACK).astype(np.int64)
    return {"obs": obs, "mask": np.ones((n, ACTION_DIM), dtype=bool), "label": label}


def test_fitting_teaches_the_rare_label_too():
    torch.set_num_threads(1)
    agent = MAPPO(MAPPOConfig(seed=0))
    data = _rule_data(6000, seed=0)
    assert 0.02 < (data["label"] == BACK).mean() < 0.2
    score = fit_actor(agent.actor, data, epochs=40, lr=2e-3, log=lambda *_: None)
    assert score["all"] > 0.9
    assert score[BACK] > 0.8, "the fit ignored the step back"


def test_a_fitted_label_is_never_an_illegal_action():
    torch.set_num_threads(1)
    agent = MAPPO(MAPPOConfig(seed=0))
    data = _rule_data(2000, seed=1)
    fit_actor(agent.actor, data, epochs=5, log=lambda *_: None)
    mask = np.ones((50, ACTION_DIM), dtype=bool)
    mask[:, BACK] = False
    with torch.no_grad():
        pred = agent.actor(torch.as_tensor(data["obs"][:50]), torch.as_tensor(mask)).argmax(-1)
    assert BACK not in pred.tolist()


def test_datasets_are_concatenated_row_for_row(tmp_path):
    a, b = _rule_data(10, seed=2), _rule_data(7, seed=3)
    np.savez_compressed(tmp_path / "a.npz", **a)
    np.savez_compressed(tmp_path / "b.npz", **b)
    merged = merge_datasets([tmp_path / "a.npz", tmp_path / "b.npz"])
    assert merged["obs"].shape == (17, OBS_DIM) and merged["label"].shape == (17,)
    assert np.array_equal(merged["label"][10:], b["label"])


def test_the_two_commands_parse():
    p = build_parser()
    c = p.parse_args(["collect", "--stages", "vs_zealots,even_fight", "--out", "x.npz"])
    assert c.command == "collect" and c.student is None and c.radius == 2.5
    f = p.parse_args(["fit", "--init", "a.pt", "--data", "x.npz", "y.npz", "--out", "b.pt"])
    assert f.command == "fit" and f.data == ["x.npz", "y.npz"]


def _fight(seed: int):
    """Marines with assorted cooldowns among Zealots at assorted distances."""
    import random

    from bot.common.unit_types import FakeUnit, Vec2
    from bot.micro.actions import group_masks
    from bot.micro.encoder import encode_group

    rng = random.Random(seed)
    allies = [
        FakeUnit(
            tag=i,
            position=Vec2(rng.uniform(-3, 3), rng.uniform(-3, 3)),
            weapon_cooldown=rng.choice([0.0, 0.0, 3.0, 8.0]),
            has_buff_stim=rng.random() < 0.7,
        )
        for i in range(1, 9)
    ]
    enemies = [
        FakeUnit(
            tag=100 + i,
            position=Vec2(rng.uniform(-7, 7), rng.uniform(-7, 7)),
            health=100.0,
            health_max=100.0,
            _type_name="ZEALOT",
        )
        for i in range(6)
    ]
    obs = encode_group(allies, allies, enemies)
    masks = np.asarray(group_masks(allies, can_stim=True), dtype=bool)
    return allies, enemies, obs, masks


@pytest.mark.parametrize("radius", [1.5, 2.5, 4.0])
def test_labels_recomputed_from_observations_match_the_teacher(radius):
    """The rule reads nothing the observation does not carry -- which is both
    why relabelling works and why the policy can learn it."""
    from train.evaluate import kite_actions

    for seed in range(40):
        allies, enemies, obs, masks = _fight(seed)
        teacher = kite_actions(allies, enemies, masks, radius=radius)
        assert relabel({"obs": obs, "mask": masks}, radius).tolist() == teacher


def test_a_wider_radius_only_turns_attacks_into_steps_back():
    total = 0
    for seed in range(20):
        _, _, obs, masks = _fight(seed)
        near = relabel({"obs": obs, "mask": masks}, 1.5)
        far = relabel({"obs": obs, "mask": masks}, 6.0)
        changed = near != far
        total += int(changed.sum())
        assert (near[changed] == ATTACK).all() and (far[changed] < 8).all()
    assert total > 0


def test_relabelling_needs_an_enemy_to_step_back_from():
    obs = np.zeros((1, OBS_DIM), dtype=np.float32)
    obs[0, 1] = 0.5  # reloading, but the enemy slots are empty
    mask = np.ones((1, ACTION_DIM), dtype=bool)
    mask[0, int(MicroAction.STIM)] = False
    assert relabel({"obs": obs, "mask": mask}, 4.0).tolist() == [ATTACK]

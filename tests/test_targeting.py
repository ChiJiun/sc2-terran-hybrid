"""Choosing targets, stepping out of splash, and carrying an old model over."""

from __future__ import annotations

import numpy as np
import pytest

from bot.common.unit_types import FakeUnit, Vec2
from bot.micro.actions import ACTION_DIM, MicroAction, is_move
from bot.micro.encoder import OBS_DIM, TACTIC_SLICE, encode_unit
from bot.micro.targeting import KINDS, best_target, keep_range, kind_of, sharpen

BEST = int(MicroAction.ATTACK_BEST)
NEAREST = int(MicroAction.ATTACK_NEAREST)


def unit(tag, name, x, y=0.0, hp=45.0, cooldown=0.0, **kw):
    return FakeUnit(tag, Vec2(x, y), health=hp, health_max=hp, weapon_cooldown=cooldown, _type_name=name, **kw)


def test_the_valuable_target_in_reach_beats_the_nearest_one():
    zealot, colossus = unit(2, "ZEALOT", 2, hp=150), unit(3, "COLOSSUS", 5, hp=350)
    assert best_target(unit(1, "MARINE", 0), [zealot, colossus]) is colossus


def test_nobody_walks_past_the_front_line_for_a_valuable_target():
    """Diving for the Colossus lost fights that shooting the nearest one won."""
    zealot, colossus = unit(2, "ZEALOT", 2, hp=150), unit(3, "COLOSSUS", 9, hp=350)
    assert best_target(unit(1, "MARINE", 0), [zealot, colossus]) is zealot


def test_a_nearly_dead_unit_is_finished_first():
    fresh, dying = unit(2, "ZEALOT", 2, hp=150), unit(3, "ZEALOT", 3, hp=10)
    assert best_target(unit(1, "MARINE", 0), [fresh, dying]) is dying


def test_a_marauder_never_picks_something_it_cannot_hit():
    air = unit(2, "VOIDRAY", 2, hp=250, is_flying=True)
    ground = unit(3, "ZEALOT", 9, hp=150)
    assert best_target(unit(1, "MARAUDER", 0), [air, ground]) is ground
    assert best_target(unit(1, "MARINE", 0), [air, ground]) is air


def test_no_enemies_means_no_target():
    assert best_target(unit(1, "MARINE", 0), []) is None


def test_crowded_units_step_apart_only_while_reloading_near_splash():
    colossus = unit(9, "COLOSSUS", 8, hp=350)
    a, b = unit(1, "MARINE", 0, cooldown=10.0), unit(2, "MARINE", 0.8, cooldown=0.0)
    actions = sharpen([a, b], [colossus], [NEAREST, NEAREST])
    assert actions[0] == int(MicroAction.MOVE_W), "away from its neighbour"
    assert actions[1] == BEST, "ready to fire, so it fires"
    assert sharpen([a, b], [unit(9, "ZEALOT", 8, hp=150)], [NEAREST, NEAREST]) == [BEST, BEST]
    far = unit(9, "COLOSSUS", 20, hp=350)
    assert sharpen([a, b], [far], [NEAREST, NEAREST]) == [BEST, BEST]


def test_a_reloading_unit_backs_off_from_a_shorter_range():
    roach = unit(9, "ROACH", 5, hp=145)
    ready, busy = unit(1, "MARINE", 0), unit(2, "MARINE", 0, cooldown=8.0)
    assert keep_range([ready, busy], [roach], [BEST, BEST]) == [BEST, int(MicroAction.MOVE_W)]
    assert keep_range([busy], [unit(9, "ROACH", 7, hp=145)], [BEST]) == [BEST], "far enough"
    for other in ("STALKER", "HYDRALISK", "ZERGLING", "SPAWNINGPOOL"):
        assert keep_range([busy], [unit(9, other, 5)], [BEST]) == [BEST], other
    stim = int(MicroAction.STIM)
    assert keep_range([busy], [roach], [stim]) == [stim]


def test_sharpen_leaves_every_other_decision_alone():
    colossus = unit(9, "COLOSSUS", 8, hp=350)
    a, b = unit(1, "MARINE", 0, cooldown=10.0), unit(2, "MARINE", 0.8, cooldown=10.0)
    kept = [int(MicroAction.STIM), int(MicroAction.MOVE_S)]
    assert sharpen([a, b], [colossus], kept) == kept


def test_the_observation_tells_a_colossus_from_a_stalker():
    me = unit(1, "MARINE", 0)
    a = encode_unit(me, [me], [unit(2, "COLOSSUS", 5, hp=200)])
    b = encode_unit(me, [me], [unit(2, "STALKER", 5, hp=200)])
    assert (a[:83] == b[:83]).all(), "the old block could not"
    assert (a[TACTIC_SLICE] != b[TACTIC_SLICE]).any()


def test_a_splash_attacker_behind_the_front_line_is_still_seen():
    me = unit(1, "MARINE", 0)
    front = [unit(10 + i, "ZEALOT", 2, y=i * 0.5, hp=150) for i in range(6)]
    seen = encode_unit(me, [me], front + [unit(30, "COLOSSUS", 9, hp=350)])
    base = TACTIC_SLICE.start + 21
    assert seen[base] == pytest.approx(9 / 12) and seen[base + 2] == 1.0


def test_every_army_unit_the_encoder_knows_has_an_entry():
    from bot.common.unit_types import _ARMORED_GROUND_NAMES, _LIGHT_GROUND_NAMES

    known = _ARMORED_GROUND_NAMES | _LIGHT_GROUND_NAMES
    missing = {n for n in known if n not in KINDS and not n.endswith("_COMBAT")}
    assert missing <= {"ROACHBURROWED"}, missing
    assert kind_of(unit(1, "SOMETHING_NEW", 0)).value > 0


# --------------------------------------------------------------------------
# an older checkpoint on the wider interface
# --------------------------------------------------------------------------


@pytest.fixture()
def old_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from train.mappo import MAPPO, MAPPOConfig

    agent = MAPPO(MAPPOConfig(obs_dim=83, action_dim=13, device="cpu"))
    return agent, agent.save(tmp_path / "old.pt")


def test_a_widened_checkpoint_behaves_as_before(old_checkpoint):
    from train.mappo import MAPPO

    old, path = old_checkpoint
    new = MAPPO.widened(path, device="cpu")
    assert (new.cfg.obs_dim, new.cfg.action_dim) == (OBS_DIM, ACTION_DIM)
    obs = np.random.default_rng(0).uniform(-1, 1, (200, OBS_DIM)).astype(np.float32)
    mask = np.ones((200, ACTION_DIM), dtype=bool)
    a, _, va = old.select_actions(obs, mask, deterministic=True)
    b, _, vb = new.select_actions(obs, mask, deterministic=True)
    assert (a == b).all()
    assert vb == pytest.approx(va, abs=1e-4)


def test_an_older_onnx_model_still_plays(old_checkpoint, tmp_path):
    pytest.importorskip("onnxruntime")
    from bot.micro.rl_policy import OnnxPolicy
    from train.export import export_actor

    old, _ = old_checkpoint
    policy = OnnxPolicy(export_actor(old.actor, tmp_path / "old.onnx", obs_dim=83, action_dim=13))
    obs = np.random.default_rng(1).uniform(-1, 1, (50, OBS_DIM)).astype(np.float32)
    mask = np.ones((50, ACTION_DIM), dtype=bool)
    assert (policy.act(obs, mask) == old.select_actions(obs, mask, deterministic=True)[0]).all()
    assert (policy.act(obs) < 13).all()

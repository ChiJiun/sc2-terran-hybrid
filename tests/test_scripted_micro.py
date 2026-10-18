"""Tests for the scripted micro baseline.

The baseline is the yardstick the RL policy is measured against, so its
behaviour needs to be pinned down precisely. If the baseline silently stops
stutter-stepping, the A/B comparison flatters the policy and we would draw the
wrong conclusion from the experiment.
"""

from __future__ import annotations

import pytest

from bot.common.unit_types import FakeUnit, Vec2
from bot.micro.actions import ACTION_DIM, MOVE_ACTIONS, MicroAction, direction_of
from bot.micro.scripted import ScriptedMicro, ScriptedMicroConfig, _compass


def marine(tag: int, x: float, y: float, **kw) -> FakeUnit:
    return FakeUnit(tag=tag, position=Vec2(x, y), health=45.0, health_max=45.0, **kw)


def zergling(tag: int, x: float, y: float, hp: float = 35.0, **kw) -> FakeUnit:
    return FakeUnit(
        tag=tag, position=Vec2(x, y), health=hp, health_max=35.0,
        _type_name="ZERGLING", **kw
    )


@pytest.fixture()
def micro() -> ScriptedMicro:
    return ScriptedMicro()


# --------------------------------------------------------------------------
# no enemies
# --------------------------------------------------------------------------


def test_regroups_when_no_enemy_is_visible(micro: ScriptedMicro):
    me = marine(1, 0, 0)
    assert micro.act(me, [me, marine(2, 10, 0)], []) == int(MicroAction.RETREAT)


def test_holds_when_alone_with_no_enemy(micro: ScriptedMicro):
    """No army to regroup with and nothing to shoot: standing still is correct."""
    me = marine(1, 0, 0)
    assert micro.act(me, [], []) == int(MicroAction.HOLD)


# --------------------------------------------------------------------------
# engaging
# --------------------------------------------------------------------------


def test_attacks_a_healthy_enemy_in_range(micro: ScriptedMicro):
    me = marine(1, 0, 0)
    assert micro.act(me, [me], [zergling(50, 2.0, 0.0)]) == int(MicroAction.ATTACK_NEAREST)


def test_focus_fires_a_wounded_enemy(micro: ScriptedMicro):
    """Finishing a damaged target removes its damage output from the fight."""
    me = marine(1, 0, 0)
    healthy = zergling(50, 1.5, 0.0, hp=35.0)
    wounded = zergling(51, 3.0, 0.0, hp=5.0)
    assert micro.act(me, [me], [healthy, wounded]) == int(MicroAction.ATTACK_WEAKEST)


def test_ignores_marginal_damage_and_keeps_hitting_the_nearest(micro: ScriptedMicro):
    """Target switching has a cost; a barely-scratched enemy is not worth it."""
    me = marine(1, 0, 0)
    healthy = zergling(50, 1.5, 0.0, hp=35.0)
    scratched = zergling(51, 3.0, 0.0, hp=34.0)
    assert micro.act(me, [me], [healthy, scratched]) == int(MicroAction.ATTACK_NEAREST)


def test_closes_the_distance_when_out_of_range(micro: ScriptedMicro):
    me = marine(1, 0.0, 0.0)
    action = micro.act(me, [me], [zergling(50, 0.0, 20.0)])
    assert action in MOVE_ACTIONS
    assert action == int(MicroAction.MOVE_N), "should walk toward the enemy"


# --------------------------------------------------------------------------
# stutter-stepping
# --------------------------------------------------------------------------


def test_backs_away_from_a_close_threat_while_reloading(micro: ScriptedMicro):
    """The core of the baseline: never stand still during cooldown."""
    me = marine(1, 0.0, 0.0, weapon_cooldown=8.0)
    action = micro.act(me, [me], [zergling(50, 0.0, 2.0)])
    assert action == int(MicroAction.MOVE_S), "must retreat away from a threat to the north"


def test_shoots_instead_of_kiting_once_the_weapon_is_ready(micro: ScriptedMicro):
    me = marine(1, 0.0, 0.0, weapon_cooldown=0.0)
    assert micro.act(me, [me], [zergling(50, 0.0, 2.0)]) == int(MicroAction.ATTACK_NEAREST)


def test_does_not_kite_a_distant_enemy_while_reloading(micro: ScriptedMicro):
    """Retreating from something that cannot reach us just loses map position."""
    me = marine(1, 0.0, 0.0, weapon_cooldown=8.0)
    action = micro.act(me, [me], [zergling(50, 0.0, 4.5)])
    assert action != int(MicroAction.MOVE_S)


def test_retreat_direction_is_directly_away_from_the_threat(micro: ScriptedMicro):
    """Check a diagonal so the compass mapping is exercised, not just the axes."""
    me = marine(1, 0.0, 0.0, weapon_cooldown=8.0)
    action = micro.act(me, [me], [zergling(50, 2.0, 2.0)])
    assert action == int(MicroAction.MOVE_SW)
    d = direction_of(action)
    assert d.x < 0 and d.y < 0


# --------------------------------------------------------------------------
# Stim
# --------------------------------------------------------------------------


def test_stims_in_a_real_fight(micro: ScriptedMicro):
    me = marine(1, 0.0, 0.0)
    foes = [zergling(50, 2.0, 0.0), zergling(51, 3.0, 0.0), zergling(52, 2.5, 1.0)]
    assert micro.act(me, [me], foes, can_stim=True) == int(MicroAction.STIM)


def test_does_not_stim_without_the_upgrade(micro: ScriptedMicro):
    me = marine(1, 0.0, 0.0)
    foes = [zergling(50, 2.0, 0.0), zergling(51, 3.0, 0.0)]
    assert micro.act(me, [me], foes, can_stim=False) != int(MicroAction.STIM)


def test_does_not_stim_for_a_lone_scout(micro: ScriptedMicro):
    """Wasting 10 HP on one enemy is a net loss."""
    me = marine(1, 0.0, 0.0)
    assert micro.act(me, [me], [zergling(50, 2.0, 0.0)], can_stim=True) != int(MicroAction.STIM)


def test_does_not_stim_when_too_damaged_to_afford_it(micro: ScriptedMicro):
    me = marine(1, 0.0, 0.0)
    me.health = 9.0  # 20% -- Stim's 10 HP would very nearly kill it
    foes = [zergling(50, 2.0, 0.0), zergling(51, 3.0, 0.0), zergling(52, 2.5, 1.0)]
    assert micro.act(me, [me], foes, can_stim=True) != int(MicroAction.STIM)


def test_does_not_re_stim_an_already_stimmed_unit(micro: ScriptedMicro):
    me = marine(1, 0.0, 0.0, has_buff_stim=True)
    foes = [zergling(50, 2.0, 0.0), zergling(51, 3.0, 0.0), zergling(52, 2.5, 1.0)]
    assert micro.act(me, [me], foes, can_stim=True) != int(MicroAction.STIM)


def test_does_not_stim_before_the_fight_is_joined(micro: ScriptedMicro):
    """Stim burns HP for a duration; spending it while walking wastes both."""
    me = marine(1, 0.0, 0.0)
    faraway = [zergling(50, 0.0, 25.0), zergling(51, 1.0, 25.0), zergling(52, 2.0, 25.0)]
    assert micro.act(me, [me], faraway, can_stim=True) != int(MicroAction.STIM)


# --------------------------------------------------------------------------
# contract with the action space
# --------------------------------------------------------------------------


def test_every_decision_is_a_valid_action_id(micro: ScriptedMicro):
    """Fuzz the controller; any out-of-range id would crash the dispatcher."""
    import random

    rng = random.Random(0)
    for _ in range(500):
        me = marine(1, 0.0, 0.0, weapon_cooldown=rng.choice([0.0, 5.0]))
        me.health = rng.uniform(1.0, 45.0)
        allies = [me] + [
            marine(t, rng.uniform(-20, 20), rng.uniform(-20, 20))
            for t in range(2, rng.randint(2, 6))
        ]
        enemies = [
            zergling(t, rng.uniform(-20, 20), rng.uniform(-20, 20), hp=rng.uniform(1, 35))
            for t in range(50, 50 + rng.randint(0, 5))
        ]
        action = micro.act(me, allies, enemies, can_stim=rng.choice([True, False]))
        assert 0 <= action < ACTION_DIM


def test_act_group_returns_one_action_per_unit(micro: ScriptedMicro):
    squad = [marine(t, float(t), 0.0) for t in range(1, 6)]
    actions = micro.act_group(squad, squad, [zergling(50, 0.0, 3.0)])
    assert len(actions) == 5
    assert all(0 <= a < ACTION_DIM for a in actions)


def test_act_group_of_an_empty_squad_is_empty(micro: ScriptedMicro):
    assert micro.act_group([], [], []) == []


def test_decisions_are_deterministic(micro: ScriptedMicro):
    """Needed for a meaningful A/B test: the baseline must not vary run to run."""
    me = marine(1, 0.0, 0.0)
    allies = [me, marine(2, 1.0, 1.0)]
    enemies = [zergling(50, 2.0, 0.0, hp=10.0), zergling(51, 2.0, 0.0, hp=10.0)]
    first = micro.act(me, allies, enemies, can_stim=True)
    for _ in range(50):
        assert micro.act(me, allies, enemies, can_stim=True) == first


def test_config_is_honoured(micro: ScriptedMicro):
    """A tighter engage range must change the decision, proving config is live."""
    me = marine(1, 0.0, 0.0)
    foe = [zergling(50, 4.0, 0.0)]
    assert ScriptedMicro().act(me, [me], foe) == int(MicroAction.ATTACK_NEAREST)
    tight = ScriptedMicro(ScriptedMicroConfig(engage_range=2.0))
    assert tight.act(me, [me], foe) in MOVE_ACTIONS


# --------------------------------------------------------------------------
# compass helper
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        (0.0, 1.0, MicroAction.MOVE_N),
        (1.0, 1.0, MicroAction.MOVE_NE),
        (1.0, 0.0, MicroAction.MOVE_E),
        (1.0, -1.0, MicroAction.MOVE_SE),
        (0.0, -1.0, MicroAction.MOVE_S),
        (-1.0, -1.0, MicroAction.MOVE_SW),
        (-1.0, 0.0, MicroAction.MOVE_W),
        (-1.0, 1.0, MicroAction.MOVE_NW),
        (0.1, 5.0, MicroAction.MOVE_N),  # nearly north snaps to north
    ],
)
def test_compass_maps_headings_to_the_right_move(dx, dy, expected):
    assert _compass(dx, dy) == int(expected)


def test_compass_of_a_zero_vector_holds_instead_of_guessing():
    """Two units can briefly occupy the same point; picking a random direction
    there would produce visible jitter."""
    assert _compass(0.0, 0.0) == int(MicroAction.HOLD)

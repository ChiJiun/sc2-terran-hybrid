"""Tests for reward shaping.

A sign error or a double-count here produces a plausible-looking training curve
and an agent that has learned the wrong game. Every component is pinned
independently, and the composite behaviours we actually want (trade favourably,
focus fire, do not stall) are asserted as properties.
"""

from __future__ import annotations

import pytest

from train.reward import (
    CombatSnapshot,
    RewardConfig,
    distribute,
    step_reward,
)


def snap(allies: dict | None = None, enemies: dict | None = None) -> CombatSnapshot:
    return CombatSnapshot(ally_health=dict(allies or {}), enemy_health=dict(enemies or {}))


CFG = RewardConfig()


# --------------------------------------------------------------------------
# components in isolation
# --------------------------------------------------------------------------


def test_a_quiet_step_costs_only_the_time_penalty():
    before = snap({1: 45.0}, {50: 35.0})
    r = step_reward(before, snap({1: 45.0}, {50: 35.0}))
    assert r.damage_dealt == 0.0
    assert r.damage_taken == 0.0
    assert r.total == pytest.approx(CFG.time_penalty)


def test_dealing_damage_is_rewarded():
    r = step_reward(snap({1: 45.0}, {50: 35.0}), snap({1: 45.0}, {50: 20.0}))
    assert r.damage_dealt == pytest.approx(CFG.damage_dealt * 15.0 / CFG.scale)
    assert r.damage_dealt > 0.0


def test_taking_damage_is_penalised():
    r = step_reward(snap({1: 45.0}, {50: 35.0}), snap({1: 30.0}, {50: 35.0}))
    assert r.damage_taken == pytest.approx(CFG.damage_taken * 15.0 / CFG.scale)
    assert r.damage_taken < 0.0


def test_a_kill_is_rewarded_and_a_death_penalised():
    r = step_reward(snap({1: 45.0, 2: 45.0}, {50: 5.0, 51: 35.0}), snap({1: 45.0}, {51: 35.0}))
    assert r.kills == pytest.approx(CFG.enemy_killed)
    assert r.deaths == pytest.approx(CFG.ally_died)


def test_healing_is_not_counted_as_negative_damage():
    """Medivacs exist; regained health must not be scored as damage taken."""
    r = step_reward(snap({1: 20.0}, {50: 35.0}), snap({1: 45.0}, {50: 35.0}))
    assert r.damage_taken == 0.0


def test_a_kill_is_not_double_counted_as_damage():
    """Crediting the dead unit's remaining health as damage *and* a kill would
    over-reward finishing an already-doomed target."""
    r = step_reward(snap({1: 45.0}, {50: 35.0}), snap({1: 45.0}, {}))
    assert r.damage_dealt == 0.0
    assert r.kills == pytest.approx(CFG.enemy_killed)


def test_a_newly_appeared_unit_does_not_affect_damage():
    """Reinforcements walking into the fight are not damage."""
    r = step_reward(snap({1: 45.0}, {50: 35.0}), snap({1: 45.0, 2: 45.0}, {50: 35.0, 51: 35.0}))
    assert r.damage_dealt == 0.0
    assert r.damage_taken == 0.0
    assert r.kills == 0.0
    assert r.deaths == 0.0


# --------------------------------------------------------------------------
# terminal outcomes
# --------------------------------------------------------------------------


def test_wiping_the_enemy_out_wins():
    r = step_reward(snap({1: 45.0}, {50: 5.0}), snap({1: 45.0}, {}), done=True)
    assert r.terminal == pytest.approx(CFG.win)
    assert r.total > 0.0


def test_losing_the_whole_army_loses():
    r = step_reward(snap({1: 5.0}, {50: 35.0}), snap({}, {50: 35.0}), done=True)
    assert r.terminal == pytest.approx(CFG.loss)
    assert r.total < 0.0


def test_a_timeout_is_penalised_as_heavily_as_a_loss():
    """Running out the clock is a failure, not a draw.

    This test previously asserted the opposite -- that a timeout scores 0.0 -- and
    that assertion was the bug. With a neutral timeout, refusing to engage cost
    only the time penalty while losing a fight cost far more, so the agent learned
    to avoid combat entirely: 180k steps with damage_dealt pinned at 0.0.
    """
    r = step_reward(snap({1: 45.0}, {50: 35.0}), snap({1: 40.0}, {50: 30.0}), done=True)
    assert r.terminal == pytest.approx(CFG.timeout)
    assert r.terminal < 0.0


def test_stalling_is_worse_than_fighting_and_losing():
    """The property that closes the loophole.

    An agent that never engages must end up with a worse return than one that
    fights and loses, otherwise doing nothing is the optimal policy. Note the
    losing arm still banks the damage it dealt, which is what leaves a gradient
    toward fighting *better* instead of not fighting.
    """
    start = snap({1: 45.0, 2: 45.0}, {50: 35.0, 51: 35.0})

    # Never engaged: full health on both sides, clock runs out.
    stalled = sum(
        step_reward(start, start).total for _ in range(100)
    ) + step_reward(start, start, done=True).total

    # Fought hard, killed one, lost the squad.
    fought = (
        step_reward(start, snap({1: 20.0, 2: 20.0}, {50: 5.0, 51: 35.0})).total
        + step_reward(
            snap({1: 20.0, 2: 20.0}, {50: 5.0, 51: 35.0}),
            snap({1: 5.0}, {51: 35.0}),
        ).total
        + step_reward(snap({1: 5.0}, {51: 35.0}), snap({}, {51: 35.0}), done=True).total
    )

    assert stalled < fought, (
        f"stalling ({stalled:.1f}) must not beat fighting and losing ({fought:.1f})"
    )


def test_mutual_annihilation_is_neither_a_win_nor_a_loss():
    """Trading everything away is a real outcome, not an avoidance strategy."""
    r = step_reward(snap({1: 5.0}, {50: 5.0}), snap({}, {}), done=True)
    assert r.terminal == 0.0


def test_terminal_bonus_is_only_applied_when_done():
    mid = step_reward(snap({1: 45.0}, {50: 5.0}), snap({1: 45.0}, {}), done=False)
    assert mid.terminal == 0.0


# --------------------------------------------------------------------------
# the behaviours these coefficients are meant to produce
# --------------------------------------------------------------------------


def test_trading_damage_evenly_is_still_positive():
    """Dealing damage outweighs taking it, so the agent prefers fighting to
    turtling -- a bot that never engages cannot win a game."""
    r = step_reward(snap({1: 45.0}, {50: 35.0}), snap({1: 35.0}, {50: 25.0}))
    assert r.damage_dealt + r.damage_taken > 0.0


def test_a_kill_beats_spreading_the_same_damage_around():
    """This is what makes focus fire emerge rather than being hardcoded."""
    before = snap({1: 45.0}, {50: 10.0, 51: 35.0})
    focused = step_reward(before, snap({1: 45.0}, {51: 35.0}))
    spread = step_reward(before, snap({1: 45.0}, {50: 5.0, 51: 30.0}))
    assert focused.total > spread.total


def test_stalling_is_punished_over_time():
    quiet_before = snap({1: 45.0}, {50: 35.0})
    total = sum(step_reward(quiet_before, quiet_before).total for _ in range(100))
    assert total < 0.0


def test_dying_is_worse_than_the_damage_that_killed_you():
    """Otherwise trading a Marine for a sliver of damage looks acceptable."""
    before = snap({1: 10.0}, {50: 35.0})
    died = step_reward(before, snap({}, {50: 35.0}))
    survived = step_reward(before, snap({1: 1.0}, {50: 35.0}))
    assert died.total < survived.total


def test_breakdown_total_is_the_sum_of_its_parts():
    r = step_reward(snap({1: 45.0, 2: 20.0}, {50: 30.0}), snap({1: 40.0}, {}), done=True)
    assert r.total == pytest.approx(
        r.damage_dealt + r.damage_taken + r.kills + r.deaths + r.terminal + r.time
    )


def test_config_is_honoured():
    aggressive = RewardConfig(damage_dealt=10.0)
    r = step_reward(
        snap({1: 45.0}, {50: 35.0}), snap({1: 45.0}, {50: 20.0}), config=aggressive
    )
    assert r.damage_dealt == pytest.approx(10.0 * 15.0 / aggressive.scale)


# --------------------------------------------------------------------------
# snapshot helpers and distribution
# --------------------------------------------------------------------------


def test_snapshot_totals_and_counts():
    s = snap({1: 45.0, 2: 20.0}, {50: 35.0})
    assert s.ally_total == pytest.approx(65.0)
    assert s.enemy_total == pytest.approx(35.0)
    assert s.allies_alive == 2
    assert s.enemies_alive == 1


def test_empty_snapshot_is_all_zeros():
    s = snap()
    assert s.ally_total == 0.0
    assert s.allies_alive == 0


def test_reward_is_shared_equally_across_surviving_units():
    """Joint outcomes get a joint reward; attributing a kill to whoever fired
    last would credit timing rather than positioning."""
    shared = distribute(2.5, [1, 2, 3])
    assert shared == {1: 2.5, 2: 2.5, 3: 2.5}


def test_distributing_to_a_wiped_out_squad_is_empty():
    assert distribute(5.0, []) == {}

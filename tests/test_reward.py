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
    fired_between,
    step_reward,
    unit_rewards,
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


# --------------------------------------------------------------------------
# per-unit credit
# --------------------------------------------------------------------------


def fight(cooldown_before: dict, cooldown_after: dict, allies_after: dict, enemies_after: dict):
    """Three Marines against two enemies; returns (before, after, team reward)."""
    before = CombatSnapshot(
        ally_health={1: 45.0, 2: 45.0, 3: 45.0},
        enemy_health={50: 45.0, 51: 45.0},
        ally_cooldown=dict(cooldown_before),
    )
    after = CombatSnapshot(
        ally_health=dict(allies_after), enemy_health=dict(enemies_after), ally_cooldown=dict(cooldown_after)
    )
    return before, after, step_reward(before, after)


OWN = RewardConfig(own_weight=0.5)


def test_a_cooldown_that_went_up_is_a_shot():
    before = CombatSnapshot(ally_cooldown={1: 0.0, 2: 6.0, 3: 2.0})
    after = CombatSnapshot(ally_cooldown={1: 2.1, 2: 0.0, 3: 3.1, 4: 9.0})
    # 2 only counted down; 4 was not there before, so nothing is known about it.
    assert fired_between(before, after) == {1, 3}


def test_without_own_weight_the_reward_is_the_shared_one():
    before, after, team = fight({1: 0, 2: 0, 3: 0}, {1: 5, 2: 0, 3: 0}, {1: 45, 2: 30, 3: 45}, {50: 39, 51: 45})
    assert unit_rewards(before, after, team, [1, 2, 3]) == [pytest.approx(team.total)] * 3


@pytest.mark.parametrize("weight", [0.25, 0.5, 1.0])
def test_the_mean_over_the_units_is_always_the_team_reward(weight):
    """The buffer pays a dead unit the squad's reward for the rest of the
    episode and reads it off the mean of a step's rows."""
    cfg = RewardConfig(own_weight=weight)
    cases = [
        fight({1: 0, 2: 0, 3: 0}, {1: 5, 2: 0, 3: 0}, {1: 45, 2: 30, 3: 45}, {50: 39, 51: 45}),
        fight({1: 0, 2: 0, 3: 0}, {1: 5, 3: 5}, {1: 20, 3: 45}, {51: 12}),  # a death and a kill
        fight({1: 3, 2: 3, 3: 3}, {1: 0, 2: 0, 3: 0}, {1: 45, 2: 45, 3: 45}, {50: 40, 51: 45}),
        fight({1: 0, 2: 0, 3: 0}, {}, {}, {50: 45, 51: 45}),  # wiped out in one step
    ]
    for before, after, team in cases:
        rewards = unit_rewards(before, after, team, [1, 2, 3], config=cfg)
        assert sum(rewards) / 3 == pytest.approx(team.total, abs=1e-6)


def test_the_unit_that_fired_is_paid_for_the_damage():
    before, after, team = fight({1: 0, 2: 0, 3: 0}, {1: 5, 2: 0, 3: 0}, {1: 45, 2: 45, 3: 45}, {50: 39, 51: 45})
    shooter, idle, also_idle = unit_rewards(before, after, team, [1, 2, 3], config=OWN)
    assert shooter > idle == also_idle
    # Half the damage term stays shared; the other half is all the shooter's.
    assert shooter - idle == pytest.approx(0.5 * 3 * team.damage_dealt)


def test_the_unit_that_was_hit_pays_for_it():
    before, after, team = fight({1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}, {1: 45, 2: 29, 3: 45}, {50: 45, 51: 45})
    safe, hit, also_safe = unit_rewards(before, after, team, [1, 2, 3], config=OWN)
    assert hit < safe == also_safe
    assert safe - hit == pytest.approx(-0.5 * 3 * team.damage_taken)


def test_stepping_out_of_a_hit_is_worth_more_to_the_unit_than_to_the_squad():
    """The reason for all of this: the same saved hit, seen by the unit that
    saved it, under the two schemes."""
    hit = fight({1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}, {1: 45, 2: 29, 3: 45}, {50: 45, 51: 45})
    dodged = fight({1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}, {1: 45, 2: 45, 3: 45}, {50: 45, 51: 45})
    gain = lambda cfg: (  # noqa: E731
        unit_rewards(*dodged, [1, 2, 3], config=cfg)[1] - unit_rewards(*hit, [1, 2, 3], config=cfg)[1]
    )
    assert gain(RewardConfig(own_weight=1.0)) == pytest.approx(3 * gain(RewardConfig()))


def test_the_death_penalty_goes_to_the_unit_that_died():
    before, after, team = fight({1: 0, 2: 0, 3: 0}, {1: 0, 3: 0}, {1: 45, 3: 45}, {50: 45, 51: 45})
    survivor, dead, _ = unit_rewards(before, after, team, [1, 2, 3], config=OWN)
    assert survivor - dead == pytest.approx(-0.5 * 3 * team.deaths)


def test_damage_nobody_was_seen_firing_is_split_among_the_survivors():
    """A Marauder's shell lands a step after the cooldown went up."""
    before, after, team = fight({1: 5, 2: 5, 3: 5}, {1: 0, 3: 0}, {1: 45, 3: 45}, {50: 30, 51: 45})
    a, dead, b = unit_rewards(before, after, team, [1, 2, 3], config=RewardConfig(own_weight=1.0))
    assert a == b
    assert a - dead == pytest.approx(3 * team.damage_dealt / 2 - 3 * team.deaths)


def test_the_terminal_reward_is_never_split():
    before = CombatSnapshot(ally_health={1: 45.0, 2: 45.0}, enemy_health={50: 5.0}, ally_cooldown={1: 0, 2: 0})
    after = CombatSnapshot(ally_health={1: 45.0, 2: 45.0}, enemy_health={}, ally_cooldown={1: 5, 2: 0})
    team = step_reward(before, after, done=True)
    shooter, other = unit_rewards(before, after, team, [1, 2], config=RewardConfig(own_weight=1.0))
    assert other == pytest.approx(team.terminal + team.time)
    assert shooter == pytest.approx(team.terminal + team.time + 2 * team.kills)


def test_no_units_no_rewards():
    before, after, team = fight({}, {}, {}, {50: 45, 51: 45})
    assert unit_rewards(before, after, team, [], config=OWN) == []

"""Tests for rollout storage and GAE.

GAE bugs are insidious: training still runs, rewards still move, but the agent
learns the wrong thing. The tests below pin the arithmetic against closed-form
values rather than just checking shapes.
"""

from __future__ import annotations

import numpy as np
import pytest

from bot.micro.actions import ACTION_DIM
from bot.micro.encoder import OBS_DIM
from train.buffer import RolloutBuffer, Step, compute_gae


def make_step(tags, *, reward=0.0, value=0.0, done=False) -> Step:
    n = len(tags)
    return Step(
        obs=np.zeros((n, OBS_DIM), dtype=np.float32),
        mask=np.ones((n, ACTION_DIM), dtype=bool),
        action=np.zeros(n, dtype=np.int64),
        log_prob=np.zeros(n, dtype=np.float32),
        value=np.full(n, value, dtype=np.float32),
        reward=np.full(n, reward, dtype=np.float32),
        done=done,
        unit_tags=np.asarray(tags, dtype=np.int64),
    )


# --------------------------------------------------------------------------
# GAE arithmetic
# --------------------------------------------------------------------------


def test_single_terminal_step_advantage_is_reward_minus_value():
    adv, ret = compute_gae(
        np.array([1.0], np.float32), np.array([0.25], np.float32), np.array([True])
    )
    assert adv[0] == pytest.approx(0.75)
    assert ret[0] == pytest.approx(1.0)


def test_zero_reward_with_perfect_value_gives_zero_advantage():
    r = np.zeros(5, np.float32)
    v = np.zeros(5, np.float32)
    d = np.array([False, False, False, False, True])
    adv, ret = compute_gae(r, v, d)
    assert np.allclose(adv, 0.0)
    assert np.allclose(ret, 0.0)


def test_gae_matches_hand_computed_two_step_case():
    """Closed form for T=2, gamma=0.9, lam=0.5, terminal at t=1.

        delta_1 = 2.0 + 0 - 1.0 = 1.0            (terminal: no bootstrap)
        gae_1   = 1.0
        delta_0 = 1.0 + 0.9*1.0 - 0.5 = 1.4
        gae_0   = 1.4 + 0.9*0.5*1.0 = 1.85
    """
    adv, ret = compute_gae(
        np.array([1.0, 2.0], np.float32),
        np.array([0.5, 1.0], np.float32),
        np.array([False, True]),
        gamma=0.9,
        lam=0.5,
    )
    assert adv[1] == pytest.approx(1.0)
    assert adv[0] == pytest.approx(1.85)
    assert ret[0] == pytest.approx(1.85 + 0.5)


def test_terminal_flag_blocks_the_bootstrap():
    """Reward must not leak across an episode boundary.

    Same trajectory, but marking t=0 terminal cuts the future off, so its
    advantage collapses to the immediate TD error.
    """
    r = np.array([1.0, 5.0], np.float32)
    v = np.array([0.0, 0.0], np.float32)
    leaky, _ = compute_gae(r, v, np.array([False, True]), gamma=0.99, lam=1.0)
    cut, _ = compute_gae(r, v, np.array([True, True]), gamma=0.99, lam=1.0)
    assert leaky[0] == pytest.approx(1.0 + 0.99 * 5.0)
    assert cut[0] == pytest.approx(1.0)


def test_last_value_bootstraps_a_truncated_trajectory():
    """Cutting a rollout mid-episode must use the critic, not assume zero."""
    r = np.zeros(1, np.float32)
    v = np.zeros(1, np.float32)
    adv, _ = compute_gae(r, v, np.array([False]), gamma=0.99, last_value=10.0)
    assert adv[0] == pytest.approx(9.9)


def test_returns_always_equal_advantage_plus_value():
    rng = np.random.default_rng(0)
    r = rng.normal(size=32).astype(np.float32)
    v = rng.normal(size=32).astype(np.float32)
    d = rng.random(32) < 0.2
    adv, ret = compute_gae(r, v, d)
    np.testing.assert_allclose(ret, adv + v, rtol=1e-5)


# --------------------------------------------------------------------------
# buffer bookkeeping
# --------------------------------------------------------------------------


def test_step_rejects_mismatched_row_counts():
    """Catches a ragged batch at insertion instead of deep inside the update."""
    with pytest.raises(ValueError, match="log_prob"):
        Step(
            obs=np.zeros((3, OBS_DIM), np.float32),
            mask=np.ones((3, ACTION_DIM), bool),
            action=np.zeros(3, np.int64),
            log_prob=np.zeros(2, np.float32),  # wrong
            value=np.zeros(3, np.float32),
            reward=np.zeros(3, np.float32),
            done=False,
            unit_tags=np.arange(3, dtype=np.int64),
        )


def test_num_transitions_counts_unit_steps_not_timesteps():
    buf = RolloutBuffer()
    buf.add(make_step([1, 2, 3]))
    buf.add(make_step([1, 2]))
    assert len(buf) == 2
    assert buf.num_transitions == 5


def test_compute_on_empty_buffer_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        RolloutBuffer().compute()


def test_compute_emits_one_row_per_unit_step_with_correct_dtypes():
    buf = RolloutBuffer()
    buf.add(make_step([1, 2], reward=1.0))
    buf.add(make_step([1, 2], reward=1.0, done=True))
    out = buf.compute()
    assert out["obs"].shape == (4, OBS_DIM)
    assert out["mask"].shape == (4, ACTION_DIM)
    assert out["action"].dtype == np.int64
    assert out["mask"].dtype == bool
    for key in ("log_prob", "value", "advantage", "returns"):
        assert out[key].shape == (4,)
        assert out[key].dtype == np.float32


def test_a_dead_unit_does_not_bootstrap_from_a_value_of_its_own():
    """A Marine that stops appearing has died; it has no state to value.

    Unit 2 is present only at t=0. The large ``last_value`` deliberately handed
    to it must be ignored. What it does get is the team's future, here the
    surviving unit's bootstrap -- see the tests below.
    """
    buf = RolloutBuffer(gamma=1.0, lam=1.0)
    buf.add(make_step([1, 2], reward=0.0, value=0.0))
    buf.add(make_step([1], reward=0.0, value=0.0, done=False))
    out = buf.compute(last_values={1: 5.0, 2: 100.0})

    tags = out["unit_tags"]
    dead = out["advantage"][tags == 2]
    alive = out["advantage"][tags == 1]

    assert dead.size == 1
    assert dead[0] == pytest.approx(5.0), "the team's future, not its own last_value"
    assert alive[-1] == pytest.approx(5.0), "surviving unit consumes its bootstrap"


def test_a_dead_unit_is_credited_with_what_the_team_goes_on_to_earn():
    """The reward is shared, and the episode does not end with one unit.

    Cutting a unit's return at its death pays for staying alive: the unit that
    walks into the fight forfeits the kills and the win, the one that hangs back
    collects them. Trained that way, a policy started at attack-move unlearned
    attacking.
    """
    gamma = 0.9
    buf = RolloutBuffer(gamma=gamma, lam=1.0)
    buf.add(make_step([1, 2], reward=1.0))            # unit 2 dies after this
    buf.add(make_step([1], reward=2.0))
    buf.add(make_step([1], reward=20.0, done=True))   # the team wins
    out = buf.compute()

    survivor_first = out["returns"][out["unit_tags"] == 1][0]
    dead = out["returns"][out["unit_tags"] == 2]
    assert dead.size == 1
    assert dead[0] == pytest.approx(1.0 + gamma * 2.0 + gamma**2 * 20.0)
    assert dead[0] == pytest.approx(survivor_first), "same step, same team, same return"


def test_the_teams_future_stops_at_the_end_of_the_episode():
    """Nothing from the next episode may leak into a unit that died in this one."""
    buf = RolloutBuffer(gamma=1.0, lam=1.0)
    buf.add(make_step([1, 2], reward=1.0))
    buf.add(make_step([1], reward=3.0, done=True))
    buf.add(make_step([8, 9], reward=100.0))          # next episode, new units
    buf.add(make_step([8, 9], reward=100.0, done=True))
    out = buf.compute()
    assert out["returns"][out["unit_tags"] == 2][0] == pytest.approx(4.0)


def test_a_unit_that_dies_as_the_team_loses_shares_the_loss():
    buf = RolloutBuffer(gamma=1.0, lam=1.0)
    buf.add(make_step([1, 2], reward=0.0))
    buf.add(make_step([1], reward=-20.0, done=True))
    out = buf.compute()
    assert out["returns"][out["unit_tags"] == 2][0] == pytest.approx(-20.0)


def test_a_cut_off_episode_continues_with_the_survivors_estimate():
    gamma = 0.5
    buf = RolloutBuffer(gamma=gamma, lam=1.0)
    buf.add(make_step([1, 2, 3], reward=0.0))         # unit 3 dies after this
    buf.add(make_step([1, 2], reward=4.0))            # rollout ends mid-episode
    out = buf.compute(last_values={1: 6.0, 2: 10.0})  # survivors expect 8 on average
    dead = out["returns"][out["unit_tags"] == 3]
    assert dead[0] == pytest.approx(gamma * 4.0 + gamma**2 * 8.0)


def test_unit_tags_align_row_for_row_with_the_other_outputs():
    buf = RolloutBuffer()
    buf.add(make_step([4, 5], reward=1.0))
    buf.add(make_step([4], reward=1.0, done=True))
    out = buf.compute()
    n = out["obs"].shape[0]
    assert out["unit_tags"].shape == (n,)
    assert sorted(out["unit_tags"].tolist()) == [4, 4, 5]


def test_surviving_units_bootstrap_from_their_last_value():
    buf = RolloutBuffer(gamma=1.0, lam=1.0)
    buf.add(make_step([7], reward=0.0, value=0.0, done=False))
    out = buf.compute(last_values={7: 4.0})
    assert out["advantage"][0] == pytest.approx(4.0)


def test_units_absent_from_last_values_bootstrap_from_zero():
    buf = RolloutBuffer(gamma=1.0, lam=1.0)
    buf.add(make_step([7], reward=0.0, value=0.0, done=False))
    out = buf.compute(last_values={})
    assert out["advantage"][0] == pytest.approx(0.0)


def test_units_are_scored_independently_of_squad_size():
    """Per-unit GAE: unit 1's advantage must be unchanged by unit 2 existing."""
    solo = RolloutBuffer(gamma=0.9, lam=0.9)
    solo.add(make_step([1], reward=2.0, value=0.5))
    solo.add(make_step([1], reward=1.0, value=0.5, done=True))

    pair = RolloutBuffer(gamma=0.9, lam=0.9)
    pair.add(make_step([1, 2], reward=2.0, value=0.5))
    pair.add(make_step([1, 2], reward=1.0, value=0.5, done=True))

    a_solo = solo.compute()["advantage"]
    a_pair = pair.compute()["advantage"]
    np.testing.assert_allclose(np.sort(a_solo), np.sort(np.unique(a_pair)), rtol=1e-5)


def test_clear_resets_the_buffer():
    buf = RolloutBuffer()
    buf.add(make_step([1]))
    buf.clear()
    assert len(buf) == 0
    assert buf.num_transitions == 0


def test_all_outputs_are_finite_on_noisy_input():
    rng = np.random.default_rng(7)
    buf = RolloutBuffer()
    for t in range(12):
        tags = list(range(1, rng.integers(2, 6)))
        buf.add(
            make_step(
                tags,
                reward=float(rng.normal()),
                value=float(rng.normal()),
                done=(t == 11),
            )
        )
    out = buf.compute()
    for key, arr in out.items():
        if arr.dtype != bool:
            assert np.isfinite(arr).all(), f"{key} contains non-finite values"


# --------------------------------------------------------------------------
# critic context
# --------------------------------------------------------------------------


def test_each_row_carries_the_mean_observation_of_its_own_group():
    """The PPO update shuffles rows from different steps together. The critic's
    group context therefore has to travel with the row; a mean over whatever
    shares a minibatch is not the context the value was predicted from."""
    buf = RolloutBuffer()
    first = make_step([1, 2])
    first.obs[0, 0], first.obs[1, 0] = 2.0, 4.0
    second = make_step([1, 2, 3], done=True)
    second.obs[:, 0] = [10.0, 20.0, 30.0]
    # make_step built ctx from the all-zero obs; rebuild as the encoder would.
    first.ctx = first.obs.mean(axis=0)
    second.ctx = second.obs.mean(axis=0)
    buf.add(first)
    buf.add(second)

    out = buf.compute()
    assert out["ctx"].shape == out["obs"].shape and out["ctx"].dtype == np.float32
    for obs0, ctx0 in zip(out["obs"][:, 0], out["ctx"][:, 0]):
        assert ctx0 == (3.0 if obs0 in (2.0, 4.0) else 20.0)


def test_the_context_defaults_to_the_group_mean():
    obs = np.zeros((3, OBS_DIM), dtype=np.float32)
    obs[:, 5] = [1.0, 2.0, 6.0]
    step = Step(
        obs=obs,
        mask=np.ones((3, ACTION_DIM), dtype=bool),
        action=np.zeros(3, dtype=np.int64),
        log_prob=np.zeros(3, dtype=np.float32),
        value=np.zeros(3, dtype=np.float32),
        reward=np.zeros(3, dtype=np.float32),
        done=False,
        unit_tags=np.arange(3, dtype=np.int64),
    )
    assert step.ctx.shape == (OBS_DIM,) and step.ctx[5] == pytest.approx(3.0)

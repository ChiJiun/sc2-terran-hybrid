"""Tests for episode generation -- the part of the environment that is not the game.

``train/env.py`` cannot be exercised offline, so the decisions that used to be
buried in it (and were wrong: fights always faced east, RETREAT walked towards
the enemy) live in ``train/episode.py`` as a pure function, and are pinned here.
"""

from __future__ import annotations

import math
import random

import pytest

from train.episode import RETREAT_DISTANCE, EpisodeResult, sample_episode
from train.scenarios import EASY_ADVANTAGE, EVEN_FIGHT, OUTNUMBERED


def _centroid(placements):
    n = len(placements)
    return sum(p.dx for p in placements) / n, sum(p.dy for p in placements) / n


def test_the_same_seed_gives_the_same_episode():
    """What lets the evaluation protocol hand every policy identical fights."""
    a = sample_episode(OUTNUMBERED, random.Random(42))
    b = sample_episode(OUTNUMBERED, random.Random(42))
    assert a == b


def test_different_seeds_give_different_layouts():
    a = sample_episode(OUTNUMBERED, random.Random(1))
    b = sample_episode(OUTNUMBERED, random.Random(2))
    assert a.angle != b.angle
    assert a.allies != b.allies


def test_fights_face_every_direction_not_just_east():
    """The original layout always put the enemy to the east, which lets a policy
    learn a compass direction instead of 'towards the enemy'."""
    rng = random.Random(0)
    quadrants = set()
    for _ in range(200):
        ep = sample_episode(EVEN_FIGHT, rng)
        ex, ey = _centroid(ep.enemies)
        ax, ay = _centroid(ep.allies)
        quadrants.add((ex - ax > 0, ey - ay > 0))
    assert len(quadrants) == 4


def test_rotation_can_be_turned_off_to_reproduce_the_old_layout():
    ep = sample_episode(EVEN_FIGHT, random.Random(3), rotate=False)
    assert ep.angle == 0.0
    assert _centroid(ep.enemies)[0] > 0 > _centroid(ep.allies)[0]


def test_groups_start_the_scenario_separation_apart():
    rng = random.Random(5)
    for _ in range(50):
        ep = sample_episode(EVEN_FIGHT, rng)
        (ax, ay), (ex, ey) = ep.ally_anchor, ep.enemy_anchor
        assert math.hypot(ex - ax, ey - ay) == pytest.approx(EVEN_FIGHT.separation)
        # Individual units are scattered around the anchor, within the spread.
        for p in ep.allies:
            assert abs(p.dx - ax) <= 3.0 + 1e-9 and abs(p.dy - ay) <= 3.0 + 1e-9


def test_retreat_points_away_from_the_enemy():
    """RETREAT used to rally on the map centre, i.e. halfway to the enemy."""
    rng = random.Random(7)
    for _ in range(50):
        ep = sample_episode(EVEN_FIGHT, rng)
        (ax, ay), (ex, ey), (rx, ry) = ep.ally_anchor, ep.enemy_anchor, ep.rally_offset
        to_enemy = math.hypot(ex - ax, ey - ay)
        rally_to_enemy = math.hypot(ex - rx, ey - ry)
        assert rally_to_enemy == pytest.approx(to_enemy + RETREAT_DISTANCE)
        assert math.hypot(rx - ax, ry - ay) == pytest.approx(RETREAT_DISTANCE)


def test_unit_counts_vary_by_at_most_one_per_group():
    rng = random.Random(9)
    seen_allies, seen_enemies = set(), set()
    for _ in range(300):
        ep = sample_episode(OUTNUMBERED, rng)
        marines = sum(1 for p in ep.allies if p.unit_type == "MARINE")
        marauders = sum(1 for p in ep.allies if p.unit_type == "MARAUDER")
        assert 7 <= marines <= 9 and 1 <= marauders <= 3
        seen_allies.add(len(ep.allies))
        seen_enemies.add(len(ep.enemies))
    assert len(seen_allies) > 1 and len(seen_enemies) > 1


def test_fixed_count_scenarios_stay_fixed():
    rng = random.Random(11)
    for _ in range(20):
        ep = sample_episode(EASY_ADVANTAGE, rng)
        assert len(ep.allies) == 8 and len(ep.enemies) == 3


def test_stim_is_never_available_where_the_scenario_forbids_it():
    rng = random.Random(13)
    assert not any(sample_episode(EASY_ADVANTAGE, rng, stim_prob=1.0).stim for _ in range(50))


def test_stim_and_enemy_behaviour_follow_their_probabilities():
    rng = random.Random(17)
    eps = [sample_episode(EVEN_FIGHT, rng, stim_prob=0.75, attack_prob=0.7) for _ in range(2000)]
    assert sum(e.stim for e in eps) / len(eps) == pytest.approx(0.75, abs=0.04)
    assert sum(e.enemy_attacks for e in eps) / len(eps) == pytest.approx(0.7, abs=0.04)
    assert all(sample_episode(EVEN_FIGHT, rng, stim_prob=1.0, attack_prob=1.0).stim for _ in range(20))
    assert not any(
        sample_episode(EVEN_FIGHT, rng, stim_prob=0.0, attack_prob=0.0).enemy_attacks
        for _ in range(20)
    )


def test_the_layout_does_not_depend_on_the_stim_or_behaviour_settings():
    """Evaluating with Stim off must replay the same fights as with Stim on,
    otherwise the two tables are not comparable."""
    on = sample_episode(OUTNUMBERED, random.Random(21), stim_prob=1.0, attack_prob=1.0)
    off = sample_episode(OUTNUMBERED, random.Random(21), stim_prob=0.0, attack_prob=0.0)
    assert on.allies == off.allies and on.enemies == off.enemies and on.angle == off.angle
    assert on.stim and not off.stim
    assert on.enemy_attacks and not off.enemy_attacks


def _result(**kw) -> EpisodeResult:
    base = dict(
        scenario="even_fight", stage_index=2, won=False, timed_out=False, seconds=10.0,
        allies_start=10, enemies_start=10, allies_left=0, enemies_left=3,
    )
    base.update(kw)
    return EpisodeResult(**base)


def test_outcomes_are_mutually_exclusive_and_named():
    assert _result(won=True, allies_left=4, enemies_left=0).outcome == "win"
    assert _result().outcome == "loss"
    assert _result(timed_out=True, allies_left=5, enemies_left=5).outcome == "timeout"
    assert _result(allies_left=0, enemies_left=0).outcome == "draw"

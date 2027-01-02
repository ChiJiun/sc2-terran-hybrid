"""Tests for scenario definitions and curriculum progression."""

from __future__ import annotations

import pytest

from train.scenarios import (
    CURRICULUM,
    EASY_ADVANTAGE,
    EVEN_FIGHT,
    MOVING_TARGETS,
    OUTNUMBERED,
    SLIGHT_DISADVANTAGE,
    SCENARIOS,
    Curriculum,
    CurriculumConfig,
    Scenario,
    UnitGroup,
)


# --------------------------------------------------------------------------
# scenario definitions
# --------------------------------------------------------------------------


def test_unit_counts_are_summed_across_groups():
    assert EVEN_FIGHT.ally_count == 10
    assert EVEN_FIGHT.enemy_count == 10


def test_the_mirror_stage_is_symmetric():
    assert EVEN_FIGHT.is_symmetric


def test_the_outnumbered_stage_really_is_outnumbered():
    assert OUTNUMBERED.enemy_count > OUTNUMBERED.ally_count
    assert not OUTNUMBERED.is_symmetric


def test_there_is_a_rung_between_the_mirror_match_and_outnumbered():
    """The jump from parity straight to a 40% deficit was too large to learn.

    The first full run cleared even_fight and then sat at 0-6% on outnumbered
    for two million steps while policy entropy collapsed within 40k steps of the
    promotion. An intermediate stage with a strictly smaller deficit is what
    gives the agent a foothold; this pins it in place.
    """
    i_even = CURRICULUM.index(EVEN_FIGHT)
    i_out = CURRICULUM.index(OUTNUMBERED)
    assert i_out - i_even >= 2, "even_fight must not be directly followed by outnumbered"

    ratio = SLIGHT_DISADVANTAGE.enemy_count / SLIGHT_DISADVANTAGE.ally_count
    assert 1.0 < ratio < OUTNUMBERED.enemy_count / OUTNUMBERED.ally_count
    assert SLIGHT_DISADVANTAGE.allow_stim
    assert SLIGHT_DISADVANTAGE.randomize_counts
    # Same army on our side as the stages around it, so the only thing that
    # changes at the promotion is the enemy count.
    assert SLIGHT_DISADVANTAGE.allies == EVEN_FIGHT.allies == OUTNUMBERED.allies


def test_the_first_stage_is_winnable_with_poor_micro():
    """Stage 1 must be a comfortable numerical advantage.

    Not a subtlety: the original first stage was described as "static targets"
    on the assumption that we could leave the enemy passive. StarCraft II units
    auto-acquire and shoot on their own, so it was a real firefight at 6v4, the
    win rate sat near 6%, and the reward was dominated by death penalties -- the
    exact problem the stage existed to avoid. Numbers, not scripting, are what
    make an early stage easy.
    """
    assert EASY_ADVANTAGE.ally_count >= 2 * EASY_ADVANTAGE.enemy_count


def test_no_scenario_claims_to_script_the_enemy():
    """An enemy-scripting flag would be a lie.

    StarCraft II only accepts orders for units the client owns, so any attempt to
    drive the opposing group is silently discarded by the engine. If someone adds
    such a field again, this fails and points at the reason.
    """
    for s in CURRICULUM:
        assert not hasattr(s, "enemy_scripted"), (
            "enemy units cannot be commanded -- difficulty must come from "
            "composition, not from a scripted opponent"
        )


def test_stim_is_only_available_once_micro_is_worth_it():
    assert EASY_ADVANTAGE.allow_stim is False
    assert MOVING_TARGETS.allow_stim is False
    assert EVEN_FIGHT.allow_stim is True


def test_curriculum_difficulty_increases_monotonically():
    """Enemy-to-ally ratio must never decrease from stage to stage."""
    ratios = [s.enemy_count / s.ally_count for s in CURRICULUM]
    assert ratios == sorted(ratios)


def test_every_scenario_starts_the_groups_out_of_weapon_range():
    """Closing the distance is part of the task; spawning in range would skip it."""
    for s in CURRICULUM:
        assert s.separation > 6.0, f"{s.name} spawns too close"


def test_every_scenario_has_units_on_both_sides():
    for s in CURRICULUM:
        assert s.ally_count > 0, f"{s.name} has no allies"
        assert s.enemy_count > 0, f"{s.name} has no enemies"


def test_episodes_are_short():
    """Short episodes are what make a few million steps affordable on Colab."""
    for s in CURRICULUM:
        assert 0 < s.max_seconds <= 60.0


def test_scenarios_are_registered_by_name():
    assert set(SCENARIOS) == {s.name for s in CURRICULUM}
    assert SCENARIOS["even_fight"] is EVEN_FIGHT


def test_scenarios_are_immutable():
    """Frozen so a training loop cannot mutate the stage it is measuring."""
    with pytest.raises(Exception):
        EVEN_FIGHT.max_seconds = 999.0  # type: ignore[misc]


def test_later_stages_randomise_counts():
    """Fixed layouts invite memorisation instead of generalisable micro."""
    assert EVEN_FIGHT.randomize_counts
    assert OUTNUMBERED.randomize_counts


# --------------------------------------------------------------------------
# curriculum progression
# --------------------------------------------------------------------------


@pytest.fixture()
def curriculum() -> Curriculum:
    return Curriculum(config=CurriculumConfig(promote_win_rate=0.7, window=10,
                                              min_episodes_per_stage=20))


def test_starts_on_the_first_stage(curriculum: Curriculum):
    assert curriculum.current is EASY_ADVANTAGE
    assert curriculum.index == 0


def test_advances_after_sustained_success(curriculum: Curriculum):
    advanced = [curriculum.record(True) for _ in range(20)]
    assert any(advanced)
    assert curriculum.current is MOVING_TARGETS


def test_does_not_advance_on_a_lucky_streak(curriculum: Curriculum):
    """The minimum-episode floor stops a short hot streak from skipping a skill
    the next stage depends on."""
    for _ in range(10):
        assert curriculum.record(True) is False
    assert curriculum.index == 0


def test_does_not_advance_while_losing(curriculum: Curriculum):
    for i in range(60):
        curriculum.record(i % 5 == 0)  # 20% win rate
    assert curriculum.index == 0


def test_progress_resets_on_advancement(curriculum: Curriculum):
    for _ in range(20):
        curriculum.record(True)
    assert curriculum.episodes_in_stage == 0
    assert curriculum.recent_win_rate == 0.0


def test_win_rate_uses_only_the_recent_window(curriculum: Curriculum):
    for _ in range(15):
        curriculum.record(False)
    for _ in range(10):
        curriculum.record(True)
    assert curriculum.recent_win_rate == pytest.approx(1.0)


def test_walks_through_every_stage_and_then_reports_finished(curriculum: Curriculum):
    seen = [curriculum.current.name]
    for _ in range(len(CURRICULUM) - 1):
        for _ in range(20):
            curriculum.record(True)
        seen.append(curriculum.current.name)
    assert seen == [s.name for s in CURRICULUM]

    assert curriculum.index == len(CURRICULUM) - 1
    for _ in range(20):
        curriculum.record(True)
    assert curriculum.finished


def test_does_not_advance_past_the_last_stage(curriculum: Curriculum):
    for _ in range(200):
        curriculum.record(True)
    assert curriculum.index == len(CURRICULUM) - 1
    assert curriculum.current is OUTNUMBERED


def test_state_survives_a_colab_disconnect(curriculum: Curriculum):
    """A resumed run must not restart the curriculum from stage one."""
    for _ in range(25):
        curriculum.record(True)
    for _ in range(7):
        curriculum.record(False)

    restored = Curriculum(config=curriculum.cfg)
    restored.load_state_dict(curriculum.state_dict())

    assert restored.index == curriculum.index
    assert restored.episodes_in_stage == curriculum.episodes_in_stage
    assert restored.recent_win_rate == pytest.approx(curriculum.recent_win_rate)


def test_an_empty_curriculum_is_rejected():
    with pytest.raises(ValueError, match="at least one stage"):
        Curriculum(stages=())


def test_win_rate_of_a_fresh_stage_is_zero_not_undefined(curriculum: Curriculum):
    assert curriculum.recent_win_rate == 0.0


def test_a_single_stage_curriculum_can_finish():
    solo = Curriculum(
        stages=(EVEN_FIGHT,),
        config=CurriculumConfig(promote_win_rate=0.5, window=5, min_episodes_per_stage=5),
    )
    for _ in range(10):
        solo.record(True)
    assert solo.finished
    assert solo.current is EVEN_FIGHT


def test_custom_scenario_composes_from_unit_groups():
    custom = Scenario(
        name="marauder_only",
        allies=(UnitGroup("MARAUDER", 4),),
        enemies=(UnitGroup("ROACH", 4),),
    )
    assert custom.ally_count == 4
    assert custom.is_symmetric


# --------------------------------------------------------------------------
# replay of cleared stages
# --------------------------------------------------------------------------


def _at_stage(index: int, **cfg) -> Curriculum:
    c = Curriculum(config=CurriculumConfig(**cfg))
    c.index = index
    return c


def test_without_replay_every_episode_is_the_current_stage():
    import random

    c = _at_stage(3)
    rng = random.Random(0)
    assert {c.sample(rng)[0] for _ in range(200)} == {3}


def test_replay_draws_only_from_the_stages_just_cleared():
    import random

    c = _at_stage(4, replay_prob=0.5, replay_depth=2)
    rng = random.Random(0)
    drawn = [c.sample(rng) for _ in range(2000)]
    assert {i for i, _ in drawn} == {2, 3, 4}
    assert all(scenario is c.stages[i] for i, scenario in drawn)
    current = sum(1 for i, _ in drawn if i == 4) / len(drawn)
    assert current == pytest.approx(0.5, abs=0.05)


def test_the_first_stage_has_nothing_to_replay():
    import random

    c = _at_stage(0, replay_prob=1.0)
    assert c.sample(random.Random(0)) == (0, c.stages[0])


# --------------------------------------------------------------------------
# small-squad drills
# --------------------------------------------------------------------------


def test_drills_are_small_and_kept_out_of_the_curriculum_and_the_protocol():
    from train.scenarios import DRILLS

    assert DRILLS and not set(DRILLS) & set(SCENARIOS)
    for drill in DRILLS.values():
        assert drill.ally_count <= 5, "the point is that one unit matters"
        assert drill.allow_stim and drill.separation > 6.0
        assert drill not in CURRICULUM


def test_a_stage_list_can_be_built_by_name_with_repeats_as_weights():
    import random

    from train.scenarios import SQUAD_EVEN, stages_by_name

    stages = stages_by_name(["squad_even", "squad_even", "even_fight"])
    assert stages == (SQUAD_EVEN, SQUAD_EVEN, EVEN_FIGHT)

    c = Curriculum(stages, config=CurriculumConfig(replay_prob=2 / 3, replay_depth=2))
    c.index = 2
    rng = random.Random(0)
    names = [c.sample(rng)[1].name for _ in range(3000)]
    assert names.count("squad_even") / len(names) == pytest.approx(2 / 3, abs=0.04)


def test_an_unknown_stage_name_is_an_error():
    from train.scenarios import stages_by_name

    with pytest.raises(ValueError):
        stages_by_name(["even_fight", "no_such_fight"])


# --------------------------------------------------------------------------
# match-ups against the other races
# --------------------------------------------------------------------------


def test_matchups_are_registered_but_stay_out_of_the_curriculum_and_default_protocol():
    from train.evaluate import DEFAULT_SCENARIOS
    from train.scenarios import DRILLS, MATCHUPS, MULTI_UNIT, PROTOSS_ARMIES, UNSEEN_ARMIES, ZERG_ARMIES, all_scenarios

    assert len(MATCHUPS) == 6
    assert not set(MATCHUPS) & (set(SCENARIOS) | set(DRILLS))
    assert not set(MATCHUPS) & set(DEFAULT_SCENARIOS)
    assert set(all_scenarios()) == (
        set(SCENARIOS) | set(DRILLS) | set(MATCHUPS) | set(PROTOSS_ARMIES) | set(ZERG_ARMIES) | set(UNSEEN_ARMIES) | set(MULTI_UNIT)
    )
    for s in MATCHUPS.values():
        assert s not in CURRICULUM


def test_every_matchup_fields_the_same_squad_with_stim():
    """So that a row of the results table is one squad against six armies."""
    from train.scenarios import MATCHUPS

    for s in MATCHUPS.values():
        assert s.allies == EVEN_FIGHT.allies
        assert s.allow_stim and s.randomize_counts
        assert s.separation == EVEN_FIGHT.separation and s.max_seconds == EVEN_FIGHT.max_seconds


def test_matchup_enemies_are_units_the_encoder_knows():
    """An unknown name would be encoded as a worker and cost one supply."""
    from bot.common.unit_types import UnitBucket, classify
    from bot.micro.encoder import _SUPPLY_COST
    from train.scenarios import MATCHUPS

    for s in MATCHUPS.values():
        for g in s.enemies:
            assert classify(g.unit_type) in (UnitBucket.GROUND_LIGHT, UnitBucket.GROUND_ARMORED), g
            assert g.unit_type in _SUPPLY_COST, g


def test_the_melee_matchups_are_the_ones_without_a_ranged_unit():
    from train.scenarios import MATCHUPS, MELEE_MATCHUPS

    melee_units = {"ZERGLING", "BANELING", "ZEALOT"}
    for name, s in MATCHUPS.items():
        all_melee = all(g.unit_type in melee_units for g in s.enemies)
        assert (name in MELEE_MATCHUPS) == all_melee


def test_matchups_can_be_used_as_training_stages():
    from train.scenarios import stages_by_name

    stages = stages_by_name(["vs_zealots", "even_fight", "vs_zealots"])
    assert [s.name for s in stages] == ["vs_zealots", "even_fight", "vs_zealots"]

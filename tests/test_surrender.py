"""Giving up: only when it is over, and only after it has been for a while."""

from bot.macro.surrender import FROM_SECONDS, GG_SECONDS, LASTING_SECONDS, Surrender, hopeless


def test_a_small_army_early_on_or_a_big_one_far_behind_is_not_the_end():
    assert not hopeless(FROM_SECONDS - 1, 20, 0, 60)
    assert not hopeless(900, 150, 10, 100), "an economy that can rebuild"
    assert not hopeless(900, 70, 30, 100), "still an army"
    assert not hopeless(900, 70, 0, 10), "no enemy army known that could end it"


def test_almost_nothing_left_or_overrun_is():
    assert hopeless(900, 30, 20, 0)
    assert hopeless(900, 70, 15, 100)


def test_it_says_gg_only_when_it_lasts_and_leaves_a_moment_later():
    s = Surrender()
    assert s.update(900, 30, 5, 80) is None
    assert s.update(900 + LASTING_SECONDS - 1, 30, 5, 80) is None
    assert s.update(900 + LASTING_SECONDS, 30, 5, 80) == "gg"
    assert s.update(900 + LASTING_SECONDS + 1, 30, 5, 80) is None
    assert s.update(900 + LASTING_SECONDS + GG_SECONDS, 30, 5, 80) == "leave"


def test_a_recovery_starts_the_clock_again():
    s = Surrender()
    s.update(900, 30, 5, 80)
    assert s.update(930, 60, 40, 80) is None
    assert s.update(900 + LASTING_SECONDS, 30, 5, 80) is None

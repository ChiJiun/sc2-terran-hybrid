"""Leaving the area of a spell."""

import math

import pytest

from bot.tactics.dodge import MARGIN, escape

STORM = (10.0, 10.0, 1.5)
BODY = 0.375


def clear(spot, dangers):
    return all(math.dist(spot, d[:2]) >= d[2] + BODY + MARGIN - 1e-6 for d in dangers)


def test_a_unit_that_is_not_in_danger_keeps_its_orders():
    assert escape((10.0, 10.0), BODY, []) is None
    assert escape((14.0, 10.0), BODY, [STORM]) is None


@pytest.mark.parametrize("x", [8.6, 9.5, 10.0, 10.7, 11.4])
@pytest.mark.parametrize("y", [9.0, 10.0, 11.2])
def test_the_way_out_is_clear_and_short(x, y):
    spot = escape((x, y), BODY, [STORM])
    if spot is None:
        assert clear((x, y), [STORM])
        return
    assert clear(spot, [STORM])
    needed = STORM[2] + BODY + MARGIN - math.dist((x, y), STORM[:2])
    assert math.dist(spot, (x, y)) < needed + 1.0


def test_it_does_not_run_from_one_storm_into_the_next():
    storms = [STORM, (12.5, 10.0, 1.5), (10.0, 12.5, 1.5)]
    assert clear(escape((10.8, 10.8), BODY, storms), storms)


def test_with_nowhere_to_go_it_still_moves_outwards():
    carpet = [(10.0 + dx, 10.0 + dy, 2.0) for dx in range(-8, 9, 2) for dy in range(-8, 9, 2)]
    assert escape((10.0, 10.0), BODY, carpet) is not None

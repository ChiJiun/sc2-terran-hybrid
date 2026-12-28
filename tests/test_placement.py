"""Tests for building placement geometry.

The executor asks the game which candidate sites are free; these tests pin the
two properties the candidates themselves must have, which no placement query
checks: production buildings never crowd each other's add-on or lane, and
nothing is proposed in the mineral line.
"""

from __future__ import annotations

import itertools
import math

import pytest

from bot.macro import placement

TOWNHALL = (40.5, 40.5)
RESOURCES = (40.5, 33.5)  # minerals to the south
PRODUCTION = (40.5, 50.5)  # open ground to the north


def test_production_sites_start_at_the_origin_and_move_outwards():
    sites = placement.production_sites(PRODUCTION)
    assert sites[0] == placement.snap_3x3(PRODUCTION)
    dist = [math.dist(s, sites[0]) for s in sites]
    assert dist == sorted(dist)


def test_production_sites_sit_on_the_3x3_grid():
    for x, y in placement.production_sites((40.2, 50.9)):
        assert x % 1 == 0.5 and y % 1 == 0.5


def test_no_two_production_sites_clash():
    """Each site keeps its add-on spot and a lane clear of every other site."""
    sites = placement.production_sites(PRODUCTION)
    assert len(sites) == len(set(sites)) == 25
    for a, b in itertools.combinations(sites, 2):
        assert not placement.footprints_clash(a, b)


def test_a_building_on_its_neighbours_addon_clashes():
    barracks = (40.5, 50.5)
    assert placement.footprints_clash(barracks, (43.5, 50.5)), "sits on the add-on"
    assert placement.footprints_clash(barracks, (40.5, 53.5)), "no lane between rows"
    assert not placement.footprints_clash(barracks, (47.5, 50.5))
    assert not placement.footprints_clash(barracks, (40.5, 55.5))


def test_addon_site_is_right_of_the_building_on_the_2x2_grid():
    x, y = placement.addon_site((40.5, 50.5))
    assert (x, y) == (43.0, 50.0)


def test_mineral_line_is_between_townhall_and_resources():
    assert placement.in_mineral_line((40.5, 36.5), TOWNHALL, RESOURCES)
    assert placement.in_mineral_line((44.5, 35.5), TOWNHALL, RESOURCES)
    assert not placement.in_mineral_line((40.5, 46.5), TOWNHALL, RESOURCES), "opposite side"
    assert not placement.in_mineral_line((55.5, 36.5), TOWNHALL, RESOURCES), "far to the side"
    assert not placement.in_mineral_line((40.5, 25.5), TOWNHALL, RESOURCES), "behind the minerals"


def test_mineral_line_handles_a_base_with_no_resources():
    assert not placement.in_mineral_line((40.5, 36.5), TOWNHALL, TOWNHALL)


def test_depot_sites_avoid_the_mineral_line_and_the_production_side():
    sites = placement.depot_sites(TOWNHALL, RESOURCES, PRODUCTION)
    assert len(sites) >= 12, "enough room for a whole game's Depots"
    assert len(sites) == len(set(sites))
    for p in sites:
        assert not placement.in_mineral_line(p, TOWNHALL, RESOURCES)
        # Not within 60 degrees of straight towards production (north).
        dx, dy = p[0] - TOWNHALL[0], p[1] - TOWNHALL[1]
        assert dy / math.hypot(dx, dy) <= 0.6


def test_depot_sites_sit_on_the_2x2_grid_nearest_ring_first():
    sites = placement.depot_sites(TOWNHALL, RESOURCES, PRODUCTION)
    for x, y in sites:
        assert x == int(x) and y == int(y)
    assert math.dist(sites[0], TOWNHALL) < math.dist(sites[-1], TOWNHALL)


def _ground(*rows):
    """Walkable cells drawn with ``.``, the bottom row being y = 0."""
    cells = {(x, y) for y, row in enumerate(reversed(rows)) for x, c in enumerate(row) if c == "."}
    return lambda x, y: (x, y) in cells


def test_a_building_does_not_close_off_the_corner_its_units_come_out_in():
    # A corner between cliffs, 5 wide, whose only way out is up.
    mouth = ["." * 40] * 30 + ["#" * 10 + "." * 5 + "#" * 25] * 4 + ["#" * 40] * 6
    ground = _ground(*mouth)
    assert placement.makes_pocket((11.5, 10.5), ground), "sits across the mouth"
    assert not placement.makes_pocket((11.5, 16.5), ground), "leaves a lane below it"
    assert not placement.makes_pocket((30.5, 25.5), ground), "open ground"


def test_a_corner_that_was_closed_before_is_no_place_for_a_building_either():
    ground = _ground(*(["." * 40] * 20 + ["#" * 40] + ["#" * 10 + "." * 9 + "#" * 21] * 8 + ["#" * 40] * 11))
    assert placement.makes_pocket((12.5, 15.5), ground)


def test_a_lane_only_marines_fit_through_shuts_in_a_siege_tank():
    def yard(width):
        """A yard between cliffs, closed below: the way out is up, past the building."""
        side = "#" * 10 + "." * width + "#" * (30 - width)
        return _ground(*(["." * 40] * 20 + [side] * 14 + ["#" * 40] * 6))

    # With its add-on the building is 5 wide, so it leaves two cells on each
    # side of a yard of nine, and one on each side of a yard of seven.
    assert not placement.makes_pocket((13.5, 14.5), yard(9), placement.TANK_BODY)
    assert not placement.makes_pocket((12.5, 14.5), yard(7)), "Marines get past"
    assert placement.makes_pocket((12.5, 14.5), yard(7), placement.TANK_BODY), "a Tank does not"


def test_a_bunker_does_not_plug_the_gap_tanks_leave_through():
    # Two yards joined by a gap five wide.
    ground = _ground(*(["." * 40] * 18 + ["#" * 18 + "." * 5 + "#" * 17] * 3 + ["." * 40] * 19))
    tank = placement.TANK_BODY
    assert placement.makes_pocket((20.5, 20.5), ground, tank, addon=False), "one cell left each side"
    assert not placement.makes_pocket((20.5, 20.5), ground, addon=False), "Marines get past"
    assert not placement.makes_pocket((20.5, 27.5), ground, tank, addon=False), "clear of the gap"


def test_nearby_sites_start_at_the_origin_and_sit_on_the_3x3_grid():
    sites = placement.nearby_sites((40.2, 50.9), radius=8)
    assert sites[0] == (40.5, 50.5) and len(sites) == len(set(sites))
    assert all(x % 1 == 0.5 and y % 1 == 0.5 and math.dist((x, y), sites[0]) <= 8 for x, y in sites)


PATHS = [(TOWNHALL, (33.5, 40.5)), (TOWNHALL, (34.5, 36.5)), (TOWNHALL, (40.5, 33.5)), (TOWNHALL, (45.5, 34.5))]


def test_nothing_stands_where_scvs_walk_at_any_base():
    assert placement.blocks_mining((36.5, 40.5), 1.5, PATHS)
    assert placement.blocks_mining((40.5, 36.0), 1.0, PATHS)
    assert not placement.blocks_mining((40.5, 46.5), 1.5, PATHS)
    other = [((90.5, 40.5), (97.5, 40.5))]
    assert placement.blocks_mining((94.5, 40.5), 1.5, PATHS + other), "the second base counts too"


def test_a_turret_covers_the_minerals_without_standing_in_front_of_them():
    near = (40.5, 36.5)
    sites = placement.turret_sites(near, TOWNHALL, PATHS)
    assert sites
    for s in sites:
        assert not placement.blocks_mining(s, 1.0, PATHS)
        assert math.dist(s, near) <= placement.TURRET_COVER


def test_a_spot_in_the_way_of_mining_is_better_than_none():
    """The last search, once the lattice is full: it finds one spot, on the
    path of the SCVs, at the main and nothing at the other base."""
    pytest.importorskip("sc2")
    import asyncio
    from types import SimpleNamespace

    from sc2.ids.unit_typeid import UnitTypeId
    from sc2.position import Point2

    from bot.macro.executor import MacroExecutor

    in_the_way = Point2((36.5, 40.5))
    found = [in_the_way, None]

    async def can_place(building, sites):
        return [False] * len(sites)

    async def find_placement(*args, **kwargs):
        return found.pop(0)

    class Halls(list):
        ready = property(lambda self: self)

    ex = object.__new__(MacroExecutor)
    ex.bot = SimpleNamespace(
        townhalls=Halls([SimpleNamespace(position=Point2((90.0, 90.0)))]), structures=[],
        can_place=can_place, find_placement=find_placement,
        game_info=SimpleNamespace(map_center=Point2((60.0, 60.0))),
    )
    ex._recent_sites = {}
    ex._main_geometry = lambda: (Point2((40.5, 40.5)), (33.5, 40.5), (47.5, 47.5))
    ex._worker_paths = lambda: PATHS
    ex._site_taken = ex._under_fire = lambda p: False
    assert asyncio.run(ex._production_site(UnitTypeId.BARRACKS)) == in_the_way
    assert not found

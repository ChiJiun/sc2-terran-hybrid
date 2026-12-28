"""Enemy workers in our base: one is watched, one that fights is ganged up on."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

HOME = (40.0, 40.0)


class Unit(SimpleNamespace):
    def distance_to(self, other) -> float:
        return math.dist(self.position, getattr(other, "position", other))

    def attack(self, target) -> None:
        self.target = target

    def stop(self) -> None:
        self.target = None


class Units(list):
    def of_type(self, kinds):
        kinds = kinds if isinstance(kinds, (set, frozenset)) else {kinds}
        return Units(u for u in self if u.type_id in kinds)


def game(enemy: str, *, time: float = 60.0):
    # Not at the top: test_architecture needs a process without sc2.
    pytest.importorskip("sc2")
    from sc2.ids.unit_typeid import UnitTypeId
    from sc2.position import Point2

    from bot.macro.executor import MacroExecutor

    scvs = [
        Unit(tag=i, position=Point2((34.0, 36.0 + i)), health=45.0, is_constructing_scv=False, is_gathering=True,
             is_idle=False, is_carrying_resource=False, target=None, radius=0.375,
             order_target=None)
        for i in range(8)
    ]
    foe = Unit(tag=99, type_id=UnitTypeId[enemy], position=Point2((33.0, 36.0)), is_snapshot=False,
               radius=0.375, health=20.0, shield=20.0)
    ex = object.__new__(MacroExecutor)
    ex.bot = SimpleNamespace(
        time=time, workers=scvs, enemy_units=Units([foe]), start_location=HOME,
        townhalls=[Unit(position=HOME)], mineral_field=None,
    )
    ex._followers, ex._visitors, ex._fighters, ex._worker_health, ex._militia = {}, {}, {}, {}, {}
    ex._busy = lambda: set(ex._followers)
    return ex, scvs, foe


def step(ex, seconds: float = 1.0) -> int:
    ex.bot.time += seconds
    ex._follow_visitors()
    return len(ex._followers)


@pytest.mark.parametrize("enemy, watched_by", [("PROBE", 1), ("SCV", 0), ("DRONE", 0)])
def test_a_worker_that_only_looks_around_costs_one_scv_at_most(enemy, watched_by):
    ex, _, _ = game(enemy)
    assert [step(ex) for _ in range(5)][-1] == watched_by


@pytest.mark.parametrize("enemy", ["PROBE", "SCV", "DRONE"])
def test_one_that_hits_an_scv_is_met_by_three_until_it_leaves(enemy):
    ex, scvs, foe = game(enemy)
    step(ex)
    scvs[0].health -= 5.0
    assert step(ex) == 3
    assert sum(s.target is foe for s in scvs) >= 3
    foe.position = (70.0, 40.0)
    assert step(ex) <= 1


def test_a_hurt_scv_is_replaced_before_it_dies():
    ex, scvs, _ = game("PROBE")
    step(ex)
    scvs[0].health -= 5.0
    step(ex)
    hurt = next(s for s in scvs if s.tag in ex._followers)
    hurt.health = 14.0
    assert step(ex) == 3 and hurt.tag not in ex._followers


def test_an_scv_hurt_by_something_else_starts_no_chase():
    ex, scvs, foe = game("SCV")
    step(ex)
    scvs[7].health -= 5.0
    assert scvs[7].distance_to(foe) > 2.0 and step(ex) == 0


def test_scvs_in_reach_of_several_hit_the_weakest():
    ex, scvs, foe = game("PROBE")
    weak = Unit(**{**vars(foe), "tag": 98, "health": 3.0, "shield": 0.0})
    far = Unit(**{**vars(foe), "tag": 97, "health": 1.0, "shield": 0.0, "position": (20.0, 20.0)})
    assert ex._weakest_in_reach(scvs[0], [foe, weak, far]) is weak
    assert ex._weakest_in_reach(scvs[7], [foe, weak, far]) is None

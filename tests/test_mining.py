"""Where SCVs run on their way between minerals and townhall."""

import math
from types import SimpleNamespace

import pytest

from bot.macro.mining import FAR, FIELD_REACH, NEAR, field_edge, run_to, to_hall

HALL, FIELD = (40.0, 40.0), (40.0, 33.0)


def test_only_the_last_stretch_is_run():
    edge = field_edge(FIELD, HALL)
    assert edge == (40.0, 33.0 + FIELD_REACH)
    assert run_to((40.0, edge[1] + 1.5), edge) == edge
    assert run_to((40.0, edge[1] + FAR + 0.1), edge) is None
    assert run_to((40.0, edge[1] + NEAR - 0.1), edge) is None


def test_the_way_back_ends_at_the_edge_of_the_townhall():
    x, y = to_hall((40.0, 35.2), HALL, 2.75, 0.375)
    assert x == 40.0 and math.isclose(y, 40.0 - 3.125)
    assert to_hall((40.0, 33.0), HALL, 2.75, 0.375) is None


def test_a_neighbouring_field_is_not_run_into():
    beside = (41.0, 34.0)
    x, y = field_edge(FIELD, HALL, [FIELD, beside])
    assert x < 40.0 and math.isclose(math.dist((x, y), FIELD), FIELD_REACH)


@pytest.mark.parametrize("cargo, hurried", [("minerals", True), ("vespene", False)])
def test_only_mineral_carriers_are_hurried(cargo, hurried):
    # Not at the top: test_architecture needs a process without sc2.
    pytest.importorskip("sc2")
    from sc2.position import Point2

    from bot.macro.executor import MacroExecutor

    told = []
    scv = SimpleNamespace(
        tag=1, position=Point2((40.0, 35.2)), radius=0.375, orders=["return"], order_target=9,
        is_returning=True, is_gathering=False, is_carrying_minerals=cargo == "minerals",
        move=lambda p: told.append("move"), smart=lambda t, queue: told.append((t.tag, queue)),
    )
    hall = SimpleNamespace(tag=9, position=Point2(HALL), radius=2.75)
    ex = MacroExecutor.__new__(MacroExecutor)
    ex.bot = SimpleNamespace(
        townhalls=SimpleNamespace(ready=[hall]), workers=[scv],
        mineral_field=[SimpleNamespace(tag=5, position=Point2(FIELD))],
    )
    ex.fast_mining, ex._edges, ex._edges_for, ex._busy = True, {}, None, set
    ex.hurry_miners()
    assert told == (["move", (9, True)] if hurried else [])


@pytest.mark.parametrize("scvs, sent", [(16, 3), (12, 2), (9, 0)])
def test_refineries_get_three_scvs_unless_there_are_few(scvs, sent):
    pytest.importorskip("sc2")
    from bot.macro.executor import MacroExecutor

    class Many(list):
        amount = property(len)
        ready = property(lambda self: self)

    went = []
    workers = Many(
        SimpleNamespace(tag=i, order_target=5, is_carrying_resource=False, distance_to=lambda g, i=i: float(i),
                        gather=lambda g, i=i: went.append(i))
        for i in range(scvs)
    )
    refinery = SimpleNamespace(has_vespene=True, surplus_harvesters=-3, assigned_harvesters=0)
    ex = MacroExecutor.__new__(MacroExecutor)
    ex.bot = SimpleNamespace(
        workers=workers, gas_buildings=Many([refinery]), mineral_field=[SimpleNamespace(tag=5)],
    )
    ex._busy = set
    ex.fill_refineries()
    assert went == list(range(sent))


def test_assign_patches_fills_near_patches_to_two_first():
    from collections import Counter
    from bot.macro import mining

    workers = [(i, (float(i % 4), 0.0)) for i in range(12)]
    # 8 patches: tags 0..3 are near (dist 5.0), tags 4..7 are far (dist 7.0)
    patches = [(p, (float(p % 4), 5.0 if p < 4 else 7.0), 5.0 if p < 4 else 7.0) for p in range(8)]
    plan = mining.assign_patches(workers, patches, cap=2)
    assert len(plan) == 12
    counts = Counter(plan.values())
    for p in range(4):
        assert counts[p] == 2
    for p in range(4, 8):
        assert counts[p] == 1


def test_refineries_rebalance_four_and_two_to_three_and_three():
    pytest.importorskip("sc2")
    from sc2.position import Point2
    from bot.macro.executor import MacroExecutor

    class Many(list):
        amount = property(len)
        ready = property(lambda self: self)

        def closer_than(self, radius, pos):
            return Many([m for m in self if m.position.distance_to(pos.position) <= radius])

        def closest_to(self, unit):
            return min(self, key=lambda m: m.position.distance_to(unit.position))

    sent_min, sent_gas = [], []
    p0 = Point2((10.0, 10.0))
    # 4 hurried SCVs on gas1 (tag=101), 2 on gas2 (tag=102), 16 on minerals (tag=5)
    workers = Many()
    for i in range(4):
        workers.append(SimpleNamespace(
            tag=i, position=p0, order_target=p0, orders=[SimpleNamespace(target=p0), SimpleNamespace(target=101)],
            is_carrying_resource=False, is_carrying_vespene=False,
            distance_to=lambda g, i=i: float(i),
            gather=lambda target, i=i: (sent_gas if target.tag in (101, 102) else sent_min).append((i, target.tag)),
        ))
    for i in range(4, 6):
        workers.append(SimpleNamespace(
            tag=i, position=p0, order_target=102, orders=[SimpleNamespace(target=102)],
            is_carrying_resource=False, is_carrying_vespene=False,
            distance_to=lambda g, i=i: float(i),
            gather=lambda target, i=i: (sent_gas if target.tag in (101, 102) else sent_min).append((i, target.tag)),
        ))
    for i in range(6, 22):
        workers.append(SimpleNamespace(
            tag=i, position=p0, order_target=p0, orders=[SimpleNamespace(target=p0), SimpleNamespace(target=5)],
            is_carrying_resource=False, is_carrying_vespene=False,
            distance_to=lambda g, i=i: float(i),
            gather=lambda target, i=i: (sent_gas if target.tag in (101, 102) else sent_min).append((i, target.tag)),
        ))

    gas1 = SimpleNamespace(tag=101, position=p0, has_vespene=True, surplus_harvesters=1, assigned_harvesters=4)
    gas2 = SimpleNamespace(tag=102, position=p0, has_vespene=True, surplus_harvesters=-1, assigned_harvesters=2)
    mineral = SimpleNamespace(tag=5, position=p0)
    ex = MacroExecutor.__new__(MacroExecutor)
    ex.bot = SimpleNamespace(workers=workers, gas_buildings=Many([gas1, gas2]), mineral_field=Many([mineral]))
    ex._busy = set
    ex.fill_refineries()

    # One excess SCV pulled off gas1 (4 -> 3) and one hurried mineral SCV sent to gas2 (2 -> 3)
    assert len(sent_min) == 1 and sent_min[0][1] == 5
    assert len(sent_gas) == 1 and sent_gas[0][1] == 102

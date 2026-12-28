"""Who repairs what."""

from bot.macro.repair import Damaged, assign


def tank(tag=1, x=0.0, missing=0.5, **kw):
    return Damaged(tag, "SIEGETANK", x, 0.0, missing, **kw)


def test_the_nearest_are_sent_and_no_more_than_fit():
    workers = {i: (float(i), 0.0) for i in range(10, 20)}
    assert assign([tank()], workers, {}, limit=8, reach=30) == {10: 1, 11: 1, 12: 1}
    assert len(assign([tank()], workers, {}, limit=2, reach=30)) == 2
    assert assign([tank()], workers, {}, limit=8, reach=5) == {}


def test_a_scratch_is_left_alone_and_a_worker_stays_until_it_is_whole():
    workers = {10: (1.0, 0.0), 11: (50.0, 0.0)}
    assert assign([tank(missing=0.01)], workers, {}, limit=8, reach=99) == {}
    assert assign([tank()], workers, {11: 1}, limit=1, reach=5) == {11: 1}
    assert assign([], workers, {11: 1}, limit=8, reach=99) == {}


def test_nobody_walks_into_a_fight_except_to_a_bunker():
    workers = {i: (float(i), 0.0) for i in range(10, 20)}
    bunker = Damaged(2, "BUNKER", 0.0, 0.0, 0.2, building=True, enemies_near=True)
    out = assign([tank(enemies_near=True), bunker], workers, {}, limit=8, reach=30)
    assert set(out.values()) == {2} and len(out) == 4


def test_a_bunker_under_attack_comes_first():
    bunker = Damaged(2, "BUNKER", 0.0, 0.0, 0.1, building=True, enemies_near=True)
    assert assign([tank(missing=0.9), bunker], {10: (0.0, 0.0)}, {}, limit=8, reach=9) == {10: 2}

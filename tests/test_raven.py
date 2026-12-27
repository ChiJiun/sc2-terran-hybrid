"""What Ravens cast, and when they are built."""

from dataclasses import replace

from bot.macro.build_order import OPENINGS, Intent, MacroPlanner, MacroState
from bot.tactics.raven import Foe, Spell, choose_spell


def marines(n, x=5.0):
    return [Foe(100 + i, "MARINE", x + 0.1 * i, 0.0, 1.0) for i in range(n)]


def test_no_energy_no_spell_and_nothing_out_of_reach():
    tank = Foe(1, "SIEGETANKSIEGED", 5.0, 0.0, 3.0)
    assert choose_spell((0, 0), 74.0, [tank]) is None
    assert choose_spell((0, 0), 100.0, [replace(tank, x=30.0)]) is None


def test_a_big_machine_is_switched_off_before_a_crowd_is_weakened():
    tank = Foe(1, "SIEGETANKSIEGED", 5.0, 0.0, 3.0)
    assert choose_spell((0, 0), 100.0, [tank, *marines(12)]) == Spell("matrix", 1)
    assert choose_spell((0, 0), 100.0, [tank, *marines(12)], taken={1}).name == "missile"


def test_a_few_marines_are_not_worth_a_missile():
    assert choose_spell((0, 0), 100.0, marines(5)) is None
    assert choose_spell((0, 0), 100.0, marines(10)).name == "missile"


def test_the_same_crowd_is_not_weakened_twice():
    crowd = marines(10)
    assert choose_spell((0, 0), 150.0, crowd, hit=[(5.0, 0.0)]) is None
    assert choose_spell((0, 0), 150.0, crowd, hit=[(20.0, 0.0)]).name == "missile"


def state(**kw):
    base = dict(
        minerals=5000, vespene=3000, supply_used=100, supply_cap=150, supply_left=50, workers=50,
        ideal_workers=50, bases=3, barracks=5, factories=1, starports=1, starports_idle=1,
        medivacs=6, game_seconds=500.0,
    )
    return MacroState(**{**base, **kw})


def wants(cfg, s):
    return [getattr(o, "intent", o) for o in MacroPlanner(cfg).plan(s)]


def test_ravens_need_a_tech_lab_and_are_off_by_default():
    cfg = replace(OPENINGS["standard"], max_ravens=1)
    bare = state(starports_bare_idle=1)
    assert Intent.BUILD_STARPORT_TECHLAB in wants(cfg, bare)
    ready = state(starport_techlabs=1, starports_techlab_idle=1)
    assert Intent.TRAIN_RAVEN in wants(cfg, ready)
    assert Intent.TRAIN_RAVEN not in wants(cfg, replace(ready, ravens=1))
    for s in (bare, ready):
        got = wants(OPENINGS["standard"], s)
        assert Intent.BUILD_STARPORT_TECHLAB not in got and Intent.TRAIN_RAVEN not in got

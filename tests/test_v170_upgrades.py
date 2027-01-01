"""Unit tests for v1.7.0 upgrades: safe/rich expand, stealth scout, multi-prong sweep, TvT anti-cloak, loss_share/fog_blindness."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from bot.macro.backfill import backfill_strategy_features
from bot.macro.bases import Site, rank_sites
from bot.macro.build_order import OPENINGS, Intent, MacroPlanner, MacroState
from bot.macro.scouting import Composition
from bot.macro.strategy import FEATURES, Orders, features
from bot.tactics.army import Hunt, Lookout, Sweep
from bot.tactics.drop import stealth_route


def test_rank_sites_prefers_safer_and_gold_expansions():
    # Two nearly equidistant bases: one near enemy (enemy_dist=20), one safe (enemy_dist=90)
    risky = Site(50, 50, path=40.0, patches=8, enemy_dist=20.0, rich=False)
    safe = Site(10, 50, path=42.0, patches=8, enemy_dist=90.0, rich=False)
    gold = Site(15, 55, path=46.0, patches=6, enemy_dist=85.0, rich=True)
    ranked = rank_sites([risky, safe, gold], [], {}, 0.0)
    assert ranked[0] == gold
    assert ranked[1] == safe
    assert ranked[2] == risky


def test_stealth_route_picks_clear_map_edge_away_from_enemy_hazards():
    area = (0.0, 0.0, 100.0, 100.0)
    # Start bottom-left, goal top-right; put enemy hazards along the bottom/right edge
    hazards = [(50.0, 5.0), (95.0, 50.0), (80.0, 10.0)]
    route = stealth_route((10.0, 10.0), (90.0, 90.0), area, hazards=hazards)
    # Must choose the top-left perimeter corner (3, 97), NOT the bottom-right hazard corner (97, 3)
    assert any(p[0] < 10.0 and p[1] > 90.0 for p in route), route
    assert not any(p[0] > 90.0 and p[1] < 10.0 for p in route), route


def test_hunt_prefers_priority_townhall_over_stray_pylon_and_sweep_multi_prongs():
    hunt = Hunt()
    pylon = (10.0, 0.0)
    nexus = (20.0, 0.0)
    chosen = hunt.target((0.0, 0.0), [pylon, nexus], (100.0, 100.0), [(100.0, 100.0)], priority_structures=[nexus])
    assert chosen == nexus

    sweep = Sweep(size=4, lookout=Lookout())
    positions = {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0), 4: (3.0, 0.0)}
    exps = [(100.0, 100.0), (100.0, 10.0), (10.0, 100.0), (50.0, 50.0)]
    secondary = [(90.0, 20.0), (20.0, 90.0)]
    targets = sweep.targets(
        positions, spare=4, enemy_start=(100.0, 100.0), expansions=exps, now=600.0,
        taken=((100.0, 100.0),), extra_targets=secondary,
    )
    assert len(targets) == 4
    assert (90.0, 20.0) in targets.values()
    assert len(set(targets.values())) >= 3


def test_tvt_mech_builds_ebay_and_turrets_and_vikings_against_cloak_and_banshees():
    planner = MacroPlanner(replace(OPENINGS["mech"]))
    # Mech only has 1 Barracks! Previously `s.barracks >= 2` blocked E-Bay forever in TvT Mech.
    s = MacroState(
        game_seconds=360.0, minerals=600, vespene=300, supply_used=60, supply_cap=80, supply_left=20,
        workers=36, ideal_workers=44, bases=2, barracks=1, factories=2, starports=1, starports_idle=1,
        starports_bare_idle=1, cloak_tech_seen=True,
        enemy_composition=Composition(air=4.0, viking_prey=4.0),
    )
    planner.orders = Orders(air="none")
    # Safety floor: live Banshees must still trigger Vikings even if strategy said air="none"
    assert planner.viking_target(s) >= 2
    intents = planner.plan(s)
    assert Intent.BUILD_ENGINEERING_BAY in intents


def test_loss_share_and_fog_blindness_features_and_backfill():
    s = MacroState(
        game_seconds=405.0, minerals=300, vespene=100, supply_used=85, supply_cap=100,
        workers=40, ideal_workers=44, bases=2, army_value_lost=50.0, enemy_army_unseen_seconds=90.0,
    )
    v = features(s, MacroPlanner(), "Protoss", 135.0)
    f_idx = {n: i for i, n in enumerate(FEATURES)}
    assert v[f_idx["loss_share"]] < 0.01  # 50 / ~12,750 mined is tiny!
    assert np.isclose(v[f_idx["fog_blindness"]], 1.0, atol=1e-5)

    old_names = FEATURES[:-2]
    rec = backfill_strategy_features(v[None, :-2].copy(), old_names)
    assert np.isclose(rec[0, f_idx["loss_share"]], v[f_idx["loss_share"]], atol=1e-4)
    assert np.isclose(rec[0, f_idx["fog_blindness"]], 1.0, atol=1e-5)

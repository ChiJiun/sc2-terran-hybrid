"""Tests for opponent strategy archetype inference and unsupervised K-means."""

from __future__ import annotations

import numpy as np

from bot.macro.archetype import (
    ARCHETYPES,
    NUM_ARCHETYPES,
    ScoutSnapshot,
    classify_archetype,
    cluster_probs,
    fit_kmeans,
)


def _top(s: ScoutSnapshot) -> str:
    p = classify_archetype(s)
    assert p.shape == (NUM_ARCHETYPES,)
    assert np.isclose(p.sum(), 1.0, atol=1e-5)
    assert (p >= 0.0).all()
    return ARCHETYPES[int(np.argmax(p))]


def test_proxy_and_rush_classify_as_one_base_allin() -> None:
    assert _top(ScoutSnapshot(game_seconds=140.0, enemy_bases=1, proxies=2, rush_active=True, enemy_army_supply=10.0)) == "ONE_BASE_ALLIN"


def test_fast_expand_classifies_as_economic() -> None:
    assert _top(ScoutSnapshot(game_seconds=260.0, enemy_bases=3, enemy_army_supply=8.0)) == "ECONOMIC"


def test_air_fleet_classifies_as_air_control() -> None:
    assert _top(ScoutSnapshot(game_seconds=450.0, enemy_bases=2, enemy_air_share=0.7, enemy_viking_prey=12.0, enemy_viking_tech=True)) == "AIR_CONTROL"


def test_cloak_harass_classifies_as_tech_harass() -> None:
    assert _top(ScoutSnapshot(game_seconds=280.0, enemy_bases=2, enemy_cloak_tech=True, enemy_air_share=0.3)) == "TECH_HARASS"


def test_heavy_armored_classifies_as_mech_heavy() -> None:
    assert _top(ScoutSnapshot(game_seconds=500.0, enemy_bases=2, enemy_army_supply=45.0, enemy_armored_share=0.8)) == "MECH_HEAVY"


def test_kmeans_clusters_separable_groups() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(loc=-5.0, scale=0.3, size=(30, 4))
    b = rng.normal(loc=+5.0, scale=0.3, size=(30, 4))
    X = np.vstack([a, b])
    c, m, s = fit_kmeans(X, k=2, seed=7)
    pa = cluster_probs(a[0], c, m, s)
    pb = cluster_probs(b[0], c, m, s)
    assert int(np.argmax(pa)) != int(np.argmax(pb))
    assert float(np.max(pa)) > 0.8 and float(np.max(pb)) > 0.8

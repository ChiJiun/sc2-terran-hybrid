"""Opponent strategy archetype inference (rule-anchored + unsupervised centroids).

Pure module (no ``sc2`` import) that maps observable scouting signals into a
6-dimensional probability distribution over common StarCraft II opponent
archetypes:

    0: ECONOMIC        -- fast expansion, low early army
    1: ONE_BASE_ALLIN  -- proxy / 1-base rush / early heavy production
    2: TWO_BASE_TIMING -- 2-base mid-game timing push (bio/tank/gateway/roach)
    3: TECH_HARASS     -- cloak / drop / fast air harass (banshee, oracle, DT, muta)
    4: AIR_CONTROL     -- viking / liberator / carrier / skytoss / broodlord focus
    5: MECH_HEAVY      -- heavy armored / siege / thor / lurker / immortal composition

The classifier combines domain-informed logits with optional unsupervised
K-means centroids fitted offline on historical game trajectories + pro replays
(``train/archetype.py``).  Downstream ONNX layers (``strategy``, ``macro_tools``,
``winrate``) consume the 6 probabilities directly as features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

ARCHETYPES: tuple[str, ...] = (
    "ECONOMIC",
    "ONE_BASE_ALLIN",
    "TWO_BASE_TIMING",
    "TECH_HARASS",
    "AIR_CONTROL",
    "MECH_HEAVY",
)
NUM_ARCHETYPES = len(ARCHETYPES)


@dataclass(frozen=True)
class ScoutSnapshot:
    """Compact observable opponent signals (strictly Fog-of-War legal)."""

    game_seconds: float = 0.0
    enemy_bases: int = 1
    enemy_army_supply: float = 0.0
    enemy_armored_share: float = 0.0
    enemy_air_share: float = 0.0
    enemy_viking_prey: float = 0.0
    enemy_cloak_tech: bool = False
    enemy_viking_tech: bool = False
    rush_active: bool = False
    proxies: int = 0
    enemy_army_delta_60s: float = 0.0


def _softmax(logits: Sequence[float]) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    arr = arr - float(np.max(arr))
    ex = np.exp(arr)
    return ex / float(np.sum(ex))


def classify_archetype(s: ScoutSnapshot) -> np.ndarray:
    """Return a 6-dim float32 probability vector over ``ARCHETYPES``."""
    t = max(0.0, float(s.game_seconds))
    early = max(0.0, 1.0 - t / 360.0)
    mid = 1.0 if 240.0 <= t <= 660.0 else 0.4

    # 0. ECONOMIC: >=2 bases early or >=3 bases mid, low rush pressure
    eco = (
        0.8 * max(0, s.enemy_bases - 1)
        + (0.6 if s.enemy_bases >= 3 else 0.0)
        - (1.8 if s.rush_active else 0.0)
        - 1.2 * min(2, s.proxies)
        - 0.03 * max(0.0, s.enemy_army_supply - 12.0) * early
    )

    # 1. ONE_BASE_ALLIN: proxies, rush alert, or heavy army on <=1 base early
    one_base = (
        (2.4 if s.proxies > 0 else 0.0)
        + (1.8 if s.rush_active else 0.0)
        + (1.2 * early if s.enemy_bases <= 1 and t >= 110.0 else -0.5)
        + 0.06 * max(0.0, s.enemy_army_supply - 6.0) * early
        - 1.0 * max(0, s.enemy_bases - 1)
    )

    # 2. TWO_BASE_TIMING: 2 bases + surging army in mid-game
    two_base = (
        (1.1 * mid if s.enemy_bases == 2 else 0.0)
        + 0.04 * min(40.0, max(0.0, s.enemy_army_delta_60s))
        + (0.6 if 20.0 <= s.enemy_army_supply <= 70.0 and s.enemy_bases == 2 else 0.0)
    )

    # 3. TECH_HARASS: cloak/harass tech or early air harass
    tech_harass = (
        (2.2 if s.enemy_cloak_tech else 0.0)
        + (1.0 if s.enemy_air_share >= 0.25 and t < 480.0 else 0.0)
        - 0.3
    )

    # 4. AIR_CONTROL: high air share, viking prey, or fleet tech
    air_ctrl = (
        2.6 * min(1.0, max(0.0, s.enemy_air_share))
        + 0.14 * min(20.0, max(0.0, s.enemy_viking_prey))
        + (1.4 if s.enemy_viking_tech else 0.0)
        - 0.4
    )

    # 5. MECH_HEAVY: high armored share with substantial army
    mech = (
        2.2 * min(1.0, max(0.0, s.enemy_armored_share))
        + (0.6 if s.enemy_army_supply >= 20.0 and s.enemy_armored_share >= 0.45 else 0.0)
        - 0.4
    )

    return _softmax([eco, one_base, two_base, tech_harass, air_ctrl, mech])


def fit_kmeans(X: np.ndarray, k: int = NUM_ARCHETYPES, *, iters: int = 30, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lightweight dependency-free K-Means++ on standardised feature matrix ``X``.

    Returns ``(centroids, mean, std)`` for unsupervised opponent-state clustering.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) < k:
        raise ValueError(f"need at least {k} rows of 2D features, got {X.shape}")
    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    Z = (X - mean) / std
    rng = np.random.default_rng(seed)

    # K-Means++ init
    n = len(Z)
    chosen = [int(rng.integers(0, n))]
    for _ in range(1, k):
        d2 = np.min(((Z[:, None, :] - Z[chosen][None, :, :]) ** 2).sum(axis=2), axis=1)
        probs = d2 / max(1e-12, float(d2.sum()))
        chosen.append(int(rng.choice(n, p=probs)))
    centroids = Z[chosen].copy()

    for _ in range(iters):
        d2 = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        new_c = centroids.copy()
        for j in range(k):
            mask = labels == j
            if mask.any():
                new_c[j] = Z[mask].mean(axis=0)
        if np.allclose(new_c, centroids, atol=1e-5):
            break
        centroids = new_c

    return centroids.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def cluster_probs(x: np.ndarray, centroids: np.ndarray, mean: np.ndarray, std: np.ndarray, *, temp: float = 2.0) -> np.ndarray:
    """Soft cluster membership probabilities via RBF kernel over standardised ``x``."""
    z = (np.asarray(x, dtype=np.float32) - mean) / std
    d2 = np.sum((centroids - z[None, :]) ** 2, axis=1)
    d = math.sqrt(max(1, centroids.shape[1]))
    logits = -d2 / (max(1e-6, temp) * d)
    return _softmax(logits)

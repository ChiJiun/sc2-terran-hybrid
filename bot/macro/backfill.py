"""Deterministic feature backfill for historical game & pro-replay datasets.

When new derived features (such as ``saturation_ratio``, ``bank_ratio``, or the
6 Opponent Archetype belief probabilities ``arch_*``) are appended to
``bot.macro.strategy.FEATURES``, naive zero-padding leaves historical games and
2019-2024 pro replays with ``0.0`` on those columns — creating a train/test
distribution shift.

Because these derived features are pure functions of raw columns present since
the earliest schema, ``backfill_strategy_features`` reconstructs their exact
values across every historical ``.npz`` file in milliseconds.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from bot.macro.archetype import (
    ARCHETYPES,
    ScoutSnapshot,
    classify_archetype,
    cluster_probs,
)
from bot.macro.strategy import _SCALES, FEATURES


def backfill_strategy_features(
    x: np.ndarray,
    recorded_names: Sequence[str],
    *,
    kmeans_bundle: dict[str, np.ndarray] | None = None,
    blend_unsup: float = 0.35,
) -> np.ndarray:
    """Align/pad ``x`` from ``recorded_names`` to current ``FEATURES`` and backfill derived columns."""
    rec = tuple(str(n) for n in recorded_names)
    n = len(x)
    out = np.zeros((n, len(FEATURES)), dtype=np.float32)
    rec_idx = {name: i for i, name in enumerate(rec)}
    present: set[str] = set()
    for j, fname in enumerate(FEATURES):
        idx = rec_idx.get(fname)
        if idx is not None:
            out[:, j] = x[:, idx]
            present.add(fname)

    if n == 0:
        return out

    f_idx = {name: i for i, name in enumerate(FEATURES)}

    def raw_col(name: str, default: float = 0.0) -> np.ndarray:
        if name not in present:
            return np.full(n, default, dtype=np.float32)
        scale = float(_SCALES.get(name, 1.0))
        return out[:, f_idx[name]] * scale

    # 1. Backfill saturation_ratio & bank_ratio if missing
    if "saturation_ratio" not in present:
        workers = raw_col("workers", 12.0)
        ideal = raw_col("ideal_workers", 0.0)
        bases = np.maximum(1.0, raw_col("bases", 1.0))
        denom = np.where(ideal > 0.5, ideal, bases * 16.0)
        denom = np.maximum(1.0, denom)
        out[:, f_idx["saturation_ratio"]] = np.clip(workers / denom, 0.0, 3.0)

    if "bank_ratio" not in present:
        mins = raw_col("minerals", 0.0)
        gas = raw_col("vespene", 0.0)
        sup = raw_col("supply_used", 12.0)
        out[:, f_idx["bank_ratio"]] = np.clip((mins + gas) / np.maximum(200.0, sup * 25.0), 0.0, 3.0)

    # 2. Backfill neutral signed-offset features if missing (0 delta encodes as 1.5, never 0.0!)
    for neutral_col in ("recent_trade", "worker_delta", "army_delta", "winrate_delta_30s"):
        if neutral_col not in present and neutral_col in f_idx:
            out[:, f_idx[neutral_col]] = 1.5
    if "winrate_ema" not in present and "winrate_ema" in f_idx:
        out[:, f_idx["winrate_ema"]] = 0.5

    # 3. Backfill 6 Opponent Archetype belief probabilities (rule prior + optional unsupervised K-Means)
    arch_cols = [f"arch_{a.lower()}" for a in ARCHETYPES]
    if any(c not in present for c in arch_cols):
        t_sec = raw_col("game_seconds", 0.0)
        ebases = (
            np.round(out[:, f_idx["enemy_bases"]] * 4.0).astype(int)
            if "enemy_bases" in present
            else np.where(out[:, f_idx["reads_economic"]] > 0.5, 2, 1)
        )
        e_arm = out[:, f_idx["enemy_armored"]] * 50.0 if "enemy_armored" in present else np.zeros(n, dtype=np.float32)
        e_air = out[:, f_idx["enemy_air"]] * 50.0 if "enemy_air" in present else np.zeros(n, dtype=np.float32)
        e_oth = out[:, f_idx["enemy_other"]] * 50.0 if "enemy_other" in present else np.zeros(n, dtype=np.float32)
        e_tot = e_arm + e_air + e_oth
        e_known = raw_col("enemy_army_supply_known", 0.0)
        e_sup = np.maximum(e_tot, e_known)
        safe_tot = np.maximum(1e-6, e_tot)
        arm_share = np.where(e_tot > 0.0, e_arm / safe_tot, 0.0)
        air_share = np.where(e_tot > 0.0, e_air / safe_tot, 0.0)
        cloak = raw_col("cloak_tech_seen", 0.0) > 0.5
        vtech = raw_col("enemy_viking_tech", 0.0) > 0.5
        rush = (out[:, f_idx["rush_active"]] > 0.5) | (out[:, f_idx["reads_rush"]] > 0.5)
        prox = np.maximum(
            np.round(raw_col("proxies", 0.0)).astype(int),
            (out[:, f_idx["reads_proxy"]] > 0.5).astype(int),
        )
        adelta = (
            (out[:, f_idx["army_delta"]] - 1.5) * 50.0
            if "army_delta" in present
            else np.zeros(n, dtype=np.float32)
        )

        unsup_X = None
        if kmeans_bundle is not None:
            unsup_X = extract_enemy_manifold_features(out)

        arch_indices = [f_idx[c] for c in arch_cols]
        for i in range(n):
            p_prior = classify_archetype(
                ScoutSnapshot(
                    game_seconds=float(t_sec[i]),
                    enemy_bases=max(1, int(ebases[i])),
                    enemy_army_supply=float(e_sup[i]),
                    enemy_armored_share=float(arm_share[i]),
                    enemy_air_share=float(air_share[i]),
                    enemy_viking_prey=float(e_air[i] * 0.7),
                    enemy_cloak_tech=bool(cloak[i]),
                    enemy_viking_tech=bool(vtech[i]),
                    rush_active=bool(rush[i]),
                    proxies=int(prox[i]),
                    enemy_army_delta_60s=float(adelta[i]),
                )
            )
            if unsup_X is not None and kmeans_bundle is not None:
                p_unsup = cluster_probs(
                    unsup_X[i],
                    kmeans_bundle["centroids"],
                    kmeans_bundle["mean"],
                    kmeans_bundle["std"],
                )
                perm = kmeans_bundle.get("perm")
                if perm is not None:
                    p_unsup = p_unsup[perm]
                p_prior = (1.0 - blend_unsup) * p_prior + blend_unsup * p_unsup
                p_prior = p_prior / max(1e-8, float(p_prior.sum()))
            out[i, arch_indices] = p_prior

    # 4. Backfill non-saturating cumulative trade balance, exchange ratio, and production capacity
    if "net_trade_total" not in present or "trade_efficiency" not in present:
        killed = raw_col("value_killed", 0.0)
        army_lost = raw_col("army_value_lost", 0.0)
        w_delta = (
            (out[:, f_idx["worker_delta"]] - 1.5) * 20.0
            if "worker_delta" in present
            else np.zeros(n, dtype=np.float32)
        )
        eco_lost_est = np.maximum(0.0, -w_delta) * 50.0
        tot_lost = army_lost + eco_lost_est
        if "net_trade_total" not in present and "net_trade_total" in f_idx:
            out[:, f_idx["net_trade_total"]] = np.clip((killed - tot_lost) / 10000.0 + 1.5, 0.0, 3.0)
        if "trade_efficiency" not in present and "trade_efficiency" in f_idx:
            out[:, f_idx["trade_efficiency"]] = np.clip(
                (killed + 500.0) / np.maximum(500.0, tot_lost + 500.0), 0.0, 3.0
            )

    if "production_capacity" not in present and "production_capacity" in f_idx:
        bases = raw_col("bases", 1.0)
        rax = raw_col("barracks", 0.0)
        fac = raw_col("factories", 0.0)
        ports = raw_col("starports", 0.0)
        # Matches MacroPlanner.supply_growth_per_second (~1/12 per base, ~0.095 per Rax w/ addon mix, 1/18 per Factory/Starport)
        sup_rate = bases / 12.0 + rax * 0.095 + fac / 18.0 + ports / 18.0
        out[:, f_idx["production_capacity"]] = np.clip(sup_rate * 2.0, 0.0, 3.0)

    # 5. Backfill rule_tempo_* and rule_route_* teacher advice features
    tempo_cols = ("rule_tempo_standard", "rule_tempo_greedy", "rule_tempo_all_in")
    if any(c in f_idx and c not in present for c in tempo_cols):
        t_sec = raw_col("game_seconds", 0.0)
        bases_r = np.round(raw_col("bases", 1.0))
        in_op = out[:, f_idx["in_opening"]] > 0.5 if "in_opening" in present else np.zeros(n, dtype=bool)
        econ = out[:, f_idx["reads_economic"]] > 0.5 if "reads_economic" in present else np.zeros(n, dtype=bool)
        rush = out[:, f_idx["rush_active"]] > 0.5 if "rush_active" in present else np.zeros(n, dtype=bool)
        is_allin = in_op
        is_greedy = (~is_allin) & econ & (bases_r == 2) & (~rush) & (t_sec < 260.0)
        is_std = (~is_allin) & (~is_greedy)
        out[:, f_idx["rule_tempo_standard"]] = is_std.astype(np.float32)
        out[:, f_idx["rule_tempo_greedy"]] = is_greedy.astype(np.float32)
        out[:, f_idx["rule_tempo_all_in"]] = is_allin.astype(np.float32)

    route_cols = ("rule_route_direct", "rule_route_flank")
    if any(c in f_idx and c not in present for c in route_cols):
        e_known = raw_col("enemy_army_supply_known", 0.0)
        ebases_r = (
            np.round(out[:, f_idx["enemy_bases"]] * 4.0)
            if "enemy_bases" in present
            else np.ones(n, dtype=np.float32)
        )
        is_flank = (e_known >= 20.0) | (ebases_r >= 3.0)
        out[:, f_idx["rule_route_flank"]] = is_flank.astype(np.float32)
        out[:, f_idx["rule_route_direct"]] = (~is_flank).astype(np.float32)

    # 6. Backfill relative economic loss share & Fog-of-War staleness
    if "loss_share" in f_idx and "loss_share" not in present:
        army_lost = raw_col("army_value_lost", 0.0)
        w_delta = (
            (out[:, f_idx["worker_delta"]] - 1.5) * 20.0
            if "worker_delta" in present
            else np.zeros(n, dtype=np.float32)
        )
        tot_lost = army_lost + np.maximum(0.0, -w_delta) * 50.0
        workers = raw_col("workers", 12.0)
        t_sec = raw_col("game_seconds", 0.0)
        est_eco = np.maximum(1500.0, workers * 45.0 * (t_sec / 60.0) + 600.0)
        out[:, f_idx["loss_share"]] = np.clip(tot_lost / est_eco, 0.0, 3.0)

    if "fog_blindness" in f_idx and "fog_blindness" not in present:
        unseen = raw_col("enemy_army_unseen_seconds", 0.0)
        out[:, f_idx["fog_blindness"]] = np.clip(unseen / 90.0, 0.0, 1.0)

    return np.clip(out, 0.0, 3.0)


ENEMY_MANIFOLD_COLS: tuple[str, ...] = (
    "game_seconds",
    "enemy_army_supply_known",
    "enemy_armored",
    "enemy_air",
    "enemy_other",
    "reads_economic",
    "reads_rush",
    "reads_proxy",
    "rush_active",
    "proxies",
    "cloak_tech_seen",
    "enemy_viking_tech",
)


def extract_enemy_manifold_features(x_aligned: np.ndarray) -> np.ndarray:
    """Extract strictly Fog-of-War-legal enemy observation subspace for unsupervised clustering."""
    f_idx = {name: i for i, name in enumerate(FEATURES)}
    cols = [f_idx[c] for c in ENEMY_MANIFOLD_COLS]
    return np.asarray(x_aligned[:, cols], dtype=np.float32)

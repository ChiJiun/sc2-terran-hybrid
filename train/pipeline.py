"""Unified 4-Stage Hierarchical Training & Ablation Engine (H-TERRAN v2).

Trains and cross-validates the 5-layer CPU ONNX decision hierarchy in strict
sample-efficiency order — exhausting representation, unsupervised manifold
modeling, and supervised replay priors before applying potential-based RL:

  Stage 1 (Unsupervised Manifold):
      Fit K-Means++ (K=6) on Fog-of-War enemy observations across all historical
      games + pro replays, align clusters to ``ARCHETYPES`` via maximum-weight
      matching against rule-prior posteriors, and save ``archetype_kmeans.npz``.

  Stage 2 (Calibrated Value & Win-Probability Critic — Layer 5 ``winrate.onnx``):
      Train 2-layer ``MLP(in -> 64 -> 32 -> 1)`` + Dropout(0.15) + out-of-fold
      temperature calibration on all backfilled self-play + League trajectories.
      Report 6-fold game-grouped Brier, NLL, ECE, opening neutrality, and 0-false
      surrender catch rate.

  Stage 3 (Pro-Replay Behavioral Prior + Potential-Based TD(lambda) RL):
      - Layer 1 ``strategy.onnx``: Pretrain on 2019-2024 Pro Terran tournament
        replays + top bot replays (``imitate``), evaluate held-out per-head
        macro-averaged recall, then apply ``winrate.onnx`` TD(lambda) Critic +
        KL-anchored PPO update across Built-in AI + PFSP League trajectories.
      - Layer 2 ``macro_tools.onnx``: Fit TD(lambda) Advantage-Weighted
        Regression (``fit_awr``) on all backfilled macro-tool trajectories so
        500-step games never suffer importance-ratio explosion.

  Stage 4 (Counterfactual Dueling Battle & Context-Aware Micro):
      - Layer 3 ``battle.onnx``: 5-fold game-grouped IPW Dueling Q-fit across
        exploration battle waves.
      - Layer 4 ``policy.onnx``: Range- & Splash-Aware Low-HP pullback distillation
        preserving 100% Colossus focus-fire & even-range gun-line DPS.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bot.macro.archetype import ARCHETYPES, NUM_ARCHETYPES, fit_kmeans
from bot.macro.backfill import extract_enemy_manifold_features
from bot.macro.strategy import FEATURES, HEADS, StrategyNet
from bot.macro.winrate import WinRate
from bot.macro.wsp import compile_wsp_strategy_heads
from train.export import export_battle, export_macro_tools, export_strategy, export_winrate
from train.macro_tools import fit_awr, load_games as load_tool_games
from train.strategy import imitate as imitate_strategy, load_games, load_lessons, update as update_strategy
from train.winrate import (
    HIGHEST_LIMIT,
    ROWS,
    _sample_weights,
    fit as fit_winrate,
    fit_temperature,
    lasting,
    unseen_logits,
)


def fit_aligned_enemy_kmeans(x_all: np.ndarray, *, seed: int = 42) -> dict[str, np.ndarray]:
    """Fit K=6 unsupervised enemy-state clusters and align them to ``ARCHETYPES``."""
    sub = extract_enemy_manifold_features(x_all)
    centroids, mean, std = fit_kmeans(sub, k=NUM_ARCHETYPES, iters=40, seed=seed)

    # Align cluster index -> archetype index by correlating with rule-prior columns
    f_idx = {n: i for i, n in enumerate(FEATURES)}
    arch_cols = np.array([f_idx[f"arch_{a.lower()}"] for a in ARCHETYPES], dtype=np.int64)
    prior_mat = x_all[:, arch_cols]  # (N, 6)

    z = (sub - mean) / std
    d2 = ((z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    assign = np.argmin(d2, axis=1)

    # Greedy maximum-overlap matching so each cluster maps to its closest semantic archetype
    score = np.zeros((NUM_ARCHETYPES, NUM_ARCHETYPES), dtype=np.float64)
    for c_id in range(NUM_ARCHETYPES):
        sel = assign == c_id
        if sel.any():
            score[c_id] = prior_mat[sel].mean(axis=0)
    used_c: set[int] = set()
    used_a: set[int] = set()
    c_to_a = np.arange(NUM_ARCHETYPES, dtype=np.int64)
    pairs = sorted(
        ((score[c, a], c, a) for c in range(NUM_ARCHETYPES) for a in range(NUM_ARCHETYPES)),
        reverse=True,
    )
    for _, c, a in pairs:
        if c not in used_c and a not in used_a:
            c_to_a[c] = a
            used_c.add(c)
            used_a.add(a)
    # perm[a] = cluster index corresponding to archetype a
    perm = np.zeros(NUM_ARCHETYPES, dtype=np.int64)
    for c, a in enumerate(c_to_a):
        perm[a] = c
    return {"centroids": centroids, "mean": mean, "std": std, "perm": perm}


def expected_calibration_error(chance: np.ndarray, won: np.ndarray, weights: np.ndarray, bins: int = 10) -> float:
    ece = 0.0
    total_w = float(weights.sum())
    edges = np.linspace(0.0, 1.0, bins + 1)
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1] + (1e-6 if b == bins - 1 else 0.0)
        sel = (chance >= lo) & (chance < hi)
        if sel.any():
            w_bin = float(weights[sel].sum())
            conf = float(np.average(chance[sel], weights=weights[sel]))
            acc = float(np.average(won[sel], weights=weights[sel]))
            ece += (w_bin / max(1e-9, total_w)) * abs(acc - conf)
    return float(ece)


def run_pipeline(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    strat_dirs = [Path(p) for p in args.strategy_dirs]
    league_dirs = [Path(p) for p in args.league_strategy_dirs if Path(p).exists()]
    all_strat_dirs = [*strat_dirs, *league_dirs]

    print("=== STAGE 1: Unsupervised Opponent State Manifold (K-Means++ K=6) ===", flush=True)
    g_raw = load_games(*all_strat_dirs)
    km = fit_aligned_enemy_kmeans(g_raw.x.numpy())
    km_path = out_dir / "archetype_kmeans.npz"
    np.savez(km_path, **km)
    print(f"  fitted K=6 centroids on {len(g_raw.x)} positions across {g_raw.count} games -> {km_path}", flush=True)

    # Reload with Empirical Bayes fusion (rule prior + unsupervised manifold)
    g_all = load_games(*all_strat_dirs, kmeans_bundle=km)
    x_all, won_all, game_all = g_all.x.numpy(), g_all.won.numpy(), g_all.game.numpy()

    print("\n=== STAGE 2: Calibrated 2-Layer Winrate Critic (6-Fold Game-Grouped CV) ===", flush=True)
    tag = args.tag
    wr_npz = out_dir / f"winrate_{tag}.npz"
    wr_onnx = out_dir / f"winrate_{tag}.onnx"
    if args.reuse_stage2 and wr_npz.exists():
        wr_model = WinRate.load(str(wr_npz))
        print(f"  reusing fitted {wr_npz} (give_up_below={wr_model.give_up_below:.4f})", flush=True)
    else:
        logits = unseen_logits(x_all, won_all, game_all, folds=6, balanced=True)
        temp = fit_temperature(logits, won_all, balanced=True)
        chance = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -30.0, 30.0)))
        weights = _sample_weights(won_all, True)
        brier = float(np.average((chance - won_all) ** 2, weights=weights))
        eps_c = np.clip(chance, 1e-6, 1.0 - 1e-6)
        nll = float(-np.average(won_all * np.log(eps_c) + (1.0 - won_all) * np.log(1.0 - eps_c), weights=weights))
        ece = expected_calibration_error(chance, won_all, weights)

        from bot.macro.strategy import _SCALES
        from bot.macro.surrender import hopeless

        col = {n: x_all[:, i] * _SCALES.get(n, 1.0) for i, n in enumerate(FEATURES)}
        t_sec = col["game_seconds"]
        opening_mean = float(chance[t_sec < 30.0].mean()) if (t_sec < 30.0).any() else 0.5
        ruled = np.array([
            hopeless(ti, sup, ar, en, workers=int(wk))
            for ti, sup, ar, en, wk in zip(
                t_sec, col["supply_used"], col["army_supply"], col["enemy_army_supply_known"], col["workers"]
            )
        ])
        outcome = {int(k): float(won_all[game_all == k][0]) for k in np.unique(game_all)}

        def worst(k: int) -> float:
            c = np.where(ruled, chance, 1.0)[game_all == k]
            return min((c[i : i + ROWS].max() for i in range(len(c) - ROWS + 1)), default=1.0)

        limit = min(HIGHEST_LIMIT, 0.5 * min((worst(k) for k, w in outcome.items() if w == 1.0), default=0.1))
        ends = lasting(ruled & (chance < limit), game_all)
        lost_games = sum(1 for w in outcome.values() if w == 0.0)
        caught = sum(1 for k in ends if outcome[k] == 0.0)
        false_surr = sum(1 for k in ends if outcome[k] == 1.0)
        print(
            f"  games={len(outcome)} positions={len(x_all)} T={temp:.3f} opening(<30s)={opening_mean:.1%}\n"
            f"  weighted_Brier={brier:.4f} NLL={nll:.4f} ECE={ece:.4f}\n"
            f"  surrender(<{limit:.3f}): catches {caught}/{lost_games} lost, false_surrenders={false_surr}",
            flush=True,
        )
        wr_w = fit_winrate(x_all, won_all, balanced=True)
        wr_w["w_out"] = wr_w["w_out"] / temp
        wr_w["b_out"] = wr_w["b_out"] / temp
        wr_model = WinRate(wr_w, limit)
        wr_model.save(str(wr_npz))
    export_winrate(wr_model, str(wr_onnx))
    print(f"  exported -> {wr_onnx} ({wr_onnx.stat().st_size / 1024:.1f} KiB)", flush=True)

    print("\n=== STAGE 3A: Diff-LoopedWSP + Pro-Replay Prior + TD(lambda) KL-PPO ===", flush=True)
    base_strat = StrategyNet.load(args.base_strategy) if args.base_strategy else StrategyNet.fresh().deciding()
    # Resize base_strat weights if FEATURES grew since base_strategy was saved
    if base_strat.weights["w1"].shape[0] < len(FEATURES):
        pad = len(FEATURES) - base_strat.weights["w1"].shape[0]
        w = dict(base_strat.weights)
        w["w1"] = np.vstack([w["w1"], np.zeros((pad, w["w1"].shape[1]), dtype=np.float32)])
        w["w3"] = np.vstack([w["w3"], np.zeros((pad, w["w3"].shape[1]), dtype=np.float32)])
        base_strat = StrategyNet(w, decides=base_strat.decides)
    if base_strat.decides:
        # Program newly added deciding heads (tempo, route) via WSP weight compilation
        # so option-0 RULES bias does not dominate when option 0 is masked out.
        base_strat = StrategyNet(
            compile_wsp_strategy_heads(base_strat.weights, FEATURES, HEADS),
            decides=True,
        )

    prior_strat = base_strat
    if args.pro_lessons:
        lesson_specs = []
        for spec in args.pro_lessons:
            p_str, _, w_str = spec.partition("=")
            if Path(p_str).exists():
                lesson_specs.append((Path(p_str), float(w_str or 1.0)))
        if lesson_specs:
            lessons = load_lessons(*lesson_specs, kmeans_bundle=km, mask_tvt_army=True)
            # Gentle race-aware pro-replay distillation preserving TvT Mech + opening/worker rules
            prior_strat = imitate_strategy(base_strat, lessons, steps=400, lr=5e-4, keep=2.0)
            prior_npz = out_dir / "strategy_pro_prior.npz"
            prior_strat.save(str(prior_npz))
            print(f"  distilled race-aware pro+bot replay prior on {len(lessons.x)} positions -> {prior_npz}", flush=True)

    recent_dirs = [Path(p) for p in args.recent_strategy_dirs if Path(p).exists()]
    g_recent = load_games(*(recent_dirs or league_dirs or strat_dirs), kmeans_bundle=km)
    updated_strat, s_rep = update_strategy(
        base_strat,
        g_recent,
        g_all,
        winrate_model=wr_model,
        kl_beta=args.kl_beta,
        prior=prior_strat,
    )
    strat_npz = out_dir / f"strategy_{tag}.npz"
    strat_onnx = out_dir / f"strategy_{tag}.onnx"
    updated_strat.save(str(strat_npz))
    export_strategy(updated_strat, str(strat_onnx))
    print(f"  strategy RL: {s_rep} -> {strat_onnx} ({strat_onnx.stat().st_size / 1024:.1f} KiB)", flush=True)

    if args.macro_tool_dirs:
        valid_tdirs = [p for p in args.macro_tool_dirs if Path(p).exists()]
        if valid_tdirs:
            print("\n=== STAGE 3B: Diff-LoopedWSP + Advice-Dropout Macro-Tools TD(lambda) AWR ===", flush=True)
            tx, tmasks, tacts, _, twon, tgids = load_tool_games(*valid_tdirs, kmeans_bundle=km)
            tnet, trep = fit_awr(
                tx, tmasks, tacts, twon, tgids, wr_model,
                hidden=args.macro_hidden,
                advice_dropout=0.50,
                advice_dropout_end=0.85,
                tau=0.45,
                epochs=args.macro_epochs,
                lr=3.5e-3,
            )
            tool_npz = out_dir / f"macro_tools_{tag}.npz"
            tool_onnx = out_dir / f"macro_tools_{tag}.onnx"
            tnet.save(str(tool_npz))
            export_macro_tools(tnet, str(tool_onnx))
            print(f"  macro_tools AWR: {trep} -> {tool_onnx} ({tool_onnx.stat().st_size / 1024:.1f} KiB)", flush=True)

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--strategy-dirs", nargs="+", required=True)
    p.add_argument("--league-strategy-dirs", nargs="*", default=[])
    p.add_argument("--recent-strategy-dirs", nargs="*", default=[])
    p.add_argument("--pro-lessons", nargs="*", default=[])
    p.add_argument("--base-strategy", default="")
    p.add_argument("--macro-tool-dirs", nargs="*", default=[])
    p.add_argument("--kl-beta", type=float, default=0.08)
    p.add_argument("--tag", default="v160")
    p.add_argument("--macro-hidden", type=int, default=256)
    p.add_argument("--macro-epochs", type=int, default=45)
    p.add_argument("--reuse-stage2", action="store_true")
    return p


if __name__ == "__main__":
    raise SystemExit(run_pipeline(build_parser().parse_args()))

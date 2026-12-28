"""Round-trip and compatibility tests for ONNX decision layers (strategy, battle, winrate)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bot.macro.strategy import FEATURES as STRAT_FEATURES, SIZES, StrategyNet
from bot.macro.winrate import WinRate
from bot.tactics.battle import FEATURES as BATTLE_FEATURES, OPTIONS, Battle, BattleNet, encode
from train.export import export_battle, export_mlp_onnx, export_strategy, export_winrate


def test_strategy_onnx_matches_numpy_and_supports_decides(tmp_path: Path):
    net = StrategyNet.fresh(seed=7).deciding()
    onnx_path = tmp_path / "strategy.onnx"
    export_strategy(net, onnx_path)

    loaded = StrategyNet.load(str(onnx_path))
    assert loaded.decides is True
    rng = np.random.default_rng(1)
    for _ in range(5):
        x = rng.uniform(0.0, 2.0, size=len(STRAT_FEATURES)).astype(np.float32)
        masks = [np.ones(n, dtype=bool) for n in SIZES]
        for a, b in zip(net.probabilities(x, masks), loaded.probabilities(x, masks)):
            assert np.allclose(a, b, atol=1e-5)


def test_strategy_onnx_forward_compatible_with_fewer_features_and_heads(tmp_path: Path):
    old_features = list(STRAT_FEATURES[:10])
    old_sizes = SIZES[:3]
    out_dim = sum(old_sizes)
    rng = np.random.default_rng(3)
    weights = {
        "w1": rng.normal(scale=0.1, size=(len(old_features), 8)).astype(np.float32),
        "b1": np.zeros(8, dtype=np.float32),
        "w2": rng.normal(scale=0.1, size=(8, out_dim)).astype(np.float32),
        "b2": np.zeros(out_dim, dtype=np.float32),
        "w3": np.zeros((len(old_features), out_dim), dtype=np.float32),
    }
    onnx_path = tmp_path / "old_strategy.onnx"
    export_mlp_onnx(
        weights,
        onnx_path,
        metadata={"features": old_features, "sizes": old_sizes, "decides": False},
    )

    loaded = StrategyNet.load(str(onnx_path))
    x = np.zeros(len(STRAT_FEATURES), dtype=np.float32)
    masks = [np.ones(n, dtype=bool) for n in SIZES]
    probs = loaded.probabilities(x, masks)
    assert len(probs) == len(SIZES)
    for p, n in zip(probs, SIZES):
        assert p.shape == (n,)
        assert np.isclose(p.sum(), 1.0)


def test_battle_onnx_matches_numpy_and_rejects_bad_metadata(tmp_path: Path):
    rng = np.random.default_rng(11)
    net = BattleNet({
        "w1": rng.normal(scale=0.2, size=(len(BATTLE_FEATURES), 16)).astype(np.float32),
        "b1": np.zeros(16, dtype=np.float32),
        "w2": rng.normal(scale=0.2, size=(16, len(OPTIONS))).astype(np.float32),
        "b2": np.zeros(len(OPTIONS), dtype=np.float32),
    })
    onnx_path = tmp_path / "battle.onnx"
    export_battle(net, onnx_path)

    loaded = BattleNet.load(str(onnx_path))
    x = encode(Battle(infantry=20, tanks=4, enemy_ground=15))
    assert np.allclose(net.worth(x), loaded.worth(x), atol=1e-5)

    bad_path = tmp_path / "bad_battle.onnx"
    export_mlp_onnx(
        net.weights,
        bad_path,
        metadata={"features": list(BATTLE_FEATURES), "options": ["wrong"]},
    )
    with pytest.raises(ValueError):
        BattleNet.load(str(bad_path))


def test_winrate_onnx_matches_shipped_npz(tmp_path: Path):
    models_dir = Path(__file__).resolve().parents[1] / "models"
    npz_model = WinRate.load(str(models_dir / "winrate.npz"))
    onnx_path = tmp_path / "winrate.onnx"
    export_winrate(npz_model, onnx_path)

    onnx_model = WinRate.load(str(onnx_path))
    assert onnx_model.give_up_below == pytest.approx(npz_model.give_up_below)
    rng = np.random.default_rng(5)
    for _ in range(5):
        x = rng.uniform(0.0, 2.0, size=len(STRAT_FEATURES)).astype(np.float32)
        assert np.allclose(npz_model.chance(x), onnx_model.chance(x), atol=1e-5)

    shipped_onnx = models_dir / "winrate.onnx"
    if shipped_onnx.exists():
        loaded_shipped = WinRate.load(str(shipped_onnx))
        assert np.allclose(
            npz_model.chance(np.zeros(len(STRAT_FEATURES), dtype=np.float32)),
            loaded_shipped.chance(np.zeros(len(STRAT_FEATURES), dtype=np.float32)),
            atol=1e-5,
        )

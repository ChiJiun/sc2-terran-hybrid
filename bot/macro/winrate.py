"""How likely the game is still to be won, as a model learned it from the
outcome of recorded games (``train/winrate.py``). Pure logic, no ``sc2``."""

from __future__ import annotations

import numpy as np

from bot.macro.strategy import FEATURES, known_features


class WinRate:
    def __init__(
        self,
        weights: dict[str, np.ndarray] | None,
        give_up_below: float,
        *,
        onnx_model=None,
    ):
        self.weights = weights or {}
        self.give_up_below = give_up_below
        self._onnx = onnx_model
        """Chosen in training: in games the model had not seen, none that was
        won was ever this hopeless for as long as giving up takes."""

    @classmethod
    def load(cls, path: str) -> "WinRate":
        if str(path).lower().endswith(".onnx"):
            from bot.onnx_net import OnnxModel

            model_ort = OnnxModel(path)
            features_meta = model_ort.meta("features")
            threshold = model_ort.meta("give_up_below")
            if features_meta is None or threshold is None:
                raise ValueError(f"{path} is missing winrate metadata")
            known_features(features_meta)
            model = cls(None, float(threshold), onnx_model=model_ort)
        else:
            with np.load(path, allow_pickle=False) as data:
                keys = ("w1", "b1", "w2", "b2", "w_out", "b_out") if "w_out" in data else ("w1", "b1", "w2", "b2")
                weights = {k: data[k] for k in keys}
                missing = len(FEATURES) - known_features(data["features"])
                weights["w1"] = np.pad(weights["w1"], ((0, missing), (0, 0)))
                model = cls(weights, float(data["give_up_below"]))
        # A file with weights of the wrong shape must fail here, not in a game.
        if not np.isfinite(float(model.chance(np.zeros(len(FEATURES))))):
            raise ValueError(f"{path} does not give a win rate")
        return model

    def save(self, path: str) -> None:
        np.savez(path, features=np.array(FEATURES), give_up_below=self.give_up_below, **self.weights)

    def chance(self, x: np.ndarray) -> np.ndarray:
        if self._onnx is not None:
            score = self._onnx.run(x)
            return 1.0 / (1.0 + np.exp(-np.clip(score[..., 0], -30.0, 30.0)))
        w = self.weights
        h = np.tanh(x @ w["w1"] + w["b1"])
        if "w_out" in w:
            h = np.tanh(h @ w["w2"] + w["b2"])
            score = h @ w["w_out"] + w["b_out"]
        else:
            score = h @ w["w2"] + w["b2"]
        return 1.0 / (1.0 + np.exp(-np.clip(score[..., 0], -30.0, 30.0)))

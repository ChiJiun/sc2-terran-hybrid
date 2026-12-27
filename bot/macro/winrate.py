"""How likely the game is still to be won, as a model learned it from the
outcome of recorded games (``train/winrate.py``). Pure logic, no ``sc2``."""

from __future__ import annotations

import numpy as np

from bot.macro.strategy import FEATURES


class WinRate:
    def __init__(self, weights: dict[str, np.ndarray], give_up_below: float):
        self.weights = weights
        self.give_up_below = give_up_below
        """Chosen in training: in games the model had not seen, none that was
        won was ever this hopeless for as long as giving up takes."""

    @classmethod
    def load(cls, path: str) -> "WinRate":
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["features"]) != FEATURES:
                raise ValueError(f"{path} was made for other features")
            return cls({k: data[k] for k in ("w1", "b1", "w2", "b2")}, float(data["give_up_below"]))

    def save(self, path: str) -> None:
        np.savez(path, features=np.array(FEATURES), give_up_below=self.give_up_below, **self.weights)

    def chance(self, x: np.ndarray) -> np.ndarray:
        w = self.weights
        score = np.tanh(x @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"]
        return 1.0 / (1.0 + np.exp(-np.clip(score[..., 0], -30.0, 30.0)))

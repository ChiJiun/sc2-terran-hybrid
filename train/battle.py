"""Learn how to take a battle from what battles cost.

    BATTLE_RECORD=games/  python -m evaluation.arena run ...
    python -m train.battle model.npz games/ [more/ ...]

Each choice is scored by the resources we destroyed minus those we lost in the
``HORIZON`` seconds after it. The network predicts that for every option, and
the bot takes the best. Choices are partly random while games are recorded, so
one can compare options that were taken in alike situations. Whole games are
kept out of the fit, and the report says on those what the model's choices
would have gained over the rules' (by inverse propensity: the average outcome
where the recorded choice happens to be the one it would make).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bot.tactics.battle import FEATURES, OPTIONS, RULES, Battle, BattleNet, encode

HORIZON = 30.0
UNIT = 1000.0
CLIP = 5.0
"""One landslide must not outweigh a hundred ordinary battles."""


@dataclass
class Choices:
    x: np.ndarray
    masks: np.ndarray
    choice: np.ndarray
    p: np.ndarray
    gain: np.ndarray
    game: np.ndarray

    def take(self, rows: np.ndarray) -> "Choices":
        return Choices(*(getattr(self, n)[rows] for n in self.__dataclass_fields__))


def gains(t: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Destroyed minus lost in the ``HORIZON`` seconds after each time."""
    balance = scores[:, 1] - scores[:, 2]
    at = lambda when: np.interp(when, scores[:, 0], balance)
    return np.clip((at(t + HORIZON) - at(t)) / UNIT, -CLIP, CLIP)


def load(folders: list[str]) -> Choices:
    parts = []
    for path in sorted(p for f in folders for p in Path(f).rglob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            if "scores" not in d or not len(d["scores"]):
                continue
            known, offered = len(d["features"]), len(d["options"])
            if tuple(d["features"]) != FEATURES[:known] or tuple(d["options"]) != OPTIONS[:offered]:
                raise ValueError(f"{path} was recorded with other features or options")
            n = len(d["t"])
            # Added since: nothing of the kind was seen or could be chosen.
            x = np.hstack([d["x"], np.tile(encode(Battle())[known:], (n, 1))])
            masks = np.hstack([d["masks"], np.zeros((n, len(OPTIONS) - offered), dtype=bool)])
            parts.append((x, masks, d["choice"], d["p"],
                          gains(d["t"], d["scores"]), np.full(n, len(parts))))
    if not parts:
        raise SystemExit("no recorded battles in " + ", ".join(folders))
    return Choices(*(np.concatenate(column) for column in zip(*parts)))


def fit(data: Choices, *, hidden: int = 32, epochs: int = 60, decay: float = 5e-2,
        adv_decay: float = 0.5, margin: float = 0.15, ipw_cap: float = 5.0,
        seed: int = 0) -> BattleNet:
    """Dueling advantage fit Q(x, a) = V(x) + A(x, a) with A(x, RULES) = 0.

    Uses capped inverse-propensity weighting and a conservative margin on
    non-rule actions to prevent off-policy overestimation (winner's curse),
    then folds V + A back into a standard 2-layer BattleNet for ONNX export.
    """
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.Tanh())
    v_head = nn.Linear(hidden, 1)
    a_head = nn.Linear(hidden, len(OPTIONS))
    x = torch.as_tensor(data.x, dtype=torch.float32)
    choice = torch.as_tensor(data.choice, dtype=torch.long)
    gain = torch.as_tensor(data.gain, dtype=torch.float32)
    weights = torch.as_tensor(
        np.minimum(1.0 / np.maximum(data.p, 0.05), ipw_cap), dtype=torch.float32
    )
    weights = weights / weights.mean()
    optim = torch.optim.AdamW([
        {"params": list(enc.parameters()) + list(v_head.parameters()), "weight_decay": decay},
        {"params": a_head.parameters(), "weight_decay": adv_decay},
    ], lr=3e-3)
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(512):
            h = enc(x[rows])
            a = a_head(h)
            a = a - a[:, RULES : RULES + 1]
            q = v_head(h) + a
            told = q.gather(1, choice[rows, None])[:, 0]
            loss = (
                nn.functional.smooth_l1_loss(told, gain[rows], reduction="none") * weights[rows]
            ).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        w1 = enc[0].weight.detach().numpy().T.copy()
        b1 = enc[0].bias.detach().numpy().copy()
        vw, vb = v_head.weight.detach().numpy().T, v_head.bias.detach().numpy()
        aw, ab = a_head.weight.detach().numpy().T, a_head.bias.detach().numpy()
        aw = aw - aw[:, RULES : RULES + 1]
        ab = ab - ab[RULES : RULES + 1]
        ab_m = ab.copy()
        for i in range(len(OPTIONS)):
            if i != RULES:
                ab_m[i] -= margin
        return BattleNet({"w1": w1, "b1": b1, "w2": (vw + aw).copy(), "b2": (vb + ab_m).copy()})


def value(data: Choices, picks: np.ndarray) -> float:
    """Mean gain had ``picks`` been chosen (self-normalised)."""
    weight = (data.choice == picks) / data.p
    return float((weight * data.gain).sum() / max(weight.sum(), 1e-9))


def report(data: Choices, folds: int = 5) -> dict[str, float]:
    """Every game is judged by a model that has not seen it."""
    picks = np.zeros(len(data.x), dtype=int)
    for k in range(folds):
        held = data.game % folds == k
        if held.any() and not held.all():
            worth = fit(data.take(~held)).worth(data.x[held])
            picks[held] = np.where(data.masks[held], worth, -np.inf).argmax(axis=1)
    out = {f"always {name}": value(data, np.where(data.masks[:, i], i, RULES))
           for i, name in enumerate(OPTIONS)}
    out["model"] = value(data, picks)
    out.update({f"model picks {n}": float((picks == i).mean()) for i, n in enumerate(OPTIONS)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("games", nargs="+")
    args = parser.parse_args()
    data = load(args.games)
    print(f"{len(data.x)} choices in {data.game.max() + 1} games")
    for name, number in report(data).items():
        print(f"  {name:22} {number:+.3f}")
    fit(data).save(args.model)


if __name__ == "__main__":
    main()

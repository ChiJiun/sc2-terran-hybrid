"""Learn how likely a position is still to be won, to know when to give up.

    python -m train.winrate winrate.npz games/ [more/ ...]

Reads the games that ``STRATEGY_RECORD`` keeps: the situation every 30 seconds
and who won. Every game is judged by a network that has not seen it, and the
report compares the fixed rule (``bot/macro/surrender``) with giving up only
when the network agrees, as the bot does.
Giving up a game that would have been won is the costly mistake, so the limit
is at most half of the lowest chance that any won game came back from while
the rule called it hopeless. Drawn games do not count: they are ones nobody could finish.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bot.macro.strategy import _SCALES, FEATURES
from bot.macro.surrender import FROM_SECONDS, LASTING_SECONDS, hopeless
from bot.macro.winrate import WinRate
from train.strategy import CHOSEN, load_games

EVERY = 30.0
ROWS = int(LASTING_SECONDS / EVERY) + 1
"""Looks in a row that make ``LASTING_SECONDS``."""
HIGHEST_LIMIT = 0.05


def fit(x: np.ndarray, won: np.ndarray, *, hidden: int = 24, steps: int = 400,
        decay: float = 3e-2, seed: int = 0) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, 1))
    use = torch.tensor([name not in CHOSEN for name in FEATURES], dtype=torch.float32)
    tx, tw = torch.as_tensor(x, dtype=torch.float32) * use, torch.as_tensor(won, dtype=torch.float32)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=decay)
    for _ in range(steps):
        loss = nn.functional.binary_cross_entropy_with_logits(net(tx)[:, 0], tw)
        optim.zero_grad()
        loss.backward()
        optim.step()
    w1 = net[0].weight.detach().numpy().T * use.numpy()[:, None]
    return {"w1": w1, "b1": net[0].bias.detach().numpy(),
            "w2": net[2].weight.detach().numpy().T, "b2": net[2].bias.detach().numpy()}


def unseen_chance(x: np.ndarray, won: np.ndarray, game: np.ndarray, folds: int = 6) -> np.ndarray:
    out = np.zeros(len(x))
    for k in range(folds):
        held = game % folds == k
        out[held] = WinRate(fit(x[~held], won[~held]), 0.0).chance(x[held])
    return out


def lasting(bad: np.ndarray, game: np.ndarray) -> dict[int, int]:
    """Game -> the first row at which ``bad`` has held for long enough."""
    out, run = {}, 0
    for i, b in enumerate(bad):
        run = (run + 1 if i and game[i] == game[i - 1] else 1) if b else 0
        if run >= ROWS:
            out.setdefault(int(game[i]), i)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("games", nargs="+", type=Path)
    args = parser.parse_args()
    g = load_games(*args.games)
    x, won, game = g.x.numpy(), g.won.numpy(), g.game.numpy()
    column = {n: x[:, i] * _SCALES.get(n, 1.0) for i, n in enumerate(FEATURES)}
    t, army, enemy = column["game_seconds"], column["army_supply"], column["enemy_army_supply_known"]
    late = t >= FROM_SECONDS
    ruled = np.array([
        hopeless(ti, sup, ar, en, workers=int(wk))
        for ti, sup, ar, en, wk in zip(t, column["supply_used"], army, enemy, column["workers"])
    ])
    chance = unseen_chance(x, won, game)
    outcome = {int(k): float(won[game == k][0]) for k in np.unique(game)}
    lost = [k for k, w in outcome.items() if w == 0.0]
    print(f"{len(outcome)} games, {len(lost)} lost, {len(x)} positions")
    print(f"mean squared error {np.mean((chance - won) ** 2):.3f}, always the average {np.var(won):.3f}")
    for low, high in ((0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)):
        here = late & (chance >= low) & (chance < high)
        if here.any():
            print(f"  told {low:.0%}-{min(high, 1):.0%}: {here.sum():5} positions, won {won[here].mean():.0%}")

    def worst(k: int) -> float:
        """The lowest chance this game stayed under for ``LASTING_SECONDS``."""
        c = np.where(ruled, chance, 1.0)[game == k]
        return min((c[i:i + ROWS].max() for i in range(len(c) - ROWS + 1)), default=1.0)

    limit = min(HIGHEST_LIMIT, 0.5 * min(worst(k) for k, w in outcome.items() if w == 1.0))
    for name, bad in (("rule", ruled), (f"and below {limit:.3f}", ruled & (chance < limit))):
        ends = lasting(bad, game)
        early = [t[game == k][-1] - t[i] for k, i in ends.items() if outcome[k] == 0.0]
        print(f"{name:20} gives up {len(early)} of {len(lost)} lost games, "
              f"{np.median(early) if early else 0:.0f} s before the end at the median, "
              f"and {sum(outcome[k] == 1.0 for k in ends)} won, {sum(outcome[k] == 0.5 for k in ends)} drawn")
    WinRate(fit(x, won), limit).save(args.model)


if __name__ == "__main__":
    main()

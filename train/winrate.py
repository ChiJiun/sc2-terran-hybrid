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
HIGHEST_LIMIT = 0.065


def _sample_weights(won: np.ndarray, balanced: bool, x: np.ndarray | None = None) -> np.ndarray:
    """Per-row weights; when ``balanced``, wins and losses carry equal total weight
    (and per-race when ``x`` is supplied, so heavy TvT League datasets never bias
    opening win probability to 25% vs Terran and 58% vs Protoss)."""
    if not balanced:
        return np.ones(len(won), dtype=np.float32)
    w = np.ones(len(won), dtype=np.float32)
    if x is not None and x.shape[1] >= len(FEATURES):
        r_cols = [FEATURES.index(f"against_{r}") for r in ("terran", "protoss", "zerg")]
        rule_col = FEATURES.index("rule_stance_hold")
        has_rule = x[:, rule_col] > 0.5
        domains = (has_rule, ~has_rule) if (has_rule.any() and (~has_rule).any()) else (np.ones(len(won), dtype=bool),)
        total = float(len(won))
        active_strata = []
        for dom in domains:
            for rc in r_cols:
                in_cell = dom & (x[:, rc] > 0.5)
                for mask in (in_cell & (won > 0.75), in_cell & (won < 0.25)):
                    cnt = float(mask.sum())
                    if cnt > 0.0:
                        active_strata.append((mask, cnt))
        if active_strata:
            share = total / float(len(active_strata))
            for mask, cnt in active_strata:
                w[mask] = share / cnt
            return w
    wins = won > 0.75
    losses = won < 0.25
    nw, nl = float(wins.sum()), float(losses.sum())
    if nw == 0.0 or nl == 0.0:
        return w
    total = nw + nl
    w[wins] = total / (2.0 * nw)
    w[losses] = total / (2.0 * nl)
    return w


def fit(x: np.ndarray, won: np.ndarray, *, hidden: int = 64, hidden2: int = 32,
        dropout: float = 0.15, steps: int = 500, decay: float = 5e-2,
        balanced: bool = True, seed: int = 0) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], hidden),
        nn.Tanh(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden2),
        nn.Tanh(),
        nn.Dropout(dropout),
        nn.Linear(hidden2, 1),
    )
    use = torch.tensor(
        [name not in CHOSEN and not name.startswith("rule_") for name in FEATURES],
        dtype=torch.float32,
    )
    tx = torch.as_tensor(x, dtype=torch.float32) * use
    tw = torch.as_tensor(won, dtype=torch.float32)
    weights = torch.as_tensor(_sample_weights(won, balanced, x), dtype=torch.float32)

    # Symmetric opening prior: an unplayed 12-worker opening (t=5s) has no advantage
    # yet and should start near 50% across all 3 matchups regardless of dataset drift.
    from bot.macro.build_order import MacroPlanner, MacroState
    from bot.macro.strategy import features as _strat_features
    open_rows = [
        _strat_features(
            MacroState(game_seconds=5.0, minerals=50, supply_used=12, supply_cap=15,
                       supply_left=3, workers=12, ideal_workers=16, bases=1),
            MacroPlanner(), race, 135.0,
        )
        for race in ("Terran", "Protoss", "Zerg")
    ]
    tx_open = torch.as_tensor(np.vstack(open_rows), dtype=torch.float32) * use
    tw_open = torch.full((len(open_rows),), 0.5, dtype=torch.float32)

    optim = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=decay)
    net.train()
    for _ in range(steps):
        raw = nn.functional.binary_cross_entropy_with_logits(net(tx)[:, 0], tw, reduction="none")
        open_loss = nn.functional.binary_cross_entropy_with_logits(net(tx_open)[:, 0], tw_open)
        loss = (raw * weights).mean() + 0.08 * open_loss
        optim.zero_grad()
        loss.backward()
        optim.step()
    w1 = net[0].weight.detach().numpy().T * use.numpy()[:, None]
    return {
        "w1": w1, "b1": net[0].bias.detach().numpy(),
        "w2": net[3].weight.detach().numpy().T, "b2": net[3].bias.detach().numpy(),
        "w_out": net[6].weight.detach().numpy().T, "b_out": net[6].bias.detach().numpy(),
    }


def _logits(w: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.tanh(x @ w["w1"] + w["b1"])
    if "w_out" in w:
        h = np.tanh(h @ w["w2"] + w["b2"])
        return (h @ w["w_out"] + w["b_out"])[..., 0]
    return (h @ w["w2"] + w["b2"])[..., 0]


def fit_temperature(logits: np.ndarray, won: np.ndarray, *, balanced: bool = True) -> float:
    """Scalar temperature T (>0) minimizing held-out NLL so probabilities stay calibrated."""
    t_log = torch.tensor(0.0, requires_grad=True)
    tl = torch.as_tensor(logits, dtype=torch.float32)
    tw = torch.as_tensor(won, dtype=torch.float32)
    weights = torch.as_tensor(_sample_weights(won, balanced), dtype=torch.float32)
    opt = torch.optim.LBFGS([t_log], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(t_log).clamp(0.2, 5.0)
        loss = (nn.functional.binary_cross_entropy_with_logits(tl / temp, tw, reduction="none") * weights).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(t_log).clamp(0.2, 5.0).item())


def unseen_logits(x: np.ndarray, won: np.ndarray, game: np.ndarray, folds: int = 6,
                  *, balanced: bool = True) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.float32)
    for k in range(folds):
        held = game % folds == k
        out[held] = _logits(fit(x[~held], won[~held], balanced=balanced), x[held])
    return out


def unseen_chance(x: np.ndarray, won: np.ndarray, game: np.ndarray, folds: int = 6,
                  *, balanced: bool = True) -> np.ndarray:
    logits = unseen_logits(x, won, game, folds=folds, balanced=balanced)
    temp = fit_temperature(logits, won, balanced=balanced)
    return 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -30.0, 30.0)))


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
    parser.add_argument("--unbalanced", action="store_true", help="keep raw dataset win-rate prior")
    args = parser.parse_args()
    balanced = not args.unbalanced
    g = load_games(*args.games)
    x, won, game = g.x.numpy(), g.won.numpy(), g.game.numpy()
    column = {n: x[:, i] * _SCALES.get(n, 1.0) for i, n in enumerate(FEATURES)}
    t, army, enemy = column["game_seconds"], column["army_supply"], column["enemy_army_supply_known"]
    ruled = np.array([
        hopeless(ti, sup, ar, en, workers=int(wk))
        for ti, sup, ar, en, wk in zip(t, column["supply_used"], army, enemy, column["workers"])
    ])
    logits = unseen_logits(x, won, game, balanced=balanced)
    temp = fit_temperature(logits, won, balanced=balanced)
    chance = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -30.0, 30.0)))
    outcome = {int(k): float(won[game == k][0]) for k in np.unique(game)}
    lost = [k for k, w in outcome.items() if w == 0.0]
    weights = _sample_weights(won, balanced)
    opening = t < 30.0
    print(f"{len(outcome)} games, {len(lost)} lost, {len(x)} positions (balanced={balanced}, T={temp:.3f})")
    if opening.any():
        print(f"opening (<30s) mean predicted win rate: {chance[opening].mean():.1%}")
    print(f"weighted Brier {np.average((chance - won) ** 2, weights=weights):.3f}, "
          f"raw MSE {np.mean((chance - won) ** 2):.3f}")
    for low, high in ((0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)):
        here = (chance >= low) & (chance < high)
        if here.any():
            emp = float(np.average(won[here], weights=weights[here]))
            print(f"  told {low:.0%}-{min(high, 1):.0%}: {here.sum():5} positions, "
                  f"balanced-won {emp:.0%} (raw {won[here].mean():.0%})")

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
    final_w = fit(x, won, balanced=balanced)
    if "w_out" in final_w:
        final_w["w_out"] = final_w["w_out"] / temp
        final_w["b_out"] = final_w["b_out"] / temp
    else:
        final_w["w2"] = final_w["w2"] / temp
        final_w["b2"] = final_w["b2"] / temp
    WinRate(final_w, limit).save(args.model)


if __name__ == "__main__":
    main()

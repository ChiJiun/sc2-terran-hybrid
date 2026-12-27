"""Learn the strategic decisions from the outcome of whole games.

    STRATEGY_MODEL=a.npz STRATEGY_RECORD=games/  python -m evaluation.arena run ...
    python -m train.strategy fresh a.npz
    python -m train.strategy update a.npz b.npz games/

Every decision of a won game is made likelier and every one of a lost game less
likely, measured against what was to be expected in that position: losing to
the hardest opponent says little, losing a won game a lot. A whole game is one
sample, so the steps are small (clipped as in PPO) and the pull back towards
trying things out (``entropy``) keeps the options alive.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bot.macro.strategy import FEATURES, HEADS, SIZES, StrategyNet


@dataclass
class Games:
    x: torch.Tensor
    masks: torch.Tensor
    choice: torch.Tensor
    log_p: torch.Tensor
    won: torch.Tensor
    game: torch.Tensor

    @property
    def count(self) -> int:
        return int(self.game.max()) + 1


def load_games(*folders: Path) -> Games:
    rows: dict[str, list] = {k: [] for k in ("x", "masks", "choice", "log_p", "won", "game")}
    for path in (p for folder in folders for p in sorted(folder.glob("*.npz"))):
        with np.load(path, allow_pickle=False) as d:
            if tuple(d["features"]) != FEATURES:
                raise ValueError(f"{path} was recorded with other features")
            n = len(d["x"])
            for k in ("x", "masks", "choice", "log_p"):
                rows[k].append(d[k])
            rows["won"].append(np.full(n, float(d["won"])))
            rows["game"].append(np.full(n, len(rows["game"])))
    if not rows["x"]:
        raise SystemExit(f"no recorded games in {', '.join(map(str, folders))}")
    joined = {k: np.concatenate(v) for k, v in rows.items()}
    return Games(
        x=torch.tensor(joined["x"], dtype=torch.float32), masks=torch.tensor(joined["masks"]),
        choice=torch.tensor(joined["choice"], dtype=torch.long),
        log_p=torch.tensor(joined["log_p"], dtype=torch.float32),
        won=torch.tensor(joined["won"], dtype=torch.float32), game=torch.tensor(joined["game"]),
    )


class Trainable(nn.Module):
    def __init__(self, net: StrategyNet):
        super().__init__()
        for name, value in net.weights.items():
            self.register_parameter(name, nn.Parameter(torch.tensor(value, dtype=torch.float32)))

    def forward(self, x, masks, choice):
        """Log probability of each row's choices, and the entropy of the heads."""
        logits = torch.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2
        logits = logits.masked_fill(~masks, -1e9)
        log_p, entropy = 0.0, 0.0
        for head, part in enumerate(logits.split(SIZES, dim=1)):
            each = torch.log_softmax(part, dim=1)
            log_p = log_p + each.gather(1, choice[:, head:head + 1]).squeeze(1)
            entropy = entropy - (each.exp() * each.clamp(min=-30)).sum(1)
        return log_p, entropy

    def export(self) -> StrategyNet:
        return StrategyNet({k: v.detach().numpy().copy() for k, v in self.named_parameters()})


def expected_result(g: Games, earlier: Games | None = None, *, folds: int = 5, ridge: float = 10.0) -> torch.Tensor:
    """How likely each position was to be won, from games other than its own:
    judged on itself, a game would always seem to have gone as expected.
    ``earlier`` games, played by older models, help to judge but are not learned from.

    Linear on purpose. There are hundreds of games, not thousands, and what this
    must catch is broad: the opponent, the time, who is ahead."""
    out = torch.zeros(len(g.x))
    folds = min(folds, g.count)
    if folds < 2:
        return out + g.won.mean()
    more_x = earlier.x if earlier else g.x[:0]
    more_won = earlier.won if earlier else g.won[:0]
    for fold in range(folds):
        held = g.game % folds == fold
        seen, won = torch.cat([g.x[~held], more_x]), torch.cat([g.won[~held], more_won])
        centre, mean = seen.mean(0), won.mean()
        x = (seen - centre).double()
        weights = torch.linalg.solve(
            x.T @ x + ridge * torch.eye(x.shape[1], dtype=x.dtype), x.T @ (won - mean).double())
        out[held] = (mean + (g.x[held] - centre) @ weights.float()).clamp(0.0, 1.0)
    return out


def update(net: StrategyNet, g: Games, earlier: Games | None = None, *, lr: float = 3e-3, epochs: int = 20, clip: float = 0.2,
           entropy: float = 0.003, max_kl: float = 0.03) -> tuple[StrategyNet, dict[str, float]]:
    """One improvement step from one batch of games played by ``net``."""
    advantage = g.won - expected_result(g, earlier)
    advantage = advantage / (advantage.std() + 1e-6)
    model = Trainable(net)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    kl = 0.0
    for epoch in range(epochs):
        log_p, spread = model(g.x, g.masks, g.choice)
        kl = float((g.log_p - log_p).detach().mean())
        if kl > max_kl:
            break
        ratio = (log_p - g.log_p).exp()
        gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
        loss = -gain.mean() - entropy * spread.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
    return model.export(), {"games": g.count, "won": float(g.won[g.game.diff(prepend=torch.tensor([-1])) != 0].mean()),
                            "decisions": len(g.x), "epochs": epoch + 1, "kl": kl}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fresh = sub.add_parser("fresh", help="write an untrained model, which plays the rules")
    fresh.add_argument("out")
    step = sub.add_parser("update", help="improve a model from the games it played")
    step.add_argument("model")
    step.add_argument("out")
    step.add_argument("games", type=Path)
    step.add_argument("--earlier", type=Path, nargs="+", default=[], help="games of older models, only to judge positions by")
    args = parser.parse_args()
    if args.command == "fresh":
        StrategyNet.fresh().save(args.out)
        return
    games = load_games(args.games)
    net, report = update(StrategyNet.load(args.model), games, load_games(*args.earlier) if args.earlier else None)
    net.save(args.out)
    print(" ".join(f"{k}={v:.3g}" for k, v in report.items()))
    at = 0
    for head, options in HEADS.items():
        picked = games.choice[:, list(HEADS).index(head)]
        free = games.masks[:, at:at + len(options)].sum(1) > 1
        shares = [f"{o} {float((picked[free] == i).float().mean()):.0%}" for i, o in enumerate(options)] if free.any() else ["-"]
        print(f"{head:8} {', '.join(shares)}")
        at += len(options)


if __name__ == "__main__":
    main()

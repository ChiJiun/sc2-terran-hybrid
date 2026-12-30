"""Learn the strategic decisions from the outcome of whole games.

    STRATEGY_MODEL=a.npz STRATEGY_RECORD=games/  python -m evaluation.arena run ...
    python -m train.strategy fresh a.npz
    python -m train.strategy update a.npz b.npz games/
    python -m train.strategy imitate a.npz b.npz pros.npz bots.npz=3 --test held_out.npz

``imitate`` comes first where there are replays (``train.replays``): it shows the
model what good Terrans did in positions like these. Then it plays and learns
from its own results.

A decision is scored by what became of the chance to win after it (``credit``):
a good attack in a game lost much later still counts as good. The chance is
judged from the outcomes of other games, so the only thing worth points is
winning. There are few games, so the steps are small (clipped as in PPO) and the
pull back towards trying things out (``entropy``) keeps the options alive.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bot.macro.backfill import backfill_strategy_features
from bot.macro.strategy import FEATURES, HEADS, SIZES, StrategyNet, known_features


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


def load_games(*folders: Path, kmeans_bundle: dict | None = None) -> Games:
    rows: dict[str, list] = {k: [] for k in ("x", "masks", "choice", "log_p", "won", "game")}
    seen_paths: set[Path] = set()
    for folder in folders:
        candidates = [folder] if folder.is_file() else sorted(folder.rglob("*.npz"))
        for path in candidates:
            rp = path.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                with np.load(path, allow_pickle=False) as d:
                    if not {"x", "masks", "choice", "log_p", "won", "features"} <= set(d.files):
                        continue
                    known_features(d["features"])
                    n = len(d["x"])
                    if n == 0:
                        continue
                    x = backfill_strategy_features(d["x"], d["features"], kmeans_bundle=kmeans_bundle)
                    masks, choice = d["masks"], d["choice"]
                    for size in SIZES[choice.shape[1]:]:
                        # A head added since: there was only the rules to pick.
                        masks = np.hstack([masks, np.eye(1, size, dtype=bool).repeat(n, 0)])
                        choice = np.hstack([choice, np.zeros((n, 1), dtype=choice.dtype)])
                    for k, v in (("x", x), ("masks", masks), ("choice", choice), ("log_p", d["log_p"])):
                        rows[k].append(v)
                    rows["won"].append(np.full(n, float(d["won"])))
                    rows["game"].append(np.full(n, len(rows["game"])))
            except ValueError:
                continue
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
        self.decides = net.decides
        for name, value in net.weights.items():
            self.register_parameter(name, nn.Parameter(torch.tensor(value, dtype=torch.float32)))

    def logits(self, x, masks):
        logits = torch.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2 + x @ self.w3
        return logits.masked_fill(~masks, -1e9)

    def forward(self, x, masks, choice):
        """Log probability of each row's choice in every head, and the entropy
        of all heads together."""
        log_p, entropy = [], 0.0
        for head, part in enumerate(self.logits(x, masks).split(SIZES, dim=1)):
            each = torch.log_softmax(part, dim=1)
            log_p.append(each.gather(1, choice[:, head:head + 1]).squeeze(1))
            entropy = entropy - (each.exp() * each.clamp(min=-30)).sum(1)
        return torch.stack(log_p, 1), entropy

    def export(self) -> StrategyNet:
        return StrategyNet({k: v.detach().numpy().copy() for k, v in self.named_parameters()}, self.decides)


CHOSEN = ("attacking", "makes_tanks", "makes_mech", "in_opening",
          "winrate_ema", "winrate_delta_30s",
          *(name for name in FEATURES if name.startswith("rule_")))
"""Features a decision sets directly. Were positions judged by them, ordering
an attack would earn points for attacking, whatever came of it."""
TRACE = 0.7
"""How much of the credit for a later change each decision passes back to the
one before it, 30 seconds earlier. At 1 only the final result counts."""


def _situation(x: torch.Tensor) -> torch.Tensor:
    """What a position is judged by: the same army means something else against
    another race or at another time, so each gets weights of its own."""
    seen = x[:, [name not in CHOSEN for name in FEATURES]]
    races = [x[:, [i]] for i, name in enumerate(FEATURES) if name.startswith("against_")]
    minutes = x[:, [FEATURES.index("game_seconds")]].clamp(max=2.0)
    return torch.cat([seen, *(seen * r for r in races), seen * minutes], 1)


def expected_result(g: Games, earlier: Games | None = None, *, folds: int = 5, ridge: float = 100.0) -> torch.Tensor:
    """How likely each position was to be won, from games other than its own:
    judged on itself, a game would always seem to have gone as expected.
    ``earlier`` games, played by older models, help to judge but are not learned from.

    Linear on purpose. There are hundreds of games, not thousands, and what this
    must catch is broad: the opponent, the time, who is ahead. Weights per race
    and time brought its squared error from 0.145 to 0.138 on 378 games."""
    out = torch.zeros(len(g.x))
    folds = min(folds, g.count)
    if folds < 2:
        return out + g.won.mean()
    all_x = _situation(g.x)
    more_x = _situation(earlier.x) if earlier else all_x[:0]
    more_won = earlier.won if earlier else g.won[:0]
    for fold in range(folds):
        held = g.game % folds == fold
        seen, won = torch.cat([all_x[~held], more_x]), torch.cat([g.won[~held], more_won])
        centre, mean = seen.mean(0), won.mean()
        x = (seen - centre).double()
        weights = torch.linalg.solve(
            x.T @ x + ridge * torch.eye(x.shape[1], dtype=x.dtype), x.T @ (won - mean).double())
        out[held] = (mean + (all_x[held] - centre) @ weights.float()).clamp(0.0, 1.0)
    return out


def credit(chance: torch.Tensor, g: Games, trace: float = TRACE) -> torch.Tensor:
    """What each decision did for the chance to win: the change until the next
    one, and a fading share of the changes after that. A game's last decision
    is measured against the result."""
    out = torch.zeros(len(chance))
    carried = 0.0
    for i in range(len(chance) - 1, -1, -1):
        last = i + 1 == len(chance) or g.game[i + 1] != g.game[i]
        after = g.won[i] if last else chance[i + 1]
        carried = float(after - chance[i]) + (0.0 if last else trace * carried)
        out[i] = carried
    return out


def per_head(advantage: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
    """The credit of each decision in every head that had a choice, against the
    average of that head. With one sum for all heads, each was mostly told about
    the luck of the seven others."""
    n = free.sum(0).clamp(min=1)
    out = (advantage[:, None] - (advantage[:, None] * free).sum(0) / n) * free
    return out / ((out ** 2).sum() / free.sum().clamp(min=1)).sqrt().clamp(min=1e-6)


def update(net: StrategyNet, g: Games, earlier: Games | None = None, *, lr: float = 2e-3, epochs: int = 80, clip: float = 0.2,
           entropy: float = 0.003, max_kl: float = 0.03, trace: float = TRACE,
           winrate_model=None, kl_beta: float = 0.08, prior: StrategyNet | None = None) -> tuple[StrategyNet, dict[str, float]]:
    """One improvement step from games played by ``net``, or by models close to
    it: what ``net`` would do more often than they did counts for more.

    When ``winrate_model`` is supplied, uses calibrated ``winrate.onnx`` as the
    TD(lambda) Critic instead of fitting a noisy linear model on a small batch.
    Adds an AlphaStar-style KL anchor toward ``prior`` (or rule-advice prior when
    ``prior`` is None) so heads only deviate when backed by consistent advantage.
    """
    free = torch.stack([m.sum(1) > 1 for m in g.masks.split(SIZES, dim=1)], 1).float()
    if winrate_model is not None:
        chance = torch.tensor(winrate_model.chance(g.x.numpy()), dtype=torch.float32)
    else:
        chance = expected_result(g, earlier)
    advantage = per_head(credit(chance, g, trace), free)
    model = Trainable(net)
    use_prior = prior is not None and kl_beta > 0.0
    prior_Parts_probs = None
    if use_prior:
        prior_model = Trainable(prior)
        with torch.no_grad():
            prior_parts = [torch.log_softmax(p, dim=1) for p in prior_model.logits(g.x, g.masks).split(SIZES, dim=1)]
            prior_probs = [lp.exp() for lp in prior_parts]
            prior_Parts_probs = (prior_parts, prior_probs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    with torch.no_grad():
        start = model(g.x, g.masks, g.choice)[0]
    weight = (start.sum(1) - g.log_p).exp().clamp(max=2.0)
    kl = 0.0
    for epoch in range(epochs):
        logits_all = model.logits(g.x, g.masks)
        log_p_list, spread, kl_prior = [], 0.0, 0.0
        for head, part in enumerate(logits_all.split(SIZES, dim=1)):
            each = torch.log_softmax(part, dim=1)
            log_p_list.append(each.gather(1, g.choice[:, head:head + 1]).squeeze(1))
            spread = spread - (each.exp() * each.clamp(min=-30)).sum(1)
            if prior_Parts_probs is not None:
                p_parts, p_probs = prior_Parts_probs
                kl_prior = kl_prior + (p_probs[head] * (p_parts[head] - each).clamp(-30, 30)).sum(1)
        log_p = torch.stack(log_p_list, 1)
        kl = float((weight * (start - log_p).sum(1)).detach().mean())
        if kl > max_kl:
            break
        ratio = (log_p - start).exp()
        gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).sum(1)
        loss = -(weight * gain).mean() - entropy * spread.mean()
        if prior_Parts_probs is not None:
            loss = loss + kl_beta * kl_prior.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
    return model.export(), {"games": g.count, "won": float(g.won[g.game.diff(prepend=torch.tensor([-1])) != 0].mean()),
                            "decisions": len(g.x), "epochs": epoch + 1, "kl": kl}


@dataclass
class Lessons:
    """Positions from replays and what the player did, -1 where that is open."""

    x: torch.Tensor
    masks: torch.Tensor
    choice: torch.Tensor
    weight: torch.Tensor
    won: torch.Tensor
    game: torch.Tensor


LOSER_WEIGHT = 0.25


def load_lessons(
    *files: tuple[Path, float],
    kmeans_bundle: dict | None = None,
    mask_tvt_army: bool = False,
) -> Lessons:
    """Each file with how much one of its positions counts (backfills older feature schemas).

    When ``mask_tvt_army`` is True, human pro TvT ``army`` labels are left open
    (``-1``) so behavioral cloning transfers TvP/TvZ compositions and all-race
    macro/stance/drop timings without overwriting our bot's stronger TvT Mech
    execution prior.
    """
    rows: dict[str, list] = {k: [] for k in ("x", "masks", "choice", "weight", "won", "game")}
    games = 0
    head_names = list(HEADS)
    tvt_col = FEATURES.index("against_terran")
    army_head = head_names.index("army")
    tempo_head = head_names.index("tempo") if "tempo" in head_names else -1
    route_head = head_names.index("route") if "route" in head_names else -1
    t_col = FEATURES.index("game_seconds")
    b_col = FEATURES.index("bases")
    bp_col = FEATURES.index("bases_pending")
    rax_col = FEATURES.index("barracks")
    fac_col = FEATURES.index("factories")
    atk_col = FEATURES.index("attacking")
    eknown_col = FEATURES.index("enemy_army_supply_known")
    ebases_col = FEATURES.index("enemy_bases")

    for path, weight in files:
        with np.load(path, allow_pickle=False) as d:
            known_features(d["features"])
            n = len(d["x"])
            x = backfill_strategy_features(d["x"], d["features"], kmeans_bundle=kmeans_bundle)
            masks, choice = d["masks"].copy(), d["choice"].copy()
            orig_heads = choice.shape[1]
            for size in SIZES[orig_heads:]:
                masks = np.hstack([masks, np.eye(1, size, dtype=bool).repeat(n, 0)])
                choice = np.hstack([choice, np.full((n, 1), -1, dtype=choice.dtype)])
            if masks.shape[1] != sum(SIZES):
                raise ValueError(f"{path} was made for other options")

            # Derive pro-player tempo (standard / greedy / all_in) and route
            # (direct / flank) labels directly from historical replay trajectories!
            g_arr = d["game"]
            t_sec = x[:, t_col] * 600.0
            b_tot = x[:, b_col] * 4.0 + x[:, bp_col]
            is_calm = (x[:, FEATURES.index("enemy_in_our_base")] < 0.5) & (x[:, FEATURES.index("rush_active")] < 0.5)
            has_rax = (x[:, rax_col] * 8.0) >= 0.9
            if tempo_head >= orig_heads and n > 0:
                t_off = sum(SIZES[:tempo_head])
                active_rows = has_rax & is_calm & (t_sec >= 25.0)
                masks[active_rows, t_off] = False
                masks[active_rows, t_off + 1 : t_off + SIZES[tempo_head]] = True
                # Vectorized per-game tempo classification across replay games
                for gid in np.unique(g_arr):
                    g_sel = g_arr == gid
                    gt = t_sec[g_sel]
                    gb = b_tot[g_sel]
                    fast_3cc = bool(((gt <= 275.0) & (gb >= 2.8)).any())
                    two_base_push = (not fast_3cc) and bool(
                        (
                            (gt >= 320.0)
                            & (gb <= 2.2)
                            & (
                                (x[g_sel, atk_col] > 0.5)
                                | (x[g_sel, rax_col] * 8.0 >= 4.8)
                                | (x[g_sel, fac_col] * 4.0 >= 2.8)
                            )
                        ).any()
                    )
                    if fast_3cc:
                        label = 2  # greedy
                        win_mask = g_sel & active_rows & (t_sec <= 360.0)
                        choice[win_mask, tempo_head] = label
                        rest_mask = g_sel & active_rows & (t_sec > 360.0)
                        choice[rest_mask, tempo_head] = 1  # standard
                    elif two_base_push:
                        label = 3  # all_in
                        win_mask = g_sel & active_rows & (t_sec <= 540.0)
                        choice[win_mask, tempo_head] = label
                    else:
                        choice[g_sel & active_rows, tempo_head] = 1  # standard

            if route_head >= orig_heads and n > 0:
                r_off = sum(SIZES[:route_head])
                r_rows = has_rax & (t_sec >= 60.0)
                masks[r_rows, r_off] = False
                masks[r_rows, r_off + 1 : r_off + SIZES[route_head]] = True
                flank = (x[:, eknown_col] * 100.0 >= 20.0) | (x[:, ebases_col] * 4.0 >= 2.8)
                choice[r_rows & (~flank), route_head] = 1  # direct
                choice[r_rows & flank, route_head] = 2      # flank

            if mask_tvt_army and "pros" in path.name.lower():
                tvt_rows = x[:, tvt_col] > 0.5
                choice[tvt_rows, army_head] = -1
            rows["x"].append(x)
            rows["masks"].append(masks)
            rows["choice"].append(choice)
            rows["won"].append(d["won"])
            rows["weight"].append(np.where(d["won"], weight, weight * LOSER_WEIGHT))
            rows["game"].append(d["game"] + games)
            games += int(d["game"].max()) + 1
    joined = {k: np.concatenate(v) for k, v in rows.items()}
    return Lessons(
        x=torch.tensor(joined["x"]), masks=torch.tensor(joined["masks"]),
        choice=torch.tensor(joined["choice"], dtype=torch.long),
        weight=torch.tensor(joined["weight"], dtype=torch.float32),
        won=torch.tensor(joined["won"]), game=torch.tensor(joined["game"]),
    )


def _rarity(lessons: Lessons) -> list[torch.Tensor]:
    """What an example of each option counts for: more if few did it, by the
    square root. Without it the model would never take a base: at any one
    moment most players do not, and in a real game it plays what is likely."""
    out = []
    for head, size in enumerate(SIZES):
        picked = lessons.choice[:, head]
        n = torch.stack([(lessons.weight * (picked == i)).sum() for i in range(size)])
        w = torch.where(n > 0, (n.sum() / n.clamp(min=1.0)).sqrt(), torch.zeros(size))
        out.append(w / ((w * n).sum() / n.sum()) if n.sum() > 0 else w)
    return out


def imitate(net: StrategyNet, lessons: Lessons, *, steps: int = 1500, batch: int = 4096, lr: float = 2e-3,
            keep: float = 1.0, seed: int = 0) -> StrategyNet:
    """``net`` taught to choose as the players did. On what the replays do not
    say, such as how to open or when SCVs flee, it is held to what it did."""
    model = Trainable(net)
    before = Trainable(net)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rarity = _rarity(lessons)
    pick = torch.Generator().manual_seed(seed)
    starts = torch.nonzero((lessons.choice < 0).all(1) & lessons.masks[:, 1:SIZES[0]].any(1)).squeeze(1)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * (1 - step / steps)
        rows = torch.randint(len(lessons.x), (batch,), generator=pick)
        if len(starts):
            rows = torch.cat([rows, starts[torch.randint(len(starts), (batch // 8,), generator=pick)]])
        x, masks, choice, weight = lessons.x[rows], lessons.masks[rows], lessons.choice[rows], lessons.weight[rows]
        with torch.no_grad():
            was = before.logits(x, masks).split(SIZES, dim=1)
        loss = 0.0
        for head, part in enumerate(model.logits(x, masks).split(SIZES, dim=1)):
            log_p, target = torch.log_softmax(part, dim=1), choice[:, head]
            told = target >= 0
            if told.any():
                w = weight[told] * rarity[head][target[told]]
                loss = loss - (w * log_p[told].gather(1, target[told, None]).squeeze(1)).sum() / w.sum()
            else:
                old = torch.log_softmax(was[head], dim=1)
                loss = loss + keep * (old.exp() * (old - log_p).clamp(-30, 30)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.export()


def agreement(net: StrategyNet, lessons: Lessons) -> dict[str, dict[str, tuple[float, int]]]:
    """How often the model's first choice is what the player did, per head and
    option, and how many examples there were. The mean over the options is the
    fair figure: always answering "army" is right half of the time."""
    with torch.no_grad():
        parts = Trainable(net).logits(lessons.x, lessons.masks).split(SIZES, dim=1)
    out = {}
    for (head, options), part, target in zip(HEADS.items(), parts, lessons.choice.T):
        best = part.argmax(1)
        right = {o: (float((best[target == i] == i).float().mean()), int((target == i).sum()))
                 for i, o in enumerate(options) if (target == i).any()}
        if right:
            out[head] = right
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fresh = sub.add_parser("fresh", help="write an untrained model, which plays the rules")
    fresh.add_argument("out")
    free = sub.add_parser("decide", help="make a model decide itself, with the rules as advice")
    free.add_argument("model")
    free.add_argument("out")
    teach = sub.add_parser("imitate", help="teach a model what players did in replays")
    teach.add_argument("model")
    teach.add_argument("out")
    teach.add_argument("lessons", nargs="+", help="files from train.replays; bots.npz=3 counts three times")
    teach.add_argument("--test", type=Path, help="a file to judge by, not learned from")
    step = sub.add_parser("update", help="improve a model from the games it played")
    step.add_argument("model")
    step.add_argument("out")
    step.add_argument("games", type=Path, nargs="+", help="games of this model, or of ones close to it")
    step.add_argument("--earlier", type=Path, nargs="+", default=[], help="games of older models, only to judge positions by")
    step.add_argument("--winrate-critic", "--winrate", dest="winrate_critic", type=str, default="", help="calibrated winrate.onnx for TD(lambda) Critic")
    step.add_argument("--kl-beta", type=float, default=0.08, help="AlphaStar KL anchor weight to prior")
    step.add_argument("--prior", type=str, default="", help="optional supervised/previous StrategyNet prior for KL anchor")
    args = parser.parse_args()
    if args.command == "fresh":
        StrategyNet.fresh().save(args.out)
        return
    if args.command == "decide":
        StrategyNet.load(args.model).deciding().save(args.out)
        return
    if args.command == "imitate":
        before = StrategyNet.load(args.model)
        files = [(Path(name), float(weight or 1)) for name, _, weight in (f.partition("=") for f in args.lessons)]
        after = imitate(before, load_lessons(*files))
        after.save(args.out)
        if args.test:
            test = load_lessons((args.test, 1.0))
            for name, net in (("before", before), ("after", after)):
                for head, right in agreement(net, test).items():
                    mean = sum(r for r, _ in right.values()) / len(right)
                    print(f"{name:6} {head:7} {mean:.0%} | " + ", ".join(f"{o} {r:.0%} of {n}" for o, (r, n) in right.items()))
        return
    games = load_games(*args.games)
    critic = None
    if args.winrate_critic:
        from bot.macro.winrate import WinRate
        critic = WinRate.load(args.winrate_critic)
    prior_net = (
        StrategyNet.load(args.prior)
        if args.prior
        else (
            (StrategyNet.fresh().deciding() if StrategyNet.load(args.model).decides else StrategyNet.fresh())
            if args.kl_beta > 0.0
            else None
        )
    )
    net, report = update(
        StrategyNet.load(args.model), games,
        load_games(*args.earlier) if args.earlier else None,
        winrate_model=critic, kl_beta=args.kl_beta, prior=prior_net,
    )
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

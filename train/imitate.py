#!/usr/bin/env python3
"""Teach a policy a rule by imitation, as a starting point for PPO.

Why this exists
---------------
Against melee units the squad does far better stepping back while it reloads
than standing still (``train/evaluate.py``'s ``kite`` reference against
``attack``). PPO is badly placed to find that from the attack-move prior, which
it barely moved away from in a million steps of earlier runs: a lone unit that
tries a step back gives up a shot, gains nothing unless it keeps doing it for
the whole fight, and shares the reward with nine units that did not. Rather
than wait for exploration to stumble on it, the rule is shown to the network
directly and PPO is left to adjust it.

Two steps, both on the same unchanged observation and action interface:

``collect``
    Plays scenarios in the game and records, for every unit at every decision,
    its observation, its action mask and what the teacher would do. Who actually
    *acts* is mixed -- the teacher in some episodes, the policy being taught
    (sampling) in the others -- so the data covers the states the student gets
    itself into, not only the ones a perfect teacher visits (DAgger).

``fit``
    Trains a checkpoint's actor to the recorded labels with cross-entropy and
    writes a new checkpoint. The critic and everything else are carried over.

Usage::

    python -m train.imitate collect --student ckpt.pt --stages a,b,c \
        --samples 200000 --out data0.npz
    python -m train.imitate fit --init ckpt.pt --data data0.npz --out bc.pt
    python -m train.imitate fit --init bc.pt --data data0.npz --radius 4 --out bc4.pt

``--radius`` recomputes the labels from the recorded observations, so another
kite radius can be tried without playing the data again (see ``relabel``).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

DEFAULT_RADIUS = 2.5


# ----------------------------------------------------------------------
# pure helpers (tested offline)
# ----------------------------------------------------------------------


def class_weights(labels: np.ndarray, num_classes: int, *, cap: float = 20.0) -> np.ndarray:
    """Inverse-frequency weight per class, mean 1 over the samples, capped.

    The step back is a few percent of the labels and attacking is most of them,
    so an unweighted fit reaches high accuracy by never stepping back at all.
    """
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float64)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    weights = np.minimum(weights, cap)
    mean = float((weights * counts).sum() / max(1.0, counts.sum()))
    return (weights / mean if mean > 0 else weights).astype(np.float32)


def agreement(pred: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    """Overall and per-class share of labels the prediction matches."""
    out: dict = {"all": float((pred == labels).mean()) if len(labels) else 0.0}
    for c in range(num_classes):
        sel = labels == c
        if sel.any():
            out[c] = float((pred[sel] == c).mean())
    return out


def merge_datasets(paths) -> dict:
    parts = [np.load(str(Path(p).expanduser())) for p in paths]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "mask", "label")}


def relabel(data: dict, radius: float, *, low_hp: float = 0.0, pullback_radius: float = 6.5) -> np.ndarray:
    """The teacher's labels for recorded rows, recomputed from the observations.

    Everything the kite rule reads is in the observation -- the unit's own
    cooldown and the offset to its nearest enemy -- so a different radius can be
    tried on data that was recorded with another one, without playing it again.
    When ``low_hp > 0``, units below that HP ratio also step back while on
    cooldown against any enemy within ``pullback_radius`` (or aiming at them),
    teaching hurt bio to pull behind the healthy frontline.
    """
    from bot.micro.actions import MicroAction
    from bot.micro.encoder import ENEMY_SLICE, VISION_RADIUS
    from bot.micro.actions import compass as _compass

    obs, mask = data["obs"], data["mask"]
    e = ENEMY_SLICE.start
    dx, dy = obs[:, e].astype(np.float64), obs[:, e + 1].astype(np.float64)
    present = obs[:, e + 3 : e + 7].sum(axis=1) > 0.0
    dist = np.hypot(dx, dy) * VISION_RADIUS
    close = present & (dist <= radius)
    back = close & (obs[:, 1] > 0.0)
    if low_hp > 0.0:
        aimed_at = obs[:, e + 7] > 0.5
        hurt_pull = present & (obs[:, 0] < low_hp) & (obs[:, 1] > 0.0) & ((dist <= pullback_radius) | aimed_at)
        back = back | hurt_pull
    labels = np.full(len(obs), int(MicroAction.ATTACK_NEAREST), dtype=np.int64)
    for i in np.flatnonzero(back):
        labels[i] = _compass(-dx[i], -dy[i])
    labels[mask[:, int(MicroAction.STIM)]] = int(MicroAction.STIM)
    return labels


def overlay_low_hp(
    data: dict,
    low_hp: float,
    *,
    pullback_radius: float = 6.5,
    range_splash_aware: bool = True,
) -> np.ndarray:
    """Keep existing labels (e.g. KeepRange + ATTACK_BEST) and only override
    wounded units on weapon cooldown to step away from the nearest enemy.

    When ``range_splash_aware`` is True (default), pullback is gated on two
    game-theoretic invariants read directly from ``TACTIC_SLICE``:
      1. No splash attacker threatens the unit (``enemy_splash == 0`` and
         global ``splash_alert == 0``), so we never give up DPS against Colossi
         or Siege Tanks while still eating splash damage.
      2. Nearest enemy has strictly shorter reach than our unit
         (``enemy_reach < own_reach - 1e-3``, e.g. Zerglings, Zealots, Roaches),
         so stepping behind full-HP teammates breaks enemy range without losing
         even-range gun-line trades.
    """
    from bot.micro.actions import MicroAction, compass as _compass
    from bot.micro.encoder import (
        ENEMY_SLICE,
        NUM_ENEMY_SLOTS,
        TACTIC_ENEMY_DIMS,
        TACTIC_SLICE,
        VISION_RADIUS,
    )

    obs, mask = data["obs"], data["mask"]
    labels = data["label"].astype(np.int64).copy()
    e = ENEMY_SLICE.start
    dx, dy = obs[:, e].astype(np.float64), obs[:, e + 1].astype(np.float64)
    present = obs[:, e + 3 : e + 7].sum(axis=1) > 0.0
    dist = np.hypot(dx, dy) * VISION_RADIUS
    aimed_at = obs[:, e + 7] > 0.5
    hurt_pull = (
        present & (obs[:, 0] < low_hp) & (obs[:, 1] > 0.0)
        & ((dist <= pullback_radius) | aimed_at)
        & (~mask[:, int(MicroAction.STIM)])
    )
    if range_splash_aware and obs.shape[1] > TACTIC_SLICE.start + 1 + NUM_ENEMY_SLOTS * TACTIC_ENEMY_DIMS + 2:
        t0 = TACTIC_SLICE.start
        own_r = obs[:, t0]
        foe_r = obs[:, t0 + 1]
        foe_splash = obs[:, t0 + 2] > 0.5
        splash_alert = obs[:, t0 + 1 + NUM_ENEMY_SLOTS * TACTIC_ENEMY_DIMS + 2] > 0.5
        shorter_non_splash = (foe_r < own_r - 1e-3) & (~foe_splash) & (~splash_alert)
        hurt_pull = hurt_pull & shorter_non_splash
    for i in np.flatnonzero(hurt_pull):
        labels[i] = _compass(-dx[i], -dy[i])
    return labels


def fit_actor(
    actor,
    data: dict,
    *,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_cap: float = 20.0,
    seed: int = 0,
    log=print,
) -> dict:
    """Cross-entropy fit of ``actor`` to ``data``; returns the final agreement."""
    import torch

    from bot.micro.actions import ACTION_DIM

    torch.manual_seed(seed)
    obs = torch.as_tensor(data["obs"], dtype=torch.float32)
    mask = torch.as_tensor(data["mask"], dtype=torch.bool)
    label = torch.as_tensor(data["label"], dtype=torch.int64)
    weight = torch.as_tensor(class_weights(data["label"], ACTION_DIM, cap=weight_cap))
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    n = obs.shape[0]
    agree: dict = {"all": 0.0}
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            loss = torch.nn.functional.cross_entropy(actor(obs[idx], mask[idx]), label[idx], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        if epoch % 5 == 4 or epoch == epochs - 1:
            with torch.no_grad():
                pred = actor(obs, mask).argmax(dim=-1).numpy()
            agree = agreement(pred, data["label"], ACTION_DIM)
            log(f"epoch {epoch + 1:3d} loss {total / n:.4f} agreement {agree['all']:.4f}")
    return agree


# ----------------------------------------------------------------------
# collecting (needs the game)
# ----------------------------------------------------------------------


def collect(
    student,
    stage_names,
    *,
    samples: int,
    teacher=None,
    teacher_share: float = 0.5,
    radius: float = DEFAULT_RADIUS,
    stim_prob: float = 0.8,
    attack_prob: float = 0.9,
    seed: int = 0,
    decision_frames: int = 8,
    map_name: str = "Flat64",
    progress=print,
) -> dict:
    from sc2 import maps
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    from train.env import ScenarioBot
    from train.episode import sample_episode
    from train.evaluate import kite_actions
    from train.scenarios import stages_by_name

    stages = stages_by_name(stage_names)
    rng = random.Random(seed)
    store: dict = {"obs": [], "mask": [], "label": []}
    state = {"rows": 0, "episodes": 0, "wins": 0}

    class CollectBot(ScenarioBot):
        def next_episode(self):
            if state["rows"] >= samples:
                return None
            self._teacher_acts = student is None or rng.random() < teacher_share
            return sample_episode(
                rng.choice(stages), rng, stim_prob=stim_prob, attack_prob=attack_prob
            )

        def decide(self, obs, masks, allies, enemies):
            if teacher is not None:
                label = [int(a) for a in teacher.act(obs, masks, allies, enemies, self._spec)]
            else:
                label = kite_actions(allies, enemies, masks, radius=radius)
            store["obs"].append(obs)
            store["mask"].append(masks)
            store["label"].append(np.asarray(label, dtype=np.int64))
            state["rows"] += len(label)
            if self._teacher_acts:
                return label
            return student.select_actions(obs, masks)[0].tolist()

        def on_episode_end(self, result):
            state["episodes"] += 1
            state["wins"] += int(result.won)
            if state["episodes"] % 100 == 0:
                progress(
                    f"  {state['episodes']} episodes, {state['rows']} rows, "
                    f"{state['wins'] / state['episodes']:.0%} won"
                )

    games = 0
    while state["rows"] < samples:
        games += 1
        before = state["rows"]
        run_game(
            maps.get(map_name),
            [Bot(Race.Terran, CollectBot(decision_frames=decision_frames)), Computer(Race.Terran, Difficulty.VeryEasy)],
            realtime=False,
            random_seed=seed + games,
        )
        if state["rows"] == before:
            raise RuntimeError("a game ended without recording anything")
    return {k: np.concatenate(v) for k, v in store.items()}


# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="record observations and teacher labels in the game")
    c.add_argument("--student", default=None, help="checkpoint that acts in the non-teacher episodes")
    c.add_argument("--stages", required=True, help="comma-separated scenario names, drawn uniformly")
    c.add_argument("--samples", type=int, default=200_000, help="unit-decisions to record")
    c.add_argument(
        "--teacher", default=None,
        help="policy to imitate instead of the kite rule, spelled as for train.evaluate, "
        "e.g. sharp:onnx:models/policy.onnx",
    )
    c.add_argument("--teacher-share", type=float, default=0.5)
    c.add_argument("--radius", type=float, default=DEFAULT_RADIUS)
    c.add_argument("--stim-prob", type=float, default=0.8)
    c.add_argument("--attack-prob", type=float, default=0.9)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--decision-frames", type=int, default=8)
    c.add_argument("--out", required=True)

    f = sub.add_parser("fit", help="fit a checkpoint's actor to recorded labels")
    f.add_argument("--init", required=True, help="checkpoint to start from")
    f.add_argument("--data", nargs="+", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument(
        "--weight-cap", type=float, default=20.0,
        help="ceiling on a rare label's weight; lower it once the rare labels are learned",
    )
    f.add_argument(
        "--radius", type=float, default=None,
        help="recompute the labels from the observations with this kite radius",
    )
    f.add_argument(
        "--low-hp", type=float, default=0.0,
        help="if > 0, also pull back units below this HP ratio while on weapon cooldown",
    )
    f.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "collect":
        from train.evaluate import load_policy

        student = None
        if args.student:
            from train.mappo import MAPPO

            student = MAPPO.from_checkpoint(str(Path(args.student).expanduser()), device="cpu")
        data = collect(
            student,
            [s.strip() for s in args.stages.split(",") if s.strip()],
            samples=args.samples,
            teacher=load_policy(args.teacher) if args.teacher else None,
            teacher_share=args.teacher_share,
            radius=args.radius,
            stim_prob=args.stim_prob,
            attack_prob=args.attack_prob,
            seed=args.seed,
            decision_frames=args.decision_frames,
        )
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
        counts = np.bincount(data["label"], minlength=14)
        print(f"wrote {out}: {len(data['label'])} rows, labels {counts.tolist()}")
        return 0

    from bot.micro.actions import ACTION_DIM, MicroAction
    from train.mappo import MAPPO

    # An init from before the observation grew is carried onto the current one.
    agent = MAPPO.widened(str(Path(args.init).expanduser()), device="cpu")
    data = merge_datasets(args.data)
    if args.radius is not None:
        fresh = relabel(data, args.radius, low_hp=args.low_hp)
        print(f"relabelled with radius {args.radius} (low_hp={args.low_hp}): {float((fresh != data['label']).mean()):.1%} of rows changed")
        data["label"] = fresh
    elif args.low_hp > 0.0:
        fresh = overlay_low_hp(data, args.low_hp)
        print(f"overlaid low_hp={args.low_hp}: {float((fresh != data['label']).mean()):.1%} of rows changed")
        data["label"] = fresh
    print(f"{len(data['label'])} rows; labels {np.bincount(data['label'], minlength=ACTION_DIM).tolist()}")
    agree = fit_actor(
        agent.actor, data, epochs=args.epochs, lr=args.lr, weight_cap=args.weight_cap, seed=args.seed
    )
    for c in range(ACTION_DIM):
        if c in agree:
            print(f"  {MicroAction(c).name:<15} {agree[c]:.3f}")
    # A fresh optimiser state: the old one's moment estimates belong to weights
    # that have just been moved somewhere else.
    import torch

    agent.actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=agent.cfg.lr_actor, eps=1e-5)
    out = Path(args.out).expanduser()
    agent.save(out, extra={"imitation": {"init": str(args.init), "agreement": agree["all"]}})
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

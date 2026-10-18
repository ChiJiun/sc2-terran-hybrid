#!/usr/bin/env python3
"""Train the micro policy. Designed to be run repeatedly on Colab.

Every invocation resumes from the newest checkpoint in ``--checkpoint-dir`` if
one exists, so the practical workflow is simply to re-run this cell after each
disconnect. Nothing needs to be passed differently on a resume, because the
alternative -- remembering to add a ``--resume`` flag -- is exactly the kind of
step that gets forgotten at 3am and silently restarts a two-day run.

    python -m train.train_micro --steps 2000000 \
        --checkpoint-dir /content/drive/MyDrive/sc2/checkpoints
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

CHECKPOINT_EVERY_STEPS = 50_000
"""Frequent enough that a disconnect costs minutes, not hours."""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train micro policy with MAPPO")
    p.add_argument("--steps", type=int, default=2_000_000, help="total unit-steps to train")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--metrics", default=None, help="jsonl metrics path (defaults inside ckpt dir)")
    p.add_argument("--tensorboard", default=None)
    p.add_argument("--map", default="Flat64", help="empty map used for the debug scenarios")
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--step-every", type=int, default=4, help="game steps between decisions")
    # The three optimiser knobs default to None rather than to a number so that
    # the script can tell "not given" from "given the default value". On a resume
    # the checkpoint's stored config wins unless a flag was passed explicitly;
    # before this, a flag on a resumed run was silently ignored, which is how the
    # first full run kept training at entropy_coef=0.01 after it had collapsed.
    p.add_argument("--lr-actor", type=float, default=None, help="default: MAPPOConfig")
    p.add_argument("--lr-critic", type=float, default=None, help="default: MAPPOConfig")
    p.add_argument("--entropy-coef", type=float, default=None, help="default: MAPPOConfig")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda / cpu; auto-detected by default")
    p.add_argument("--export", default="models/policy.onnx", help="ONNX path written each save")
    p.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    p.add_argument(
        "--resume-from",
        default=None,
        metavar="CKPT",
        help=(
            "checkpoint to start from when --checkpoint-dir has none yet; lets a new "
            "run branch off an old one (e.g. retrain a stage from the checkpoint that "
            "cleared the previous stage). A newer checkpoint in --checkpoint-dir takes "
            "precedence, so re-running the same command after a disconnect still resumes."
        ),
    )
    return p


def config_overrides(args: argparse.Namespace) -> dict:
    """The optimiser settings the user passed explicitly, as MAPPOConfig fields."""
    pairs = {
        "lr_actor": args.lr_actor,
        "lr_critic": args.lr_critic,
        "entropy_coef": args.entropy_coef,
    }
    return {k: v for k, v in pairs.items() if v is not None}


def pick_resume_checkpoint(ckpt_dir: Path, resume_from: str | None, fresh: bool) -> Path | None:
    """Which checkpoint, if any, this run continues from.

    Order: nothing if ``--fresh``; else the newest checkpoint already in
    ``ckpt_dir``; else ``--resume-from`` if given. The directory wins over the
    flag so that the one command a user re-runs after a disconnect keeps
    resuming its own progress instead of restarting from the branch point.
    """
    from train.mappo import MAPPO

    if fresh:
        return None
    latest = MAPPO.latest_checkpoint(ckpt_dir)
    if latest is not None:
        return latest
    if resume_from:
        path = Path(resume_from)
        if not path.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {path}")
        return path
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    import torch

    from train.export import export_actor
    from train.mappo import MAPPO, MAPPOConfig
    from train.scenarios import Curriculum

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics) if args.metrics else ckpt_dir / "metrics.jsonl"

    overrides = config_overrides(args)
    cfg = MAPPOConfig(seed=args.seed, device=device, **overrides)

    curriculum = Curriculum()
    resume_from = pick_resume_checkpoint(ckpt_dir, args.resume_from, args.fresh)
    if resume_from is not None:
        agent = MAPPO.from_checkpoint(resume_from, device=device, **overrides)
        extra = agent.load(resume_from)
        if "curriculum" in extra:
            curriculum.load_state_dict(extra["curriculum"])
        print(
            f"resumed {resume_from.name} at step {agent.state.global_step:,} "
            f"stage {curriculum.index} ({curriculum.current.name})"
        )
        if overrides:
            print(f"config overrides: {overrides}")
    else:
        agent = MAPPO(cfg)
        print(f"fresh run on {device}")
    print(
        f"lr_actor={agent.cfg.lr_actor} lr_critic={agent.cfg.lr_critic} "
        f"entropy_coef={agent.cfg.entropy_coef}"
    )

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(args.tensorboard)

    target_steps = agent.state.global_step + args.steps
    start_wall = time.time()
    last_saved = agent.state.global_step

    def save() -> None:
        nonlocal last_saved
        path = ckpt_dir / f"ckpt_{agent.state.global_step:09d}.pt"
        agent.save(path, extra={"curriculum": curriculum.state_dict()})
        # Export on every save so the newest policy is always deployable, even if
        # the session dies before training finishes.
        try:
            export_actor(agent.actor, args.export)
        except Exception as exc:  # export must never kill a training run
            print(f"warning: ONNX export failed: {exc}")
        last_saved = agent.state.global_step
        print(f"saved {path.name}")

    def on_update(agent_, stats, curriculum_) -> None:
        nonlocal last_saved
        agent_.state.wall_seconds = time.time() - start_wall
        row = {
            **stats,
            "stage": curriculum_.index,
            "stage_name": curriculum_.current.name,
            "win_rate": curriculum_.recent_win_rate,
            "steps_per_second": (
                (agent_.state.global_step) / max(agent_.state.wall_seconds, 1e-6)
            ),
        }
        agent_.write_metrics(metrics_path, row)
        if writer:
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    writer.add_scalar(k, v, agent_.state.global_step)
        print(
            f"step {agent_.state.global_step:>9,} "
            f"stage={curriculum_.current.name:<15} "
            f"win={curriculum_.recent_win_rate:5.1%} "
            f"pi={stats['policy_loss']:+.4f} v={stats['value_loss']:.4f} "
            f"H={stats['entropy']:.3f} kl={stats['approx_kl']:+.4f}"
        )
        # Reward attribution. dealt/taken are the diagnostic pair: taken staying at
        # zero on a stage with supposedly-hostile enemies means the opponent is not
        # actually fighting.
        if "r_damage_dealt" in stats:
            print(
                f"{'':>9}  reward: dealt={stats['r_damage_dealt']:+8.1f} "
                f"taken={stats['r_damage_taken']:+8.1f} "
                f"kills={stats['r_kills']:+7.1f} deaths={stats['r_deaths']:+7.1f} "
                f"term={stats['r_terminal']:+7.1f} "
                f"time={stats.get('r_time', 0.0):+.1f}"
            )
        if agent_.state.global_step - last_saved >= CHECKPOINT_EVERY_STEPS:
            save()
        if agent_.state.global_step >= target_steps:
            raise KeyboardInterrupt("target step count reached")

    episodes_before_game = 0

    def on_episode(n, won, reward, curriculum_, advanced) -> None:
        nonlocal episodes_before_game
        # ``n`` counts episodes within the current game, and a new bot is created
        # per game, so accumulate rather than assign -- otherwise the total resets
        # every time the game restarts.
        agent.state.episodes = episodes_before_game + n
        if advanced:
            print(
                f"--- curriculum advanced to {curriculum_.current.name} "
                f"(total {agent.state.episodes:,} episodes) ---"
            )
            save()

    from sc2 import maps
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    from train.env import MicroTrainerBot

    games = 0
    try:
        # Training spans several games on purpose. The trainer never builds or
        # mines, so a melee game is one it eventually loses: the built-in AI walks
        # over and razes the Command Center after roughly twelve minutes, which
        # previously took the whole run down with it at 184k of 2M steps.
        #
        # Earlier attempts to stop the game from ending -- destroying the AI's
        # economy, spawning immortal "keepalive" units in map corners -- traded one
        # failure for others: an opponent with nothing left ends the game
        # instantly, and corner spawning depends on terrain and on debug-order
        # timing that is awkward to get right. Simply starting a new game is
        # robust, has no ordering assumptions, and costs about ten seconds against
        # twelve minutes of play, so under 2% overhead. The agent, optimiser and
        # curriculum all live outside the game loop and carry across.
        while agent.state.global_step < target_steps:
            games += 1
            episodes_before_game = agent.state.episodes
            trainer = MicroTrainerBot(
                agent,
                curriculum=curriculum,
                rollout_steps=args.rollout_steps,
                step_every=args.step_every,
                seed=args.seed + games,
                on_update=on_update,
                on_episode=on_episode,
            )
            run_game(
                maps.get(args.map),
                # The opponent slot is required by the API. It plays a normal game
                # and will eventually win; that is expected and handled above.
                [Bot(Race.Terran, trainer), Computer(Race.Terran, Difficulty.VeryEasy)],
                realtime=False,
            )
            print(
                f"game {games} ended at step {agent.state.global_step:,} "
                f"({agent.state.episodes:,} episodes) -- starting another"
            )
            save()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        save()
        if writer:
            writer.close()
        print(
            f"total {agent.state.global_step:,} steps, "
            f"{agent.state.episodes:,} episodes, "
            f"{games} game(s), "
            f"{(time.time() - start_wall) / 60:.1f} min"
        )
        print(f"metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

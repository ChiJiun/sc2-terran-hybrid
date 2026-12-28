#!/usr/bin/env python3
"""Train the micro policy. Designed to be run repeatedly on Colab.

Every invocation resumes from the newest checkpoint in ``--checkpoint-dir`` if
one exists, so the practical workflow is simply to re-run this cell after each
disconnect. Nothing needs to be passed differently on a resume, because the
alternative -- remembering to add a ``--resume`` flag -- is exactly the kind of
step that gets forgotten at 3am and silently restarts a two-day run.

    python -m train.train_micro --steps 2000000 \
        --checkpoint-dir /content/drive/MyDrive/sc2/checkpoints

Several game instances collect in parallel for one learner; see
``train/parallel.py``.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from collections import deque
from pathlib import Path

CHECKPOINT_EVERY_STEPS = 250_000
"""About every two to three minutes at the parallel trainer's speed. The old
figure of 50k was chosen for one game at ~290 steps/s and would now write a
checkpoint every half minute."""

FRESH_RUN_DEFAULTS = {"value_norm": True, "epochs_per_update": 5, "minibatch_size": 2048}
"""Settings a *new* run starts with where they differ from ``MAPPOConfig``'s
defaults. The config defaults themselves are left alone because a checkpoint
written before a field existed must load with the behaviour it was trained
under, and the default is what fills the gap."""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train micro policy with MAPPO")
    p.add_argument("--steps", type=int, default=2_000_000, help="total unit-steps to train")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--metrics", default=None, help="jsonl metrics path (defaults inside ckpt dir)")
    p.add_argument("--tensorboard", default=None)
    p.add_argument("--map", default="Flat64", help="empty map used for the debug scenarios")
    p.add_argument("--workers", type=int, default=2, help="game instances collecting in parallel")
    p.add_argument(
        "--rollout-steps", type=int, default=12_288,
        help="unit-steps per PPO update, summed over all workers",
    )
    p.add_argument(
        "--decision-frames", type=int, default=8,
        help="game frames between decisions; 8 is what the ladder bot uses",
    )
    # The optimiser knobs default to None rather than to a number so that the
    # script can tell "not given" from "given the default value". On a resume
    # the checkpoint's stored config wins unless a flag was passed explicitly;
    # before this, a flag on a resumed run was silently ignored, which is how the
    # first full run kept training at entropy_coef=0.01 after it had collapsed.
    p.add_argument("--lr-actor", type=float, default=None, help="default: MAPPOConfig")
    p.add_argument("--lr-critic", type=float, default=None, help="default: MAPPOConfig")
    p.add_argument("--entropy-coef", type=float, default=None, help="default: MAPPOConfig")
    p.add_argument("--epochs", type=int, default=None, help="PPO epochs per update")
    p.add_argument("--minibatch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda / cpu; auto-detected by default")
    p.add_argument(
        "--export", default=None,
        help=(
            "also write the newest policy to this ONNX path on every save. Off by "
            "default: the newest policy is not the best one, and this is how the "
            "shipped model was overwritten by a collapsed policy twice. Use "
            "scripts/export_checkpoint.py on a checkpoint you have evaluated."
        ),
    )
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
    p.add_argument(
        "--stages", default=None, metavar="NAME,...",
        help="scenario names to use as the stage list instead of the standard "
             "curriculum; small-squad drills are available here (train/scenarios.py)",
    )
    p.add_argument(
        "--replay-depth", type=int, default=None,
        help="how many stages back replay reaches (default: CurriculumConfig)",
    )
    p.add_argument(
        "--action-prior", default=None, metavar="NAME=BIAS,...",
        help="fresh runs only: start the policy biased towards these actions, "
             "e.g. ATTACK_NEAREST=4,STIM=4 (see apply_action_prior)",
    )
    p.add_argument(
        "--soften", type=float, default=1.0, metavar="TEMPERATURE",
        help="with --resume-from: divide the policy's logits by this once, so that it explores",
    )
    p.add_argument(
        "--start-stage", type=int, default=None,
        help="curriculum stage index to begin at (fresh curriculum state)",
    )
    p.add_argument(
        "--own-reward",
        type=float,
        default=0.0,
        help="fraction of the damage/kill/death reward paid to each unit for its own "
        "part instead of shared by the squad (0 = fully shared; see train/reward.py)",
    )
    p.add_argument(
        "--checkpoint-every", type=int, default=CHECKPOINT_EVERY_STEPS,
        help="unit-steps between checkpoints",
    )
    p.add_argument("--promote-win-rate", type=float, default=0.7)
    p.add_argument("--window", type=int, default=100, help="episodes in the promotion window")
    p.add_argument("--min-episodes", type=int, default=200, help="floor on episodes per stage")
    p.add_argument(
        "--replay-prob", type=float, default=0.5,
        help="share of episodes drawn from the previous two stages",
    )
    p.add_argument(
        "--stim-prob", type=float, default=0.5,
        help="share of Stim-capable episodes in which Stimpack is actually available",
    )
    p.add_argument(
        "--attack-prob", type=float, default=0.7,
        help="share of episodes in which the enemy attack-moves rather than holds",
    )
    return p


def interval_settings(decision_frames: int) -> tuple[dict, float]:
    """Discounts and time penalty for a decision every ``decision_frames``.

    The defaults were chosen for one every 8. Kept as they are, a policy that
    decides every frame would look an eighth as far ahead and pay eight times as
    much for the same second.
    """
    from train.mappo import MAPPOConfig
    from train.reward import RewardConfig

    share = decision_frames / 8
    base = MAPPOConfig()
    discounts = {"gamma": base.gamma**share, "gae_lambda": base.gae_lambda**share}
    return discounts, RewardConfig().time_penalty * share


def soften(actor, temperature: float) -> None:
    """Make the policy less sure of itself without changing what it prefers.

    An actor fitted to a teacher acts almost without randomness (entropy 0.05),
    so PPO never sees what another action would have led to.
    """
    import torch

    last = actor.net[-1]
    with torch.no_grad():
        last.weight /= temperature
        last.bias /= temperature


def config_overrides(args: argparse.Namespace) -> dict:
    """The optimiser settings the user passed explicitly, as MAPPOConfig fields."""
    pairs = {
        "lr_actor": args.lr_actor,
        "lr_critic": args.lr_critic,
        "entropy_coef": args.entropy_coef,
        "epochs_per_update": getattr(args, "epochs", None),
        "minibatch_size": getattr(args, "minibatch_size", None),
    }
    return {k: v for k, v in pairs.items() if v is not None}


def parse_action_prior(text: str | None) -> dict:
    """``"ATTACK_NEAREST=4,STIM=4"`` -> ``{"ATTACK_NEAREST": 4.0, "STIM": 4.0}``."""
    from bot.micro.actions import MicroAction

    prior: dict = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, value = part.partition("=")
        name = name.strip().upper()
        if name not in MicroAction.__members__:
            raise ValueError(f"unknown action {name!r}; choose from {list(MicroAction.__members__)}")
        prior[name] = float(value)
    return prior


def apply_action_prior(actor, prior: dict) -> None:
    """Start the policy near a known-reasonable behaviour instead of near uniform.

    Adds a constant to the output-layer bias of the named actions. A freshly
    initialised actor has logits of about zero, so afterwards the policy picks
    those actions with probability roughly ``e^b / (k e^b + 13 - k)`` wherever
    they are legal, and its argmax is exactly "attack, and Stim when allowed".

    Why this exists: a uniform policy spends ten of its thirteen actions walking
    in random directions, loses every even fight, and with a reward shared by
    the whole squad one unit's choice to shoot rather than walk is a faint
    signal -- from scratch the win rate on the mirror stage was still 12% after
    550k steps, against 46% for plain attack-move. Starting from attack-move
    lets the budget go on what attack-move does not do.
    """
    import torch

    from bot.micro.actions import MicroAction

    last = actor.net[-1]
    with torch.no_grad():
        for name, value in prior.items():
            last.bias[int(MicroAction[name])] += float(value)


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


class WinTracker:
    """Recent win rate per scenario, so replayed stages stay visible.

    The curriculum's own window only covers the current stage. Once episodes are
    also drawn from earlier stages, "is it forgetting the even fight while it
    works on the uneven one" is a question the log has to be able to answer.
    """

    def __init__(self, window: int = 100):
        self.window = window
        self._results: dict = {}

    def record(self, scenario: str, won: bool) -> None:
        self._results.setdefault(scenario, deque(maxlen=self.window)).append(bool(won))

    def rates(self) -> dict:
        return {k: sum(v) / len(v) for k, v in self._results.items() if v}


def install_stop_signals() -> None:
    """Make SIGINT and SIGTERM stop the run through ``finally: save()``.

    ``wsl_train_bg.sh`` starts the run with ``&`` from a non-interactive shell,
    and a job started that way inherits SIGINT as *ignored*. Python installs its
    KeyboardInterrupt handler only when the signal is not ignored, so ``stop``
    sent SIGINT and nothing happened at all. Ask for the handler explicitly, and
    give SIGTERM the same one so that a plain ``kill`` also leaves a checkpoint.
    """
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    install_stop_signals()

    import torch

    from train.export import export_actor
    from train.mappo import MAPPO, MAPPOConfig
    from train.parallel import WorkerPool, merge_batches, weights_message
    from train.scenarios import CURRICULUM, Curriculum, CurriculumConfig, stages_by_name

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics) if args.metrics else ckpt_dir / "metrics.jsonl"

    discounts, time_penalty = interval_settings(args.decision_frames)
    overrides = {**discounts, **config_overrides(args)}
    curriculum_cfg = CurriculumConfig(
        promote_win_rate=args.promote_win_rate,
        window=args.window,
        min_episodes_per_stage=args.min_episodes,
        replay_prob=args.replay_prob,
    )
    if args.replay_depth is not None:
        curriculum_cfg.replay_depth = args.replay_depth
    stage_names = [n.strip() for n in (args.stages or "").split(",") if n.strip()]
    stages = stages_by_name(stage_names) if stage_names else CURRICULUM
    curriculum = Curriculum(stages, config=curriculum_cfg)

    resume_from = pick_resume_checkpoint(ckpt_dir, args.resume_from, args.fresh)
    if resume_from is not None:
        agent = MAPPO.from_checkpoint(resume_from, device=device, **overrides)
        extra = agent.load(resume_from)
        if args.soften != 1.0 and Path(resume_from).parent != ckpt_dir:
            soften(agent.actor, args.soften)
            print(f"softened by {args.soften}")
        if "curriculum" in extra:
            curriculum.load_state_dict(extra["curriculum"])
        print(
            f"resumed {resume_from.name} at step {agent.state.global_step:,} "
            f"stage {curriculum.index} ({curriculum.current.name})"
        )
        if overrides:
            print(f"config overrides: {overrides}")
    else:
        agent = MAPPO(
            MAPPOConfig(seed=args.seed, device=device, **{**FRESH_RUN_DEFAULTS, **overrides})
        )
        print(f"fresh run on {device}")
        prior = parse_action_prior(args.action_prior)
        if prior:
            apply_action_prior(agent.actor, prior)
            print(f"action prior: {prior}")
    if args.start_stage is not None:
        curriculum.load_state_dict({"index": args.start_stage})
        print(f"curriculum forced to stage {curriculum.index} ({curriculum.current.name})")
    print(
        f"lr_actor={agent.cfg.lr_actor} lr_critic={agent.cfg.lr_critic} "
        f"entropy_coef={agent.cfg.entropy_coef} value_norm={agent.cfg.value_norm} "
        f"epochs={agent.cfg.epochs_per_update} minibatch={agent.cfg.minibatch_size} "
        f"workers={args.workers} rollout={args.rollout_steps} "
        f"decision_frames={args.decision_frames} own_reward={args.own_reward}",
        flush=True,
    )

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(args.tensorboard)

    target_steps = agent.state.global_step + args.steps
    start_wall = time.time()
    start_step = agent.state.global_step
    wall_before = agent.state.wall_seconds
    last_saved = agent.state.global_step
    tracker = WinTracker(window=args.window)

    def save() -> None:
        nonlocal last_saved
        path = ckpt_dir / f"ckpt_{agent.state.global_step:09d}.pt"
        agent.save(
            path,
            extra={"curriculum": curriculum.state_dict(), "scenario_win_rates": tracker.rates()},
        )
        if args.export:
            try:
                export_actor(agent.actor, args.export)
            except Exception as exc:  # export must never kill a training run
                print(f"warning: ONNX export failed: {exc}")
        last_saved = agent.state.global_step
        print(f"saved {path.name}", flush=True)

    worker_cfg = {
        "mappo": dict(agent.cfg.__dict__),
        "curriculum": dict(curriculum_cfg.__dict__),
        "stages": stage_names,
        "rollout_steps": max(1, args.rollout_steps // max(1, args.workers)),
        "decision_frames": args.decision_frames,
        "seed": args.seed,
        "map": args.map,
        "stim_prob": args.stim_prob,
        "attack_prob": args.attack_prob,
        "own_reward": args.own_reward,
        "time_penalty": time_penalty,
    }

    pool = WorkerPool(args.workers, worker_cfg)
    message = weights_message(agent, curriculum)
    pool.broadcast(message)
    empty_rounds = 0
    try:
        while agent.state.global_step < target_steps:
            rollouts = pool.collect(message)
            if not rollouts:
                empty_rounds += 1
                if empty_rounds >= 5:
                    raise RuntimeError("no worker produced a rollout in five rounds")
                continue
            empty_rounds = 0

            advanced = False
            rewards: dict = {}
            for r in rollouts:
                for ep in r["episodes"]:
                    agent.state.episodes += 1
                    tracker.record(ep["scenario"], ep["won"])
                    # Replays of earlier stages, and episodes of a stage that was
                    # cleared earlier in this same round, do not count.
                    if ep["stage_index"] == curriculum.index and curriculum.record(ep["won"]):
                        advanced = True
                        print(
                            f"--- curriculum advanced to {curriculum.current.name} "
                            f"(total {agent.state.episodes:,} episodes) ---"
                        )
                for key, value in r["rewards"].items():
                    rewards[key] = rewards.get(key, 0.0) + value

            stats = dict(agent.update(merge_batches([r["batch"] for r in rollouts])))
            for key, value in rewards.items():
                stats[f"r_{key}"] = value

            elapsed = time.time() - start_wall
            agent.state.wall_seconds = wall_before + elapsed
            rates = tracker.rates()
            row = {
                **stats,
                "stage": curriculum.index,
                "stage_name": curriculum.current.name,
                "win_rate": curriculum.recent_win_rate,
                "episodes": agent.state.episodes,
                # Wall-clock rate of *this* session. The old figure divided the
                # all-time step count by this session's seconds, which is
                # meaningless after a resume.
                "steps_per_second": (agent.state.global_step - start_step) / max(elapsed, 1e-6),
                **{f"wr_{name}": rate for name, rate in rates.items()},
            }
            agent.write_metrics(metrics_path, row)
            if writer:
                for k, v in row.items():
                    if isinstance(v, (int, float)):
                        writer.add_scalar(k, v, agent.state.global_step)
            per_scenario = " ".join(f"{name[:6]}={rate:.0%}" for name, rate in rates.items())
            print(
                f"step {agent.state.global_step:>10,} "
                f"stage={curriculum.current.name:<19} "
                f"win={curriculum.recent_win_rate:5.1%} "
                f"pi={stats['policy_loss']:+.4f} v={stats['value_loss']:.4f} "
                f"ev={stats['explained_variance']:+.2f} "
                f"H={stats['entropy']:.3f} kl={stats['approx_kl']:+.4f} "
                f"sps={row['steps_per_second']:.0f} | {per_scenario}",
                flush=True,
            )
            # Reward attribution. dealt/taken are the diagnostic pair: taken staying
            # at zero on a stage with supposedly-hostile enemies means the opponent
            # is not actually fighting.
            if "r_damage_dealt" in stats:
                print(
                    f"{'':>10}  reward: dealt={stats['r_damage_dealt']:+8.1f} "
                    f"taken={stats['r_damage_taken']:+8.1f} "
                    f"kills={stats['r_kills']:+7.1f} deaths={stats['r_deaths']:+7.1f} "
                    f"term={stats['r_terminal']:+7.1f} "
                    f"time={stats.get('r_time', 0.0):+.1f}",
                    flush=True,
                )

            if advanced or agent.state.global_step - last_saved >= args.checkpoint_every:
                save()
            message = weights_message(agent, curriculum)
            if agent.state.global_step < target_steps:
                pool.broadcast(message)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        pool.stop()
        save()
        if writer:
            writer.close()
        print(
            f"total {agent.state.global_step:,} steps, "
            f"{agent.state.episodes:,} episodes, "
            f"{pool.restarts} worker restart(s), "
            f"{(time.time() - start_wall) / 60:.1f} min"
        )
        print(f"metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

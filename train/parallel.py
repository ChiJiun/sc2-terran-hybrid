"""Several game instances collecting rollouts for one learner.

A single StarCraft II process is the bottleneck of training -- the network
update is a rounding error next to simulating the game -- so the way to train
faster is to run more games, not a bigger batch on a GPU. Each worker is a
separate OS process that owns one game and a private copy of the networks. The
loop is synchronous PPO:

1. every worker plays until it has its share of the rollout,
2. sends the transitions (and the episodes that finished) to the learner,
3. blocks until the learner replies with the updated weights.

A blocked worker simply stops asking the game to step, which costs nothing
because the game is not running in real time. Every transition in an update was
therefore collected by the same policy, exactly as in the single-game case, and
there is no staleness to reason about.

Processes rather than threads or one asyncio loop: most of a step is spent in
Python, parsing the observation protobuf into unit objects, and that does not
parallelise under the GIL.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

import numpy as np


def merge_batches(batches: list[dict]) -> dict:
    """Concatenate ``RolloutBuffer.compute()`` outputs from several workers."""
    if not batches:
        raise ValueError("no batches to merge")
    keys = batches[0].keys()
    return {k: np.concatenate([b[k] for b in batches], axis=0) for k in keys}


def weights_message(agent, curriculum) -> dict:
    """Everything a worker needs to act like the learner's current policy.

    Tensors are sent as numpy so the message pickles by value and the two
    processes never share torch storage.
    """
    return {
        "type": "weights",
        "actor": {k: v.detach().cpu().numpy() for k, v in agent.actor.state_dict().items()},
        "critic": {k: v.detach().cpu().numpy() for k, v in agent.critic.state_dict().items()},
        "value_norm": agent.value_norm.state_dict(),
        "curriculum": curriculum.state_dict(),
    }


def apply_weights(agent, curriculum, message: dict) -> None:
    import torch

    agent.actor.load_state_dict({k: torch.as_tensor(v) for k, v in message["actor"].items()})
    agent.critic.load_state_dict({k: torch.as_tensor(v) for k, v in message["critic"].items()})
    agent.value_norm.load_state_dict(message["value_norm"])
    curriculum.load_state_dict(message["curriculum"])


class _Stop(KeyboardInterrupt):
    """Raised inside ``on_step`` to leave the game. A ``KeyboardInterrupt``
    subclass because python-sc2 swallows ordinary exceptions raised there."""


def stop_on_sigterm() -> None:
    """Turn SIGTERM into ``_Stop`` so a terminated worker unwinds normally.

    ``WorkerPool`` falls back to ``terminate()`` whenever a worker is in the
    middle of a rollout, which is nearly always. Dying on the spot left the
    worker's game instance running with nobody attached to it: after a handful
    of restarts there were eight orphaned StarCraft processes holding 7 GB.
    """
    import signal

    def handler(*_args):
        raise _Stop()

    signal.signal(signal.SIGTERM, handler)


def kill_game_instances() -> None:
    """Kill every game process this worker launched; safe to call twice."""
    try:
        from sc2.sc2process import KillSwitch

        KillSwitch.kill_all()
    except Exception:  # the game may never have started, or already be gone
        pass


def worker_main(conn, worker_id: int, cfg: dict) -> None:
    """Entry point of one collector process."""
    import os

    stop_on_sigterm()

    # One thread each: a dozen workers' worth of BLAS threads fighting over the
    # cores the game instances need is slower than no threading at all.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import torch

    torch.set_num_threads(1)

    from sc2 import maps
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    from train.env import MicroTrainerBot
    from train.mappo import MAPPO, MAPPOConfig
    from train.reward import RewardConfig
    from train.scenarios import CURRICULUM, Curriculum, CurriculumConfig, stages_by_name

    agent = MAPPO(MAPPOConfig(**{**cfg["mappo"], "device": "cpu"}))
    stages = stages_by_name(cfg["stages"]) if cfg.get("stages") else CURRICULUM
    curriculum = Curriculum(stages, config=CurriculumConfig(**cfg["curriculum"]))

    first = conn.recv()
    if first["type"] == "stop":
        return
    apply_weights(agent, curriculum, first)

    def sync(batch: dict, episodes: list, reward_totals: dict) -> None:
        conn.send(
            {
                "type": "rollout",
                "worker": worker_id,
                "batch": batch,
                "episodes": [asdict(e) for e in episodes],
                "rewards": reward_totals,
            }
        )
        reply = conn.recv()
        if reply["type"] == "stop":
            raise _Stop()
        apply_weights(agent, curriculum, reply)

    games = 0
    try:
        while True:
            games += 1
            bot = MicroTrainerBot(
                agent,
                curriculum=curriculum,
                rollout_steps=cfg["rollout_steps"],
                decision_frames=cfg["decision_frames"],
                seed=cfg["seed"] * 100_003 + worker_id * 1_009 + games,
                sync=sync,
                stim_prob=cfg["stim_prob"],
                attack_prob=cfg["attack_prob"],
                reward_config=RewardConfig(
                    own_weight=float(cfg.get("own_reward", 0.0)),
                    time_penalty=float(cfg.get("time_penalty", RewardConfig.time_penalty)),
                ),
            )
            run_game(
                maps.get(cfg["map"]),
                # The opponent slot is required by the API; see train/env.py for
                # how it is kept from taking part.
                [Bot(Race.Terran, bot), Computer(Race.Terran, Difficulty.VeryEasy)],
                realtime=False,
            )
            print(f"[worker {worker_id}] game {games} ended after {bot.episodes} episodes", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        conn.close()
        kill_game_instances()


class WorkerPool:
    """Owns the collector processes and survives one of them dying."""

    def __init__(self, n: int, cfg: dict, *, timeout: float = 600.0):
        import multiprocessing as mp

        # spawn, not fork: the parent has torch threads and (in tests) other
        # state that must not be duplicated into a process that starts a game.
        self._ctx = mp.get_context("spawn")
        self.cfg = cfg
        self.timeout = timeout
        self.restarts = 0
        self._workers: list[Optional[tuple]] = [None] * n
        for i in range(n):
            self._start(i)

    def __len__(self) -> int:
        return len(self._workers)

    def _start(self, i: int) -> None:
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=worker_main, args=(child, i, self.cfg), name=f"collector-{i}", daemon=True
        )
        proc.start()
        child.close()
        self._workers[i] = (proc, parent)

    def _restart(self, i: int, message: dict) -> None:
        proc, conn = self._workers[i]
        conn.close()
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=10)
        self.restarts += 1
        print(f"[pool] worker {i} died or stalled; restarting (restart #{self.restarts})", flush=True)
        self._start(i)
        self._workers[i][1].send(message)

    def broadcast(self, message: dict) -> None:
        for i, (_, conn) in enumerate(self._workers):
            try:
                conn.send(message)
            except (BrokenPipeError, OSError):
                self._restart(i, message)

    def collect(self, current_weights: dict) -> list[dict]:
        """One rollout from every live worker.

        A worker that died (the game process crashing is the realistic cause) or
        stalled is restarted with ``current_weights`` and simply contributes
        nothing this round.
        """
        out = []
        for i, (_, conn) in enumerate(self._workers):
            try:
                if conn.poll(self.timeout):
                    out.append(conn.recv())
                    continue
            except (EOFError, OSError):
                pass
            self._restart(i, current_weights)
        return out

    def stop(self) -> None:
        for proc, conn in self._workers:
            try:
                conn.send({"type": "stop"})
            except (BrokenPipeError, OSError):
                pass
        for proc, conn in self._workers:
            proc.join(timeout=20)
            if proc.is_alive():
                # Mid-rollout, so it has not read the stop message. SIGTERM is
                # handled in the worker (stop_on_sigterm); give it time to
                # close its game before giving up on it.
                proc.terminate()
                proc.join(timeout=20)
            conn.close()

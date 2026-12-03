"""Tests for the offline half of parallel collection.

The workers themselves need the game. What crosses the pipe between learner and
worker does not, and a mistake there is silent: a worker that keeps acting with
stale weights still produces well-formed batches.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bot.micro.actions import ACTION_DIM  # noqa: E402
from bot.micro.encoder import OBS_DIM  # noqa: E402
from train.mappo import MAPPO, MAPPOConfig  # noqa: E402
from train.parallel import (  # noqa: E402
    apply_weights,
    merge_batches,
    stop_on_sigterm,
    weights_message,
)
from train.scenarios import Curriculum  # noqa: E402


def _batch(n: int, fill: float) -> dict:
    return {
        "obs": np.full((n, OBS_DIM), fill, dtype=np.float32),
        "ctx": np.full((n, OBS_DIM), fill, dtype=np.float32),
        "mask": np.ones((n, ACTION_DIM), dtype=bool),
        "action": np.zeros(n, dtype=np.int64),
        "returns": np.full(n, fill, dtype=np.float32),
    }


def test_merge_concatenates_every_key_in_worker_order():
    merged = merge_batches([_batch(3, 1.0), _batch(5, 2.0)])
    assert set(merged) == set(_batch(1, 0.0))
    assert merged["obs"].shape == (8, OBS_DIM) and merged["mask"].dtype == bool
    assert merged["returns"].tolist() == [1.0] * 3 + [2.0] * 5
    # Rows stay aligned across keys: row 3 is the second worker's everywhere.
    assert merged["ctx"][3, 0] == 2.0 and merged["obs"][3, 0] == 2.0


def test_merging_nothing_is_an_error():
    with pytest.raises(ValueError):
        merge_batches([])


def test_weights_round_trip_makes_the_worker_act_like_the_learner():
    learner = MAPPO(MAPPOConfig(seed=1, value_norm=True))
    worker = MAPPO(MAPPOConfig(seed=2, value_norm=True))
    learner.value_norm.update(np.array([10.0, 30.0]))
    lc, wc = Curriculum(), Curriculum()
    lc.index = 2

    # The message crosses a process boundary, so it has to survive pickling.
    message = pickle.loads(pickle.dumps(weights_message(learner, lc)))
    apply_weights(worker, wc, message)

    obs = torch.as_tensor(np.random.default_rng(0).normal(size=(6, OBS_DIM)), dtype=torch.float32)
    with torch.no_grad():
        mask = torch.ones((6, ACTION_DIM), dtype=torch.bool)
        assert torch.equal(learner.actor(obs, mask), worker.actor(obs, mask))
        assert torch.equal(learner.critic(obs), worker.critic(obs))
    assert worker.value_norm.mean == pytest.approx(learner.value_norm.mean)
    assert worker.value_norm.std == pytest.approx(learner.value_norm.std)
    assert wc.index == 2


def test_the_message_carries_no_torch_storage():
    """Tensors would be shared between processes rather than copied."""
    message = weights_message(MAPPO(MAPPOConfig(seed=0)), Curriculum())
    for part in ("actor", "critic"):
        assert all(isinstance(v, np.ndarray) for v in message[part].values())


def test_a_terminated_worker_unwinds_instead_of_dying_on_the_spot():
    """terminate() is how the pool stops a worker that is mid-rollout. Without a
    handler the worker's ``finally`` never ran and its game instance was left
    running: eight of them accumulated over one evening."""
    import os
    import signal
    import time

    before = signal.getsignal(signal.SIGTERM)
    try:
        stop_on_sigterm()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
    finally:
        signal.signal(signal.SIGTERM, before)


def test_the_worker_closes_its_game_on_the_way_out():
    import inspect

    from train import parallel

    source = inspect.getsource(parallel.worker_main)
    assert "stop_on_sigterm()" in source
    assert source.index("finally:") < source.index("kill_game_instances()")

"""Tests for the MAPPO trainer.

The headline test here is ``test_resuming_from_checkpoint_matches_an_uninterrupted_run``.
Colab will interrupt every real training run, so "resume" is not a nice-to-have
feature -- if it silently loses optimizer momentum or RNG state, every reported
training curve is a lie stitched together from unrelated runs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from bot.micro.actions import ACTION_DIM, MicroAction
from bot.micro.encoder import OBS_DIM
from train.buffer import RolloutBuffer, Step
from train.mappo import MAPPO, MAPPOConfig, TrainState

# These tensors are far too small to gain from intra-op threads, and on a
# machine that is also running game instances the thread pool spends its time
# spinning: this file took over fifteen minutes instead of two.
torch.set_num_threads(1)


def make_batch(n: int = 256, *, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, OBS_DIM)).astype(np.float32),
        "mask": np.ones((n, ACTION_DIM), dtype=bool),
        "action": rng.integers(0, ACTION_DIM, size=n).astype(np.int64),
        "log_prob": (-np.ones(n) * np.log(ACTION_DIM)).astype(np.float32),
        "value": np.zeros(n, dtype=np.float32),
        "advantage": rng.normal(size=n).astype(np.float32),
        "returns": rng.normal(size=n).astype(np.float32),
        "unit_tags": np.arange(n, dtype=np.int64),
    }


@pytest.fixture()
def agent() -> MAPPO:
    return MAPPO(MAPPOConfig(seed=0, minibatch_size=64, epochs_per_update=2))


# --------------------------------------------------------------------------
# acting
# --------------------------------------------------------------------------


def test_select_actions_returns_aligned_numpy_arrays(agent: MAPPO):
    obs = np.random.randn(5, OBS_DIM).astype(np.float32)
    mask = np.ones((5, ACTION_DIM), dtype=bool)
    action, log_prob, value = agent.select_actions(obs, mask)
    assert action.shape == log_prob.shape == value.shape == (5,)
    assert action.dtype == np.int64
    assert log_prob.dtype == np.float32
    assert ((action >= 0) & (action < ACTION_DIM)).all()


def test_select_actions_honours_the_mask(agent: MAPPO):
    obs = np.random.randn(64, OBS_DIM).astype(np.float32)
    mask = np.ones((64, ACTION_DIM), dtype=bool)
    mask[:, MicroAction.STIM] = False
    for _ in range(10):
        action, _, _ = agent.select_actions(obs, mask)
        assert (action != int(MicroAction.STIM)).all()


def test_select_actions_on_a_wiped_out_army_returns_empty(agent: MAPPO):
    """Every unit dying is normal, not exceptional; it must not raise."""
    action, log_prob, value = agent.select_actions(
        np.zeros((0, OBS_DIM), np.float32), np.zeros((0, ACTION_DIM), bool)
    )
    assert action.shape == (0,)
    assert log_prob.shape == (0,)
    assert value.shape == (0,)


# --------------------------------------------------------------------------
# updating
# --------------------------------------------------------------------------


def test_update_reports_all_diagnostics_as_finite_scalars(agent: MAPPO):
    stats = agent.update(make_batch())
    for key in (
        "policy_loss", "value_loss", "entropy",
        "approx_kl", "clip_fraction", "grad_norm_actor",
    ):
        assert key in stats
        assert np.isfinite(stats[key]), f"{key} is not finite"


def test_update_changes_both_networks(agent: MAPPO):
    before_a = agent.actor.net[0].weight.detach().clone()
    before_c = agent.critic.net[0].weight.detach().clone()
    agent.update(make_batch())
    assert not torch.allclose(before_a, agent.actor.net[0].weight)
    assert not torch.allclose(before_c, agent.critic.net[0].weight)


def test_update_advances_the_step_counters(agent: MAPPO):
    batch = make_batch(n=128)
    agent.update(batch)
    assert agent.state.updates == 1
    assert agent.state.global_step == 128
    agent.update(batch)
    assert agent.state.updates == 2
    assert agent.state.global_step == 256


def test_update_rejects_an_empty_batch(agent: MAPPO):
    empty = {k: v[:0] for k, v in make_batch().items()}
    with pytest.raises(ValueError, match="empty"):
        agent.update(empty)


def test_critic_learns_a_constant_return(agent: MAPPO):
    """Sanity check that the value head can actually fit something.

    A constant target is the easiest possible regression; if the critic cannot
    reduce this loss the optimiser wiring is broken and no amount of
    reward-shaping will help.
    """
    batch = make_batch(n=512)
    batch["returns"] = np.full(512, 3.0, dtype=np.float32)
    first = agent.update(batch)["value_loss"]
    for _ in range(15):
        last = agent.update(batch)["value_loss"]
    assert last < first, f"value loss did not fall: {first:.4f} -> {last:.4f}"


def test_policy_shifts_toward_the_better_of_two_actions():
    """The core learning check: relative advantage must move the policy.

    From a single state, half the samples take ATTACK_NEAREST with positive
    advantage and half take HOLD with negative advantage. After several updates
    the attack probability must rise and hold must fall. Advantages must *vary*
    for this to mean anything -- a constant advantage carries no preference and
    normalisation correctly flattens it to zero (see the companion test below).
    """
    agent = MAPPO(MAPPOConfig(seed=3, minibatch_size=256, epochs_per_update=4))
    n = 512
    good, bad = int(MicroAction.ATTACK_NEAREST), int(MicroAction.HOLD)

    obs = np.zeros((n, OBS_DIM), dtype=np.float32)
    action = np.where(np.arange(n) % 2 == 0, good, bad).astype(np.int64)
    advantage = np.where(action == good, 1.0, -1.0).astype(np.float32)

    def probs() -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(agent.actor(torch.zeros(1, OBS_DIM)), dim=-1)[0].numpy()

    before = probs()
    # Ten updates, not a hundred. Re-using one batch indefinitely is not how PPO
    # is meant to be driven: once the policy has moved past the clip range the
    # surrogate gradient vanishes and only the entropy bonus is left, which drags
    # the policy back toward uniform. Measured here, p(good) peaks around update
    # 10 and then decays. Real training re-collects a rollout every iteration, so
    # this test mirrors that cadence instead of hammering stale data.
    for _ in range(10):
        agent.update(
            {
                "obs": obs,
                "mask": np.ones((n, ACTION_DIM), dtype=bool),
                "action": action,
                "log_prob": np.full(n, -np.log(ACTION_DIM), dtype=np.float32),
                "value": np.zeros(n, dtype=np.float32),
                "advantage": advantage,
                "returns": np.zeros(n, dtype=np.float32),
                "unit_tags": np.arange(n, dtype=np.int64),
            }
        )
    after = probs()

    assert after[good] > before[good] * 1.25, (
        f"advantaged action did not gain probability: "
        f"{before[good]:.4f} -> {after[good]:.4f}"
    )
    assert after[bad] < before[bad] * 0.8, (
        f"penalised action did not lose probability: "
        f"{before[bad]:.4f} -> {after[bad]:.4f}"
    )
    assert after[good] / after[bad] > 2.0, "the two actions were not separated"


def test_constant_advantage_leaves_the_policy_untouched():
    """A batch with no relative preference must not move the policy.

    This documents deliberate behaviour rather than a limitation: normalisation
    maps a constant advantage to zero, and the guard in ``update`` stops the
    vanishing standard deviation from amplifying float noise into a huge step.
    """
    agent = MAPPO(MAPPOConfig(seed=4, minibatch_size=256, epochs_per_update=2))
    n = 256
    batch = {
        "obs": np.zeros((n, OBS_DIM), dtype=np.float32),
        "mask": np.ones((n, ACTION_DIM), dtype=bool),
        "action": np.zeros(n, dtype=np.int64),
        "log_prob": np.full(n, -np.log(ACTION_DIM), dtype=np.float32),
        "value": np.zeros(n, dtype=np.float32),
        "advantage": np.ones(n, dtype=np.float32),
        "returns": np.zeros(n, dtype=np.float32),
        "unit_tags": np.arange(n, dtype=np.int64),
    }
    before = agent.actor.net[0].weight.detach().clone()
    for _ in range(5):
        agent.update(batch)
    assert torch.allclose(before, agent.actor.net[0].weight, atol=1e-7)


def test_advantage_normalisation_is_configurable():
    on = MAPPO(MAPPOConfig(seed=5, normalize_advantage=True))
    off = MAPPO(MAPPOConfig(seed=5, normalize_advantage=False))
    batch = make_batch(n=256, seed=2)
    batch["advantage"] = batch["advantage"] * 100.0  # large scale exposes the difference
    on.update(batch)
    off.update(batch)
    assert not torch.allclose(on.actor.net[0].weight, off.actor.net[0].weight)


def test_gradients_are_clipped_to_the_configured_norm():
    agent = MAPPO(MAPPOConfig(seed=0, max_grad_norm=0.5, epochs_per_update=1))
    batch = make_batch(n=256)
    batch["advantage"] = batch["advantage"] * 1000.0
    stats = agent.update(batch)
    # clip_grad_norm_ returns the norm *before* clipping, so a large value here
    # confirms clipping was actually needed and therefore exercised.
    assert stats["grad_norm_actor"] > 0.5


def test_value_clipping_is_off_by_default():
    """Documents a bug that cost a training run.

    PPO's value clipping bounds how far the critic may move per update. The usual
    0.2 assumes normalised returns; ours are raw and reach magnitudes near 50, so
    0.2 let the critic move by well under 1% of a typical target each step. It
    could never catch up: value loss climbed monotonically (18 -> 274 over 20k
    steps) while every other metric looked fine, which reads as a bad seed rather
    than a bug.
    """
    assert MAPPOConfig().value_clip is None


def test_unclipped_critic_can_track_large_returns():
    """With clipping off, the critic must close a large gap in a few updates."""
    agent = MAPPO(MAPPOConfig(seed=8, minibatch_size=256, epochs_per_update=4))
    batch = make_batch(n=512)
    batch["returns"] = np.full(512, 40.0, dtype=np.float32)  # far from init (~0)
    batch["value"] = np.zeros(512, dtype=np.float32)

    losses = [agent.update(batch)["value_loss"] for _ in range(20)]
    assert losses[-1] < losses[0] * 0.5, (
        f"critic barely moved toward a return of 40: {losses[0]:.1f} -> {losses[-1]:.1f}"
    )


def test_tight_clipping_visibly_cripples_the_critic():
    """The counter-example, so the reason for the default is not just a comment.

    Same data, clipping restored to 0.2: the critic must do materially worse at
    reaching a return of 40 than the unclipped one above.
    """
    common = dict(seed=8, minibatch_size=256, epochs_per_update=4)
    batch = make_batch(n=512)
    batch["returns"] = np.full(512, 40.0, dtype=np.float32)
    batch["value"] = np.zeros(512, dtype=np.float32)

    free = MAPPO(MAPPOConfig(value_clip=None, **common))
    clipped = MAPPO(MAPPOConfig(value_clip=0.2, **common))
    for _ in range(20):
        free.update(batch)
        clipped.update(batch)

    with torch.no_grad():
        obs = torch.as_tensor(batch["obs"][:64])
        free_v = float(free.critic(obs).mean())
        clipped_v = float(clipped.critic(obs).mean())

    assert free_v > clipped_v, (
        f"clipping did not hold the critic back: free={free_v:.2f} clipped={clipped_v:.2f}"
    )
    assert abs(40.0 - free_v) < abs(40.0 - clipped_v)


# --------------------------------------------------------------------------
# checkpointing -- the feature Colab forces us to get right
# --------------------------------------------------------------------------


def test_save_then_load_round_trips_weights_and_counters(agent: MAPPO, tmp_path):
    agent.update(make_batch())
    ckpt = agent.save(tmp_path / "ckpt_000128.pt", extra={"note": "hello"})
    assert ckpt.exists()

    fresh = MAPPO(MAPPOConfig(seed=99))
    assert not torch.allclose(fresh.actor.net[0].weight, agent.actor.net[0].weight)

    extra = fresh.load(ckpt)
    assert torch.allclose(fresh.actor.net[0].weight, agent.actor.net[0].weight)
    assert torch.allclose(fresh.critic.net[0].weight, agent.critic.net[0].weight)
    assert fresh.state.global_step == agent.state.global_step
    assert fresh.state.updates == agent.state.updates
    assert extra == {"note": "hello"}


def test_save_leaves_no_temporary_file_behind(agent: MAPPO, tmp_path):
    agent.save(tmp_path / "ckpt_000001.pt")
    assert list(tmp_path.glob("*.tmp")) == []


def test_from_checkpoint_restores_the_config(tmp_path):
    original = MAPPO(MAPPOConfig(seed=7, hidden=64, lr_actor=1e-5, minibatch_size=32))
    original.update(make_batch(n=64))
    path = original.save(tmp_path / "ckpt_000064.pt")

    restored = MAPPO.from_checkpoint(path)
    assert restored.cfg.hidden == 64
    assert restored.cfg.lr_actor == pytest.approx(1e-5)
    assert restored.cfg.seed == 7
    assert torch.allclose(restored.actor.net[0].weight, original.actor.net[0].weight)


def test_resuming_from_checkpoint_matches_an_uninterrupted_run(tmp_path):
    """The whole point of checkpointing.

    Run A does three updates straight through. Run B does one, is saved, is
    reconstructed from disk, and does the remaining two. The resulting weights
    must be bit-identical -- which only holds if optimizer moments, the step
    counters and both RNG streams all survive the round trip.
    """
    cfg = MAPPOConfig(seed=11, minibatch_size=64, epochs_per_update=2)
    batches = [make_batch(n=192, seed=s) for s in (1, 2, 3)]

    straight = MAPPO(cfg)
    for b in batches:
        straight.update(b)

    interrupted = MAPPO(cfg)
    interrupted.update(batches[0])
    path = interrupted.save(tmp_path / "ckpt_000192.pt")

    resumed = MAPPO.from_checkpoint(path)
    for b in batches[1:]:
        resumed.update(b)

    for (name, a), (_, b) in zip(
        straight.actor.state_dict().items(), resumed.actor.state_dict().items()
    ):
        assert torch.allclose(a, b, atol=0.0), f"actor param {name} diverged after resume"
    for (name, a), (_, b) in zip(
        straight.critic.state_dict().items(), resumed.critic.state_dict().items()
    ):
        assert torch.allclose(a, b, atol=0.0), f"critic param {name} diverged after resume"
    assert resumed.state.global_step == straight.state.global_step


def test_optimizer_momentum_survives_the_round_trip(tmp_path):
    """Adam's moments are what a naive weights-only checkpoint loses."""
    agent = MAPPO(MAPPOConfig(seed=2, epochs_per_update=1))
    agent.update(make_batch(n=128))
    path = agent.save(tmp_path / "ckpt_000128.pt")
    restored = MAPPO.from_checkpoint(path)

    got = restored.actor_opt.state_dict()["state"]
    want = agent.actor_opt.state_dict()["state"]
    assert got, "optimizer state is empty -- momentum was not saved"
    for key in want:
        assert torch.allclose(want[key]["exp_avg"], got[key]["exp_avg"], atol=0.0)
        assert torch.allclose(want[key]["exp_avg_sq"], got[key]["exp_avg_sq"], atol=0.0)


def test_latest_checkpoint_orders_by_step_not_filesystem_time(tmp_path):
    """Google Drive does not preserve mtime ordering, so we parse the name."""
    for step in (500, 90, 1000, 20):
        MAPPO(MAPPOConfig(seed=0)).save(tmp_path / f"ckpt_{step:06d}.pt")
    latest = MAPPO.latest_checkpoint(tmp_path)
    assert latest is not None
    assert latest.stem == "ckpt_001000"


def test_latest_checkpoint_of_an_empty_directory_is_none(tmp_path):
    assert MAPPO.latest_checkpoint(tmp_path) is None


def test_write_metrics_appends_one_json_line_per_call(agent: MAPPO, tmp_path):
    log = tmp_path / "metrics.jsonl"
    agent.write_metrics(log, {"reward": 1.0})
    agent.state.global_step = 42
    agent.write_metrics(log, {"reward": 2.0})

    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["reward"] == 1.0
    assert rows[1]["step"] == 42


# --------------------------------------------------------------------------
# integration with the rollout buffer
# --------------------------------------------------------------------------


def test_buffer_output_feeds_straight_into_update(agent: MAPPO):
    """No adapter layer between collection and learning -- a shape mismatch here
    is the most likely integration break, so it is asserted end to end."""
    buf = RolloutBuffer()
    tags = np.array([1, 2, 3], dtype=np.int64)
    for t in range(6):
        obs = np.random.randn(3, OBS_DIM).astype(np.float32)
        mask = np.ones((3, ACTION_DIM), dtype=bool)
        action, log_prob, value = agent.select_actions(obs, mask)
        buf.add(
            Step(
                obs=obs, mask=mask, action=action, log_prob=log_prob, value=value,
                reward=np.random.randn(3).astype(np.float32),
                done=(t == 5), unit_tags=tags,
            )
        )
    stats = agent.update(buf.compute())
    assert np.isfinite(stats["policy_loss"])
    assert agent.state.global_step == 18


# --------------------------------------------------------------------------
# value normalisation and the critic's group context
# --------------------------------------------------------------------------


def test_value_norm_recovers_the_scale_of_the_returns():
    from train.mappo import ValueNorm

    vn = ValueNorm()
    assert not vn.ready and vn.mean == 0.0 and vn.std == 1.0  # identity before any data
    rng = np.random.default_rng(0)
    for _ in range(50):
        vn.update(rng.normal(loc=40.0, scale=25.0, size=4096))
    assert vn.mean == pytest.approx(40.0, abs=1.0)
    assert vn.std == pytest.approx(25.0, abs=1.0)
    x = np.array([-10.0, 40.0, 90.0])
    assert np.allclose(vn.denormalize(vn.normalize(x)), x)


def test_value_norm_is_debiased_from_the_first_update():
    """A plain exponential average would report a mean near zero after one batch."""
    from train.mappo import ValueNorm

    vn = ValueNorm()
    vn.update(np.full(100, 50.0))
    assert vn.mean == pytest.approx(50.0)
    assert vn.std == pytest.approx(vn.min_std)  # constant returns: floor, not zero


def test_value_norm_is_off_for_configs_that_predate_it():
    """Old checkpoints hold critics that predict raw returns."""
    assert MAPPOConfig().value_norm is False


def test_critic_learns_large_returns_quickly_with_value_norm():
    def final_error(value_norm: bool) -> float:
        agent = MAPPO(MAPPOConfig(seed=0, minibatch_size=64, epochs_per_update=4,
                                  value_norm=value_norm))
        batch = make_batch(256)
        batch["returns"] = np.full(256, 80.0, dtype=np.float32)
        for _ in range(5):
            agent.update(batch)
        _, _, value = agent.select_actions(batch["obs"][:8], batch["mask"][:8])
        return float(np.abs(value - 80.0).mean())

    assert final_error(True) < 5.0
    assert final_error(True) < 0.25 * final_error(False)


def test_select_actions_reports_values_in_return_units(agent: MAPPO):
    """GAE mixes values with rewards, so a standardised value must be mapped back."""
    normed = MAPPO(MAPPOConfig(seed=0, value_norm=True))
    normed.value_norm.update(np.array([90.0, 110.0]))
    obs = make_batch(6)["obs"]
    mask = np.ones((6, ACTION_DIM), dtype=bool)
    _, _, value = normed.select_actions(obs, mask)
    with torch.no_grad():
        raw = normed.critic(torch.as_tensor(obs, device=normed.device)).cpu().numpy()
    assert np.allclose(value, raw * normed.value_norm.std + normed.value_norm.mean, atol=1e-4)


def test_value_norm_statistics_survive_a_checkpoint(tmp_path):
    a = MAPPO(MAPPOConfig(seed=0, value_norm=True))
    a.value_norm.update(np.array([10.0, 30.0, 50.0]))
    path = a.save(tmp_path / "ckpt_000000001.pt")
    b = MAPPO.from_checkpoint(path)
    assert b.cfg.value_norm is True
    assert b.value_norm.mean == pytest.approx(a.value_norm.mean)
    assert b.value_norm.std == pytest.approx(a.value_norm.std)


def test_update_feeds_the_critic_the_stored_group_context(agent: MAPPO, monkeypatch):
    """Not the mean of whichever rows landed in the same minibatch."""
    batch = make_batch(128)
    batch["ctx"] = np.full((128, OBS_DIM), 7.0, dtype=np.float32)
    seen = []
    forward = agent.critic.forward

    def spy(obs, group_obs=None):
        seen.append(group_obs)
        return forward(obs, group_obs)

    monkeypatch.setattr(agent.critic, "forward", spy)
    agent.update(batch)
    assert seen and all(g is not None and bool((g == 7.0).all()) for g in seen)


def test_update_reports_explained_variance(agent: MAPPO):
    batch = make_batch(256)
    batch["value"] = batch["returns"].copy()  # the collecting critic was perfect
    assert agent.update(batch)["explained_variance"] == pytest.approx(1.0)
    batch["value"] = np.zeros(256, dtype=np.float32)  # it knew nothing
    assert agent.update(batch)["explained_variance"] == pytest.approx(0.0, abs=1e-6)

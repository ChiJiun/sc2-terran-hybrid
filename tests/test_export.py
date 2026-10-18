"""Tests for ONNX export and CPU inference.

These tests stand in for the deployment environment we cannot reproduce
locally. Three properties decide whether the trained policy is usable on the
ladder at all, and all three are checkable without StarCraft II:

* the exported graph gives the *same* actions as the PyTorch model,
* it accepts a batch size that changes every step as units die,
* it is small enough and fast enough for a CPU-only ladder match.

A silent mismatch in the first would mean the deployed bot quietly plays a
different policy than the one whose training curve we measured.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from bot.micro.actions import ACTION_DIM, MicroAction
from bot.micro.encoder import OBS_DIM
from train.export import OnnxPolicy, export_actor
from train.networks import Actor


@pytest.fixture(scope="module")
def trained_actor() -> Actor:
    """An actor with non-trivial weights.

    A freshly initialised network is nearly uniform, so argmax would be decided
    by float noise and parity tests would be meaningless. A few gradient steps
    give it real preferences to disagree about.
    """
    torch.manual_seed(0)
    actor = Actor()
    opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
    obs = torch.randn(256, OBS_DIM)
    target = torch.randint(0, ACTION_DIM, (256,))
    for _ in range(30):
        loss = torch.nn.functional.cross_entropy(actor(obs), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return actor.eval()


@pytest.fixture(scope="module")
def onnx_path(trained_actor: Actor, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("onnx") / "policy.onnx"
    return str(export_actor(trained_actor, path))


def test_export_writes_a_file(onnx_path: str):
    from pathlib import Path

    assert Path(onnx_path).exists()
    assert Path(onnx_path).stat().st_size > 0


def test_exported_graph_declares_the_expected_io(onnx_path: str):
    import onnx

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    assert [i.name for i in model.graph.input] == ["obs", "mask"]
    assert [o.name for o in model.graph.output] == ["action"]


def test_onnx_actions_match_pytorch_exactly(trained_actor: Actor, onnx_path: str):
    """Parity is the whole point: a drift here invalidates every eval number."""
    policy = OnnxPolicy(onnx_path)
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 12, 40):
        obs = rng.normal(size=(n, OBS_DIM)).astype(np.float32)
        mask = np.ones((n, ACTION_DIM), dtype=bool)
        with torch.no_grad():
            expected = trained_actor(torch.from_numpy(obs), torch.from_numpy(mask))
            expected = expected.argmax(dim=-1).numpy()
        np.testing.assert_array_equal(policy.act(obs, mask), expected)


def test_onnx_respects_the_action_mask(trained_actor: Actor, onnx_path: str):
    """Masking must survive export, not just work in training."""
    policy = OnnxPolicy(onnx_path)
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(64, OBS_DIM)).astype(np.float32)

    unrestricted = np.ones((64, ACTION_DIM), dtype=bool)
    banned = int(MicroAction.STIM)
    restricted = unrestricted.copy()
    restricted[:, banned] = False

    assert (policy.act(obs, restricted) != banned).all()
    # Guard against a vacuous test: the ban must actually change some decisions.
    assert (policy.act(obs, unrestricted) == banned).any(), (
        "mask test is vacuous -- this policy never picks the banned action anyway"
    )


def test_onnx_handles_only_one_legal_action(onnx_path: str):
    """Late in a fight a Marine may only be able to hold; that must be selected."""
    policy = OnnxPolicy(onnx_path)
    obs = np.random.randn(4, OBS_DIM).astype(np.float32)
    mask = np.zeros((4, ACTION_DIM), dtype=bool)
    mask[:, MicroAction.HOLD] = True
    assert (policy.act(obs, mask) == int(MicroAction.HOLD)).all()


def test_batch_axis_is_dynamic(onnx_path: str):
    """Army size changes every step, so a fixed batch would break immediately."""
    policy = OnnxPolicy(onnx_path)
    for n in (1, 3, 8, 25, 60):
        obs = np.random.randn(n, OBS_DIM).astype(np.float32)
        out = policy.act(obs)
        assert out.shape == (n,)
        assert out.dtype == np.int64


def test_empty_army_short_circuits_without_running_the_session(onnx_path: str):
    policy = OnnxPolicy(onnx_path)
    out = policy.act(np.zeros((0, OBS_DIM), dtype=np.float32))
    assert out.shape == (0,)
    assert out.dtype == np.int64


def test_all_outputs_are_valid_action_ids(onnx_path: str):
    policy = OnnxPolicy(onnx_path)
    obs = np.random.randn(128, OBS_DIM).astype(np.float32) * 10.0
    out = policy.act(obs)
    assert ((out >= 0) & (out < ACTION_DIM)).all()


def test_default_mask_permits_every_action(trained_actor: Actor, onnx_path: str):
    policy = OnnxPolicy(onnx_path)
    obs = np.random.randn(16, OBS_DIM).astype(np.float32)
    explicit = policy.act(obs, np.ones((16, ACTION_DIM), dtype=bool))
    np.testing.assert_array_equal(policy.act(obs), explicit)


def test_missing_model_file_fails_loudly(tmp_path):
    """Better to crash at bot startup than to silently play a random policy."""
    with pytest.raises(FileNotFoundError):
        OnnxPolicy(tmp_path / "does_not_exist.onnx")


# --------------------------------------------------------------------------
# ladder constraints
# --------------------------------------------------------------------------


def test_model_is_a_rounding_error_against_the_50mb_zip_cap(onnx_path: str):
    policy = OnnxPolicy(onnx_path)
    megabytes = policy.size_bytes / 1024 / 1024
    assert megabytes < 2.0, f"policy is {megabytes:.2f} MB"


def test_inference_latency_fits_a_ladder_step_budget(onnx_path: str):
    """Twenty units is a realistic mid-game Terran army.

    The ladder enforces a per-step time limit and the bot still has macro work to
    do, so inference has to be a small slice of the step. The 5 ms ceiling is
    deliberately loose: it is a regression guard against someone swapping in a
    convolutional encoder, not a precise benchmark of this machine.
    """
    policy = OnnxPolicy(onnx_path)
    obs = np.random.randn(20, OBS_DIM).astype(np.float32)
    mask = np.ones((20, ACTION_DIM), dtype=bool)

    for _ in range(20):  # warm up: first call pays graph setup
        policy.act(obs, mask)

    samples = []
    for _ in range(200):
        t0 = time.perf_counter()
        policy.act(obs, mask)
        samples.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(samples, 50))
    p99 = float(np.percentile(samples, 99))
    print(f"\ninference latency for 20 units: p50={p50:.3f} ms  p99={p99:.3f} ms")
    assert p50 < 5.0, f"median inference {p50:.3f} ms exceeds the step budget"
    assert p99 < 20.0, f"p99 inference {p99:.3f} ms risks a step-time violation"


def _median_latency_ms(policy: OnnxPolicy, n_units: int, *, reps: int = 100) -> float:
    obs = np.random.randn(n_units, OBS_DIM).astype(np.float32)
    mask = np.ones((n_units, ACTION_DIM), dtype=bool)
    for _ in range(20):  # warm up
        policy.act(obs, mask)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        policy.act(obs, mask)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(samples))


def test_latency_scales_sanely_with_army_size(onnx_path: str):
    """A 60-unit army must not be catastrophically worse than a single unit.

    Both figures are also asserted to be non-zero: an earlier version of this
    test measured an empty interval and passed vacuously at 0.000 ms, which is
    worse than no test at all.
    """
    policy = OnnxPolicy(onnx_path)
    small = _median_latency_ms(policy, 1)
    large = _median_latency_ms(policy, 60)
    print(f"\nlatency: 1 unit={small:.4f} ms  60 units={large:.4f} ms")

    assert small > 0.0, "timing harness measured nothing"
    assert large > 0.0, "timing harness measured nothing"
    assert large < 20.0, f"60-unit inference took {large:.4f} ms"
    # A 60x larger batch through one small MLP should stay within an order of
    # magnitude; anything worse suggests per-row overhead dominating.
    assert large < small * 10.0, (
        f"latency scaled badly: {small:.4f} ms -> {large:.4f} ms for 60x the units"
    )

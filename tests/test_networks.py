"""Tests for the MAPPO actor and critic."""

from __future__ import annotations

import pytest
import torch

from bot.micro.actions import ACTION_DIM, MicroAction
from bot.micro.encoder import OBS_DIM
from train.networks import Actor, Critic, PolicyForExport, count_parameters


@pytest.fixture()
def actor() -> Actor:
    torch.manual_seed(0)
    return Actor()


def test_actor_output_shape_matches_action_space(actor: Actor):
    logits = actor(torch.zeros(7, OBS_DIM))
    assert logits.shape == (7, ACTION_DIM)


def test_actor_never_selects_a_masked_action(actor: Actor):
    """Sampling must respect the mask on every draw, not just on average."""
    obs = torch.randn(64, OBS_DIM)
    mask = torch.ones(64, ACTION_DIM, dtype=torch.bool)
    mask[:, MicroAction.ATTACK_NEAREST] = False
    mask[:, MicroAction.STIM] = False
    for _ in range(20):
        action, _ = actor.act(obs, mask)
        assert (action != int(MicroAction.ATTACK_NEAREST)).all()
        assert (action != int(MicroAction.STIM)).all()


def test_masked_logits_are_driven_to_negligible_probability(actor: Actor):
    obs = torch.randn(4, OBS_DIM)
    mask = torch.ones(4, ACTION_DIM, dtype=torch.bool)
    mask[:, MicroAction.STIM] = False
    probs = torch.softmax(actor(obs, mask), dim=-1)
    assert probs[:, MicroAction.STIM].max().item() < 1e-9
    assert torch.allclose(probs.sum(-1), torch.ones(4), atol=1e-5)


def test_all_illegal_mask_degrades_to_uniform_instead_of_nan(actor: Actor):
    """A corrupted mask must not poison the whole update with NaNs."""
    obs = torch.randn(3, OBS_DIM)
    mask = torch.zeros(3, ACTION_DIM, dtype=torch.bool)
    probs = torch.softmax(actor(obs, mask), dim=-1)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(-1), torch.ones(3), atol=1e-5)


def test_deterministic_act_is_the_argmax_and_is_repeatable(actor: Actor):
    obs = torch.randn(16, OBS_DIM)
    a1, _ = actor.act(obs, deterministic=True)
    a2, _ = actor.act(obs, deterministic=True)
    assert torch.equal(a1, a2)
    assert torch.equal(a1, actor(obs).argmax(dim=-1))


def test_initial_policy_is_near_uniform(actor: Actor):
    """Small output gain keeps early exploration broad.

    If the policy starts peaked it commits to one action before the critic has
    any signal, and PPO's trust region then makes escaping that very slow.
    """
    probs = torch.softmax(actor(torch.randn(256, OBS_DIM)), dim=-1)
    assert probs.max().item() < 0.25, "initial policy is too peaked"
    assert probs.min().item() > 0.01


def test_log_probs_and_entropy_have_batch_shape(actor: Actor):
    obs = torch.randn(11, OBS_DIM)
    action, _ = actor.act(obs)
    logp, ent = actor.evaluate(obs, action)
    assert logp.shape == (11,)
    assert ent.shape == (11,)
    assert (ent >= 0).all()


def test_evaluate_reproduces_the_log_prob_returned_by_act(actor: Actor):
    """PPO's ratio is meaningless if these two disagree."""
    obs = torch.randn(32, OBS_DIM)
    mask = torch.ones(32, ACTION_DIM, dtype=torch.bool)
    mask[:, MicroAction.STIM] = False
    action, logp_act = actor.act(obs, mask)
    logp_eval, _ = actor.evaluate(obs, action, mask)
    assert torch.allclose(logp_act, logp_eval, atol=1e-6)


def test_gradients_reach_the_first_layer(actor: Actor):
    obs = torch.randn(8, OBS_DIM)
    action, _ = actor.act(obs)
    logp, _ = actor.evaluate(obs, action)
    logp.sum().backward()
    first = actor.net[0].weight
    assert first.grad is not None
    assert first.grad.abs().sum().item() > 0.0


# --------------------------------------------------------------------------
# critic
# --------------------------------------------------------------------------


def test_critic_returns_one_scalar_per_unit():
    critic = Critic()
    assert critic(torch.randn(9, OBS_DIM)).shape == (9,)


def test_critic_consumes_group_context():
    """Centralised critic input is twice the observation width."""
    critic = Critic()
    assert critic.in_dim == OBS_DIM * 2
    obs = torch.randn(5, OBS_DIM)
    explicit = critic(obs, obs.mean(dim=0, keepdim=True).expand_as(obs))
    implicit = critic(obs)
    assert torch.allclose(explicit, implicit, atol=1e-6)


def test_critic_value_depends_on_teammates_not_just_self():
    """Otherwise the centralised critic is pointless."""
    torch.manual_seed(1)
    critic = Critic()
    me = torch.randn(1, OBS_DIM)
    weak = torch.cat([me, torch.zeros(3, OBS_DIM)])
    strong = torch.cat([me, torch.ones(3, OBS_DIM)])
    assert not torch.allclose(critic(weak)[0], critic(strong)[0], atol=1e-4)


# --------------------------------------------------------------------------
# deployment constraints
# --------------------------------------------------------------------------


def test_actor_fits_the_ladder_size_budget(actor: Actor):
    """AI Arena caps the whole submission at 50 MB; the model must be a rounding
    error against that so the bot code and data have room."""
    params = count_parameters(actor)
    megabytes = params * 4 / 1024 / 1024
    assert params < 250_000, f"actor grew to {params} parameters"
    assert megabytes < 1.0, f"actor is {megabytes:.2f} MB as float32"


def test_export_wrapper_emits_int64_action_ids(actor: Actor):
    exported = PolicyForExport(actor)
    out = exported(torch.randn(6, OBS_DIM), torch.ones(6, ACTION_DIM, dtype=torch.bool))
    assert out.shape == (6,)
    assert out.dtype == torch.int64
    assert (out >= 0).all() and (out < ACTION_DIM).all()


def test_export_wrapper_agrees_with_deterministic_act(actor: Actor):
    obs = torch.randn(20, OBS_DIM)
    mask = torch.ones(20, ACTION_DIM, dtype=torch.bool)
    mask[:, MicroAction.ATTACK_WEAKEST] = False
    expected, _ = actor.act(obs, mask, deterministic=True)
    assert torch.equal(PolicyForExport(actor)(obs, mask), expected)

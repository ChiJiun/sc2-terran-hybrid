"""Tests for the training entry point's resume and override plumbing.

None of these need StarCraft II. They cover the part of ``train_micro`` that
decides *which* checkpoint a run continues from and *which* hyperparameters it
continues with -- the two things that went wrong silently in the first full run.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train.mappo import MAPPO, MAPPOConfig  # noqa: E402
from train.train_micro import (  # noqa: E402
    build_parser,
    config_overrides,
    pick_resume_checkpoint,
)


def _save(agent: MAPPO, directory, step: int):
    agent.state.global_step = step
    return agent.save(directory / f"ckpt_{step:09d}.pt")


# --------------------------------------------------------------------------
# which checkpoint
# --------------------------------------------------------------------------


def test_fresh_ignores_everything(tmp_path):
    _save(MAPPO(MAPPOConfig()), tmp_path, 10)
    assert pick_resume_checkpoint(tmp_path, str(tmp_path / "ckpt_000000010.pt"), fresh=True) is None


def test_empty_dir_and_no_flag_means_a_fresh_run(tmp_path):
    assert pick_resume_checkpoint(tmp_path, None, fresh=False) is None


def test_resume_from_is_used_when_the_dir_is_empty(tmp_path):
    src = tmp_path / "old"
    src.mkdir()
    branch_point = _save(MAPPO(MAPPOConfig()), src, 1_085_550)
    new_dir = tmp_path / "new"
    new_dir.mkdir()
    assert pick_resume_checkpoint(new_dir, str(branch_point), fresh=False) == branch_point


def test_the_dir_wins_over_resume_from_once_it_has_progress(tmp_path):
    """Re-running the launch command after a disconnect must continue the new
    run, not jump back to the branch point."""
    src = tmp_path / "old"
    src.mkdir()
    branch_point = _save(MAPPO(MAPPOConfig()), src, 1_085_550)
    new_dir = tmp_path / "new"
    new_dir.mkdir()
    newer = _save(MAPPO(MAPPOConfig()), new_dir, 1_200_000)
    assert pick_resume_checkpoint(new_dir, str(branch_point), fresh=False) == newer


def test_a_missing_resume_from_is_an_error_not_a_silent_fresh_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="resume-from"):
        pick_resume_checkpoint(tmp_path, str(tmp_path / "nope.pt"), fresh=False)


# --------------------------------------------------------------------------
# which hyperparameters
# --------------------------------------------------------------------------


def test_no_flags_means_no_overrides():
    args = build_parser().parse_args([])
    assert config_overrides(args) == {}


def test_only_explicit_flags_become_overrides():
    args = build_parser().parse_args(["--entropy-coef", "0.03"])
    assert config_overrides(args) == {"entropy_coef": 0.03}


def test_passing_the_default_value_still_counts_as_explicit():
    """A user who types the default on purpose should get it, even if the
    checkpoint was trained with something else."""
    d = MAPPOConfig().lr_actor
    args = build_parser().parse_args(["--lr-actor", str(d)])
    assert config_overrides(args) == {"lr_actor": d}


def test_entropy_override_survives_a_resume(tmp_path):
    """The failure this guards against: the first full run was relaunched with a
    higher entropy coefficient and kept training at the old one, because the
    checkpoint's stored config silently won."""
    path = _save(MAPPO(MAPPOConfig(entropy_coef=0.01)), tmp_path, 5)
    resumed = MAPPO.from_checkpoint(path, entropy_coef=0.03)
    assert resumed.cfg.entropy_coef == 0.03


def test_lr_override_reaches_the_optimizer_not_just_the_config(tmp_path):
    """Adam stores lr in its param groups; restoring its state must not undo an
    override that the config says is in force."""
    path = _save(MAPPO(MAPPOConfig(lr_actor=3e-4, lr_critic=1e-3)), tmp_path, 5)
    resumed = MAPPO.from_checkpoint(path, lr_actor=1e-4, lr_critic=5e-4)
    assert all(g["lr"] == 1e-4 for g in resumed.actor_opt.param_groups)
    assert all(g["lr"] == 5e-4 for g in resumed.critic_opt.param_groups)


def test_without_overrides_the_checkpoint_config_is_kept(tmp_path):
    path = _save(MAPPO(MAPPOConfig(entropy_coef=0.007, lr_actor=1e-4)), tmp_path, 5)
    resumed = MAPPO.from_checkpoint(path)
    assert resumed.cfg.entropy_coef == 0.007
    assert resumed.cfg.lr_actor == 1e-4
    assert all(g["lr"] == 1e-4 for g in resumed.actor_opt.param_groups)


# --------------------------------------------------------------------------
# defaults that were wrong before
# --------------------------------------------------------------------------


def test_training_does_not_overwrite_the_shipped_model_unless_asked():
    """--export used to default to models/policy.onnx, and a run that ended
    badly replaced the model the bot ships with -- twice."""
    assert build_parser().parse_args([]).export is None


def test_the_default_decision_interval_is_the_ladder_bots():
    assert build_parser().parse_args([]).decision_frames == 8


def test_a_shorter_interval_looks_as_far_ahead_and_costs_as_much_per_second():
    from train.train_micro import interval_settings

    usual, penalty = interval_settings(8)
    assert usual == {"gamma": 0.99, "gae_lambda": 0.95}
    each, small = interval_settings(1)
    assert each["gamma"] ** 8 == pytest.approx(usual["gamma"])
    assert each["gae_lambda"] ** 8 == pytest.approx(usual["gae_lambda"])
    assert small * 8 == pytest.approx(penalty)


def test_a_softened_policy_prefers_the_same_actions_less_strongly():
    from train.train_micro import soften

    agent = MAPPO(MAPPOConfig())
    obs = torch.randn(32, agent.cfg.obs_dim)
    with torch.no_grad():
        before = agent.actor.net(obs)
        soften(agent.actor, 4.0)
        after = agent.actor.net(obs)
    assert torch.allclose(after * 4, before, atol=1e-5)


def test_epochs_and_minibatch_are_overridable():
    args = build_parser().parse_args(["--epochs", "5", "--minibatch-size", "2048"])
    assert config_overrides(args) == {"epochs_per_update": 5, "minibatch_size": 2048}


def test_new_runs_get_value_normalisation():
    from train.train_micro import FRESH_RUN_DEFAULTS

    assert FRESH_RUN_DEFAULTS["value_norm"] is True


def test_the_default_worker_count_fits_this_machine():
    """Two game instances is what the machine has memory for."""
    assert build_parser().parse_args([]).workers <= 2


def test_stop_signals_work_even_when_sigint_was_inherited_as_ignored():
    """A job started with `&` from a script ignores SIGINT, and Python then
    never raises KeyboardInterrupt: `wsl_train_bg.sh stop` did nothing."""
    import os
    import signal
    import time

    from train.train_micro import install_stop_signals

    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        install_stop_signals()
        for signum in (signal.SIGINT, signal.SIGTERM):
            with pytest.raises(KeyboardInterrupt):
                os.kill(os.getpid(), signum)
                time.sleep(5)
    finally:
        for signum, handler in before.items():
            signal.signal(signum, handler)


# --------------------------------------------------------------------------
# action prior
# --------------------------------------------------------------------------


def test_action_prior_parses_names_and_rejects_unknown_ones():
    from train.train_micro import parse_action_prior

    assert parse_action_prior(None) == {}
    assert parse_action_prior("attack_nearest=4, STIM=2.5") == {"ATTACK_NEAREST": 4.0, "STIM": 2.5}
    with pytest.raises(ValueError):
        parse_action_prior("CHARGE=1")


def test_action_prior_makes_the_fresh_policy_attack_and_stim():
    import numpy as np

    from bot.micro.actions import ACTION_DIM, MicroAction
    from bot.micro.encoder import OBS_DIM
    from train.train_micro import apply_action_prior

    agent = MAPPO(MAPPOConfig(seed=0))
    apply_action_prior(agent.actor, {"ATTACK_NEAREST": 4.0, "STIM": 4.0})
    obs = torch.as_tensor(np.random.default_rng(0).uniform(-1, 1, (64, OBS_DIM)), dtype=torch.float32)

    no_stim = torch.ones((64, ACTION_DIM), dtype=torch.bool)
    no_stim[:, MicroAction.STIM] = False
    with torch.no_grad():
        probs = torch.softmax(agent.actor(obs, no_stim), dim=-1)
    assert bool((probs.argmax(dim=-1) == MicroAction.ATTACK_NEAREST).all())
    assert 0.75 < float(probs[:, MicroAction.ATTACK_NEAREST].mean()) < 0.9  # still explores

    with torch.no_grad():
        probs = torch.softmax(agent.actor(obs, torch.ones((64, ACTION_DIM), dtype=torch.bool)), dim=-1)
    both = probs[:, MicroAction.ATTACK_NEAREST] + probs[:, MicroAction.STIM]
    assert float(both.mean()) > 0.85
    assert float(probs[:, MicroAction.STIM].mean()) > 0.35


def test_action_prior_is_off_unless_asked_for():
    assert build_parser().parse_args([]).action_prior is None


def test_the_standard_curriculum_is_used_unless_stages_are_named():
    args = build_parser().parse_args([])
    assert args.stages is None and args.replay_depth is None
    args = build_parser().parse_args(["--stages", "squad_even,even_fight", "--replay-depth", "1"])
    assert args.stages == "squad_even,even_fight" and args.replay_depth == 1

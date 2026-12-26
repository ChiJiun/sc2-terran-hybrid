"""MAPPO trainer for micro control.

Multi-Agent PPO with a shared actor and a centralised critic. Chosen over QMIX
because it is markedly less sensitive to reward scaling and has fewer moving
parts -- with a Colab budget we cannot afford a long hyperparameter search, so
robustness beats peak performance.

Checkpointing is a first-class concern, not an afterthought: Colab sessions are
capped at roughly 12 hours and a multi-million-step run will span several. A
checkpoint therefore stores the optimizer state and the step counter as well as
the weights, so a resumed run is arithmetically identical to an uninterrupted
one. ``test_mappo.py`` asserts exactly that.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from bot.micro.actions import ACTION_DIM
from bot.micro.encoder import OBS_DIM
from train.networks import Actor, Critic


@dataclass
class MAPPOConfig:
    """Hyperparameters. Defaults are the standard PPO recipe, lightly tuned for
    short episodes and a small action space."""

    obs_dim: int = OBS_DIM
    action_dim: int = ACTION_DIM
    hidden: int = 256

    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95

    clip_range: float = 0.2
    value_clip: Optional[float] = None
    """Clip on how far the critic may move per update, in *return units*.

    Disabled by default, and that default matters. PPO's value clipping assumes
    normalised returns; ours are raw and reach magnitudes around 50, so the
    conventional 0.2 let the critic move by 0.4% of a typical target per update.
    It could never catch up, and value loss rose monotonically for the whole run
    while looking superficially like an unlucky initialisation. Set this only if
    you also normalise returns.
    """

    entropy_coef: float = 0.015
    """Weight of the entropy bonus in the actor loss. Bracketed from both sides:

    * 0.01 (first full run): on promotion to a stage the policy could not yet
      win, entropy fell from 1.0 to 0.17 within 40k steps and the run spent its
      remaining 2M steps at a 0% win rate. Not enough to keep exploring once
      every action tried was punished.
    * 0.03 (run v7): the opposite failure. Resumed from a 64%-win checkpoint
      into a slightly harder stage, entropy climbed to 1.9 (max for 13 actions
      is 2.56) and the win rate slid from 50% to about 10% -- the bonus was
      strong enough to dissolve a skill the policy already had.

    A checkpoint stores the value it was trained with; pass ``--entropy-coef``
    to ``train_micro`` to override it on resume.
    """

    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    epochs_per_update: int = 4
    minibatch_size: int = 1024
    normalize_advantage: bool = True

    value_norm: bool = False
    """Train the critic on standardised returns (see ``ValueNorm``).

    Off by default only so that checkpoints written before this existed, whose
    stored config has no such key, load as what they are: critics that predict
    raw returns. ``train_micro`` turns it on for every new run.
    """

    seed: int = 0
    device: str = "cpu"


class ValueNorm:
    """Running mean and standard deviation of the return, for the critic.

    Returns here span roughly -40 to +90 and their scale moves with the
    curriculum stage, so a critic regressing on raw returns spends its capacity
    chasing the scale: value loss sat between 10 and 170 for three whole runs.
    Standardising the target is the first recommendation of Yu et al., "The
    Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (2022).
    The critic then predicts in standardised units and its output is mapped back
    to return units wherever a value is used for GAE.

    The idea, and the debiased exponential average, follow ``ValueNorm`` in the
    authors' implementation (github.com/marlbenchmark/on-policy, MIT licence);
    this is an independent numpy rewrite, not a copy.
    """

    def __init__(self, beta: float = 0.99, min_std: float = 0.1):
        self.beta = beta
        self.min_std = min_std
        self.running_mean = 0.0
        self.running_sq = 0.0
        self.debias = 0.0

    @property
    def ready(self) -> bool:
        return self.debias > 0.0

    @property
    def mean(self) -> float:
        return self.running_mean / self.debias if self.ready else 0.0

    @property
    def std(self) -> float:
        if not self.ready:
            return 1.0
        var = self.running_sq / self.debias - self.mean**2
        return float(max(var, self.min_std**2) ** 0.5)

    def update(self, returns: np.ndarray) -> None:
        x = np.asarray(returns, dtype=np.float64)
        if x.size == 0:
            return
        self.running_mean = self.beta * self.running_mean + (1 - self.beta) * float(x.mean())
        self.running_sq = self.beta * self.running_sq + (1 - self.beta) * float((x**2).mean())
        self.debias = self.beta * self.debias + (1 - self.beta)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean

    def state_dict(self) -> dict:
        return {
            "running_mean": self.running_mean,
            "running_sq": self.running_sq,
            "debias": self.debias,
        }

    def load_state_dict(self, state: Optional[dict]) -> None:
        state = state or {}
        self.running_mean = float(state.get("running_mean", 0.0))
        self.running_sq = float(state.get("running_sq", 0.0))
        self.debias = float(state.get("debias", 0.0))


@dataclass
class TrainState:
    """Everything needed to resume a run byte-for-byte."""

    global_step: int = 0
    updates: int = 0
    episodes: int = 0
    wall_seconds: float = 0.0
    best_eval_winrate: float = -1.0
    history: list = field(default_factory=list)


NEW_ACTION_BIAS = -8.0
"""Logit an action starts with when an older checkpoint has never seen it."""


class MAPPO:
    def __init__(self, config: Optional[MAPPOConfig] = None):
        self.cfg = config or MAPPOConfig()
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.device = torch.device(self.cfg.device)
        self.actor = Actor(self.cfg.obs_dim, self.cfg.action_dim, self.cfg.hidden).to(self.device)
        self.critic = Critic(self.cfg.obs_dim, self.cfg.hidden).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor, eps=1e-5)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=self.cfg.lr_critic, eps=1e-5
        )
        self.value_norm = ValueNorm()
        self.state = TrainState()

    # ------------------------------------------------------------------
    # acting
    # ------------------------------------------------------------------

    @torch.no_grad()
    def select_actions(
        self, obs: np.ndarray, mask: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Act on a batch of unit observations.

        Returns ``(actions, log_probs, values)`` as numpy so the environment
        side never needs to know about torch.
        """
        if obs.shape[0] == 0:
            empty_i = np.zeros(0, dtype=np.int64)
            empty_f = np.zeros(0, dtype=np.float32)
            return empty_i, empty_f, empty_f
        # A checkpoint from before the observation grew reads the front of it.
        obs, mask = obs[:, : self.cfg.obs_dim], mask[:, : self.cfg.action_dim]
        t_obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        t_mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        action, log_prob = self.actor.act(t_obs, t_mask, deterministic=deterministic)
        # The batch is one group at one instant, so the critic's default
        # context -- the mean observation of the batch -- is the group mean.
        value = self.critic(t_obs).cpu().numpy()
        if self.cfg.value_norm:
            value = self.value_norm.denormalize(value)
        return (
            action.cpu().numpy().astype(np.int64),
            log_prob.cpu().numpy().astype(np.float32),
            value.astype(np.float32),
        )

    # ------------------------------------------------------------------
    # learning
    # ------------------------------------------------------------------

    def update(self, batch: dict) -> dict:
        """One PPO update over a flat batch from ``RolloutBuffer.compute()``.

        Returns scalar diagnostics. ``approx_kl`` and ``clip_fraction`` are the
        two worth watching: a KL that climbs past ~0.05 or a clip fraction over
        ~0.3 means the step size is too large for the current data.
        """
        cfg = self.cfg
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(batch["mask"], dtype=torch.bool, device=self.device)
        action = torch.as_tensor(batch["action"], dtype=torch.long, device=self.device)
        old_log_prob = torch.as_tensor(batch["log_prob"], dtype=torch.float32, device=self.device)
        old_value = torch.as_tensor(batch["value"], dtype=torch.float32, device=self.device)
        advantage = torch.as_tensor(batch["advantage"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        # The critic's group context as it was when each value was predicted.
        # A batch without one (hand-built in tests) treats every row as a group
        # of one, which is at least well defined; what must never happen is
        # letting the critic average over whatever rows share a minibatch.
        ctx = torch.as_tensor(
            batch["ctx"] if batch.get("ctx") is not None else batch["obs"],
            dtype=torch.float32, device=self.device,
        )

        n = obs.shape[0]
        if n == 0:
            raise ValueError("cannot update on an empty batch")

        with torch.no_grad():
            residual_var = float((returns - old_value).var()) if n > 1 else 0.0
            return_var = float(returns.var()) if n > 1 else 0.0
        explained = 1.0 - residual_var / return_var if return_var > 1e-8 else 0.0

        if cfg.value_norm:
            self.value_norm.update(batch["returns"])
            returns = self.value_norm.normalize(returns)
            old_value = self.value_norm.normalize(old_value)

        if cfg.normalize_advantage and n > 1:
            std = advantage.std()
            # Skip normalisation when the batch carries no relative preference.
            # Dividing a near-constant advantage by its own vanishing std turns
            # float noise into enormous surrogate gradients; leaving it alone is
            # both safer and semantically right, since a constant advantage
            # expresses no preference between actions.
            if float(std) > 1e-6:
                advantage = (advantage - advantage.mean()) / (std + 1e-8)

        stats = {
            "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
            "approx_kl": 0.0, "clip_fraction": 0.0, "grad_norm_actor": 0.0,
        }
        n_minibatches = 0
        indices = np.arange(n)

        for _ in range(cfg.epochs_per_update):
            np.random.shuffle(indices)
            for start in range(0, n, cfg.minibatch_size):
                mb = torch.as_tensor(
                    indices[start : start + cfg.minibatch_size], dtype=torch.long,
                    device=self.device,
                )
                log_prob, entropy = self.actor.evaluate(obs[mb], action[mb], mask[mb])
                ratio = torch.exp(log_prob - old_log_prob[mb])

                # Clipped surrogate objective.
                unclipped = ratio * advantage[mb]
                clipped = torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range) * advantage[mb]
                policy_loss = -torch.min(unclipped, clipped).mean()
                entropy_loss = -entropy.mean()
                actor_loss = policy_loss + cfg.entropy_coef * entropy_loss

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), cfg.max_grad_norm
                )
                self.actor_opt.step()

                # Value loss. Clipping is opt-in because it interacts badly with
                # unnormalised returns -- see MAPPOConfig.value_clip.
                value = self.critic(obs[mb], ctx[mb])
                if cfg.value_clip is None:
                    value_loss = cfg.value_coef * ((value - returns[mb]) ** 2).mean()
                else:
                    v_clipped = old_value[mb] + torch.clamp(
                        value - old_value[mb], -cfg.value_clip, cfg.value_clip
                    )
                    value_loss = cfg.value_coef * torch.max(
                        (value - returns[mb]) ** 2, (v_clipped - returns[mb]) ** 2
                    ).mean()

                self.critic_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_opt.step()

                with torch.no_grad():
                    stats["policy_loss"] += float(policy_loss)
                    stats["value_loss"] += float(value_loss)
                    stats["entropy"] += float(entropy.mean())
                    stats["approx_kl"] += float((old_log_prob[mb] - log_prob).mean())
                    stats["clip_fraction"] += float(
                        ((ratio - 1.0).abs() > cfg.clip_range).float().mean()
                    )
                    stats["grad_norm_actor"] += float(actor_grad)
                n_minibatches += 1

        for k in stats:
            stats[k] /= max(n_minibatches, 1)
        # How much of the return's variance the critic that *collected* this
        # batch explained, in return units. Unlike value_loss it is comparable
        # across stages and across runs with and without value normalisation.
        stats["explained_variance"] = explained
        self.state.updates += 1
        self.state.global_step += n
        return stats

    # ------------------------------------------------------------------
    # checkpointing
    # ------------------------------------------------------------------

    def save(self, path: str | Path, *, extra: Optional[dict] = None) -> Path:
        """Atomically write a resumable checkpoint.

        Written to a temporary file and then moved, because Colab disconnects
        mid-write are exactly the situation this exists to survive -- a
        half-flushed checkpoint would lose the whole run.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "config": asdict(self.cfg),
            "state": asdict(self.state),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "value_norm": self.value_norm.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "extra": extra or {},
            "saved_at": time.time(),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        return path

    def load(self, path: str | Path, *, restore_rng: bool = True) -> dict:
        """Restore weights, optimizer state, counters and RNG."""
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.actor_opt.load_state_dict(payload["actor_opt"])
        self.critic_opt.load_state_dict(payload["critic_opt"])
        # Adam's state_dict carries the learning rate in its param groups, so a
        # plain load would quietly undo an lr passed as an override to
        # ``from_checkpoint``. The config is the single source of truth.
        for group in self.actor_opt.param_groups:
            group["lr"] = self.cfg.lr_actor
        for group in self.critic_opt.param_groups:
            group["lr"] = self.cfg.lr_critic
        self.value_norm.load_state_dict(payload.get("value_norm"))
        self.state = TrainState(**payload["state"])
        if restore_rng:
            torch.set_rng_state(payload["torch_rng"].cpu().to(torch.uint8))
            np.random.set_state(payload["numpy_rng"])
        return payload.get("extra", {})

    @classmethod
    def from_checkpoint(cls, path: str | Path, **overrides) -> "MAPPO":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = MAPPOConfig(**{**payload["config"], **overrides})
        agent = cls(cfg)
        agent.load(path)
        return agent

    @classmethod
    def widened(cls, path: str | Path, **overrides) -> "MAPPO":
        """The checkpoint at ``path`` on the current observation and action space.

        Observations and actions are only ever added at the end. The new inputs
        start with zero weight and a new action starts far below the others, so
        the result behaves as the old policy did until it is trained.
        """
        old = cls.from_checkpoint(path, **overrides)
        cfg = MAPPOConfig(**{**asdict(old.cfg), "obs_dim": OBS_DIM, "action_dim": ACTION_DIM})
        new = cls(cfg)
        n, a = old.cfg.obs_dim, old.cfg.action_dim
        with torch.no_grad():
            for mine, theirs in ((new.actor.net, old.actor.net), (new.critic.net, old.critic.net)):
                for i, (dst, src) in enumerate(zip(mine, theirs)):
                    if isinstance(src, torch.nn.Linear) and 0 < i < len(theirs) - 1:
                        dst.load_state_dict(src.state_dict())
            first, before = new.actor.net[0], old.actor.net[0]
            first.weight.zero_()
            first.weight[:, :n] = before.weight
            first.bias.copy_(before.bias)
            last, before = new.actor.net[-1], old.actor.net[-1]
            last.weight.zero_()
            last.weight[:a] = before.weight
            last.bias.fill_(NEW_ACTION_BIAS)
            last.bias[:a] = before.bias
            # The critic reads the unit's observation and the squad's mean one.
            first, before = new.critic.net[0], old.critic.net[0]
            first.weight.zero_()
            first.weight[:, :n] = before.weight[:, :n]
            first.weight[:, OBS_DIM : OBS_DIM + n] = before.weight[:, n:]
            first.bias.copy_(before.bias)
            new.critic.net[-1].load_state_dict(old.critic.net[-1].state_dict())
        new.value_norm.load_state_dict(old.value_norm.state_dict())
        new.state = old.state
        return new

    @staticmethod
    def latest_checkpoint(directory: str | Path, pattern: str = "ckpt_*.pt") -> Optional[Path]:
        """Newest checkpoint in ``directory``, or None.

        Sorted by the step number embedded in the filename rather than mtime,
        because Google Drive does not preserve mtime ordering reliably.
        """
        files = sorted(
            Path(directory).glob(pattern),
            key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0),
        )
        return files[-1] if files else None

    def write_metrics(self, path: str | Path, stats: dict) -> None:
        """Append one JSON line of metrics. Survives crashes; trivially plottable."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"step": self.state.global_step, "update": self.state.updates, **stats}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

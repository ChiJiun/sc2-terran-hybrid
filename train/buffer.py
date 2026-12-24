"""Rollout storage and generalised advantage estimation.

The awkward part of multi-agent micro is that the number of controlled units
changes *within* an episode -- Marines die. A fixed ``(T, N, ...)`` tensor would
need masking everywhere, so instead each timestep stores a variable-length batch
and we flatten to ``(sum_of_units, ...)`` at the end. GAE is then computed
per-unit along its own timeline, which is the semantically correct thing: a
unit's advantage should not depend on how many squadmates happened to be alive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Step:
    """One environment step for a variable-sized group of units."""

    obs: np.ndarray  # (n, obs_dim)
    mask: np.ndarray  # (n, action_dim) bool
    action: np.ndarray  # (n,) int64
    log_prob: np.ndarray  # (n,) float32
    value: np.ndarray  # (n,) float32
    reward: np.ndarray  # (n,) float32
    done: bool
    unit_tags: np.ndarray  # (n,) int64 -- identifies units across timesteps
    ctx: Optional[np.ndarray] = None  # (obs_dim,) -- what the critic saw besides obs

    def __post_init__(self) -> None:
        n = self.obs.shape[0]
        if self.ctx is None:
            # The centralised critic's extra input is the mean observation of
            # the group acting at this step. It has to be stored: the PPO update
            # shuffles transitions from many steps and episodes together, and a
            # mean taken over *that* minibatch is not the context the value was
            # predicted from. That was the original bug -- the critic was trained
            # on one input distribution and queried on another.
            self.ctx = (
                self.obs.mean(axis=0) if n else np.zeros(self.obs.shape[1:], np.float32)
            ).astype(np.float32)
        for name in ("mask", "action", "log_prob", "value", "reward", "unit_tags"):
            arr = getattr(self, name)
            if arr.shape[0] != n:
                raise ValueError(
                    f"Step.{name} has {arr.shape[0]} rows but obs has {n}"
                )


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    last_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised advantage estimation over a single unit's trajectory.

    Returns ``(advantages, returns)``. ``dones[t]`` true means the trajectory
    terminated at ``t``, so no value bootstraps across that boundary --
    forgetting this is the classic GAE bug that leaks reward between episodes
    and makes the critic optimistic about death.
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        nonterminal = 0.0 if dones[t] else 1.0
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    return adv, adv + values


class RolloutBuffer:
    """Collects steps, then emits flat tensors ready for the PPO update."""

    def __init__(self, *, gamma: float = 0.99, lam: float = 0.95):
        self.gamma = gamma
        self.lam = lam
        self._steps: list[Step] = []

    def __len__(self) -> int:
        return len(self._steps)

    @property
    def num_transitions(self) -> int:
        """Total unit-steps, which is what the PPO batch size refers to."""
        return int(sum(s.obs.shape[0] for s in self._steps))

    def add(self, step: Step) -> None:
        self._steps.append(step)

    def clear(self) -> None:
        self._steps.clear()

    def _team_tail(self, last_values: dict) -> tuple[np.ndarray, float]:
        """Discounted team reward still to come after each step, within its episode.

        ``tail[t]`` is ``R[t+1] + gamma R[t+2] + ...`` up to the end of the
        episode step ``t`` belongs to, and zero when ``t`` is that end. An
        episode cut off by the end of the rollout continues with the mean
        bootstrap value of the units that were still acting on its last step.
        Returns ``(tail, team_bootstrap)``.
        """
        final = self._steps[-1]
        alive = [float(last_values[int(t)]) for t in final.unit_tags if int(t) in last_values]
        team_bootstrap = float(np.mean(alive)) if alive else 0.0

        tail = np.zeros(len(self._steps), dtype=np.float64)
        carry = team_bootstrap
        for t in reversed(range(len(self._steps))):
            step = self._steps[t]
            after = 0.0 if step.done else carry
            tail[t] = after
            # The squad's reward for the step. Rows are equal when the reward is
            # fully shared, and average to it when part is paid per unit.
            team_reward = float(step.reward.mean()) if step.reward.size else 0.0
            carry = team_reward + self.gamma * after
        return tail, team_bootstrap

    def compute(self, last_values: Optional[dict] = None) -> dict:
        """Flatten storage and attach advantages.

        ``last_values`` maps unit tag to its bootstrap value for units still
        alive at the cutoff.

        A unit that dies stops acting, but the reward is the team's, and the
        team's episode goes on. Its last transition is therefore credited with
        everything the team earns from then until the episode ends (see
        ``_team_tail``). Ending the trajectory at the death with nothing more to
        come -- what this used to do -- pays each unit for the time it stays
        alive rather than for what it contributes: the units that walk into the
        fight die first and forfeit the kills and the win, the ones that hang
        back collect them. PPO learned exactly that, and a policy started at
        attack-move went from 66% to 24% on the mirror stage in 150k steps.
        """
        if not self._steps:
            raise ValueError("cannot compute() an empty buffer")
        last_values = last_values or {}
        tail, team_bootstrap = self._team_tail(last_values)

        # Group each unit's transitions into its own trajectory, preserving order.
        per_unit: dict[int, list[tuple[int, int]]] = {}
        for t, step in enumerate(self._steps):
            for i, tag in enumerate(step.unit_tags):
                per_unit.setdefault(int(tag), []).append((t, i))

        obs, mask, action, log_prob, value, adv, ret = [], [], [], [], [], [], []
        ctx: list = []
        tags_out: list[int] = []
        for tag, idx in per_unit.items():
            r = np.array([self._steps[t].reward[i] for t, i in idx], dtype=np.float32)
            v = np.array([self._steps[t].value[i] for t, i in idx], dtype=np.float32)
            d = np.array([self._steps[t].done for t, _ in idx], dtype=bool)
            last_t = idx[-1][0]
            bootstrap = float(last_values.get(tag, 0.0))
            if not d[-1]:
                if last_t < len(self._steps) - 1:
                    # Died mid-episode: no state of its own to bootstrap from,
                    # so the rest of the team's episode is added as reward.
                    r[-1] += self.gamma * tail[last_t]
                    d[-1] = True
                elif tag not in last_values:
                    # Died on the very last step of the rollout: the team's
                    # future is the survivors' estimate of it.
                    bootstrap = team_bootstrap
            a, g = compute_gae(
                r, v, d, gamma=self.gamma, lam=self.lam, last_value=bootstrap,
            )
            for k, (t, i) in enumerate(idx):
                s = self._steps[t]
                obs.append(s.obs[i])
                ctx.append(s.ctx)
                mask.append(s.mask[i])
                action.append(s.action[i])
                log_prob.append(s.log_prob[i])
                value.append(s.value[i])
                adv.append(a[k])
                ret.append(g[k])
                tags_out.append(tag)

        return {
            "obs": np.asarray(obs, dtype=np.float32),
            "ctx": np.asarray(ctx, dtype=np.float32),
            "mask": np.asarray(mask, dtype=bool),
            "action": np.asarray(action, dtype=np.int64),
            "log_prob": np.asarray(log_prob, dtype=np.float32),
            "value": np.asarray(value, dtype=np.float32),
            "advantage": np.asarray(adv, dtype=np.float32),
            "returns": np.asarray(ret, dtype=np.float32),
            # Carried through so per-unit behaviour can be inspected after the
            # fact -- without it, a flat array of advantages is undebuggable.
            "unit_tags": np.asarray(tags_out, dtype=np.int64),
        }

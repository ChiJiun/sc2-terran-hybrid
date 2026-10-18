"""Actor and critic networks for MAPPO micro control.

Sizing rationale
----------------
The actor is a 2x256 MLP: about 90K parameters, ~360 KB as float32. Two hard
constraints drive this choice and neither is negotiable:

1. The AI Arena submission zip is capped at 50 MB and must carry the model.
2. Ladder matches run on CPU with a per-step time budget, and we may need
   inference for ~20 units per step.

A convolutional spatial encoder would be more expressive but cannot meet (2),
which is why the observation is a hand-built egocentric vector instead of a
feature-layer image.

Parameter sharing
-----------------
One actor is shared by every controlled unit. Units are homogeneous enough
(Marine/Marauder) that per-type heads would mostly duplicate weights, and
sharing multiplies our effective sample count by the army size -- which matters
a great deal when the total training budget is a few million steps on Colab.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from bot.micro.actions import ACTION_DIM
from bot.micro.encoder import OBS_DIM

MASK_FILL = -1e9
"""Logit assigned to illegal actions. Large enough to zero the softmax, finite
so that ``exp`` cannot produce NaN the way ``-inf`` does when a whole row is
masked."""


def _mlp(sizes: Sequence[int], *, out_gain: float) -> nn.Sequential:
    """Tanh MLP with orthogonal init.

    Orthogonal init with gain sqrt(2) on hidden layers and a small gain on the
    output is the standard PPO recipe: it keeps the initial policy close to
    uniform, so early exploration is broad instead of collapsing onto one
    action before the critic has learned anything.
    """
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        linear = nn.Linear(sizes[i], sizes[i + 1])
        is_last = i == len(sizes) - 2
        nn.init.orthogonal_(linear.weight, gain=out_gain if is_last else 2.0**0.5)
        nn.init.constant_(linear.bias, 0.0)
        layers.append(linear)
        if not is_last:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Maps a per-unit observation to a distribution over micro actions."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.net = _mlp([obs_dim, hidden, hidden, action_dim], out_gain=0.01)

    def forward(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return masked logits of shape ``(batch, action_dim)``.

        ``mask`` is a bool/float tensor where truthy means *legal*. A row with no
        legal action at all is treated as fully legal rather than fully masked,
        so the softmax stays finite; ``legal_mask`` guarantees this never happens
        in practice, but a corrupted mask should degrade instead of emit NaN.

        The masking is deliberately pure arithmetic. The obvious implementation,
        ``torch.where`` over a bool tensor, exports to an ONNX ``Where`` node that
        onnxruntime has no bool kernel for -- it loads fine in PyTorch and then
        fails at session creation on the ladder. Expressing the same logic with
        multiply-and-add keeps the exported graph to ops that are universally
        implemented.
        """
        logits = self.net(obs)
        if mask is None:
            return logits
        legal = mask.to(logits.dtype)
        # 1.0 for rows with at least one legal action, else 0.0.
        row_has_legal = legal.amax(dim=-1, keepdim=True)
        # An all-illegal row becomes all-legal; every other row is unchanged.
        effective = legal + (1.0 - row_has_legal)
        return logits + (1.0 - effective) * MASK_FILL

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (or argmax) actions. Returns ``(action, log_prob)``."""
        logits = self(obs, mask)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action)

    def evaluate(
        self, obs: torch.Tensor, action: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probs and entropy for stored actions, used by the PPO update."""
        dist = torch.distributions.Categorical(logits=self(obs, mask))
        return dist.log_prob(action), dist.entropy()


class Critic(nn.Module):
    """Centralised value function.

    MAPPO's critic sees more than the actor: the mean observation over the whole
    army is appended to the unit's own observation. That extra context makes the
    value estimate far less noisy in multi-unit fights, while the actor stays
    purely local and therefore stays cheap and deployable.
    """

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.in_dim = obs_dim * 2
        self.net = _mlp([self.in_dim, hidden, hidden, 1], out_gain=1.0)

    def forward(self, obs: torch.Tensor, group_obs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return values of shape ``(batch,)``."""
        ctx = obs.mean(dim=0, keepdim=True).expand_as(obs) if group_obs is None else group_obs
        return self.net(torch.cat([obs, ctx], dim=-1)).squeeze(-1)


class PolicyForExport(nn.Module):
    """Deterministic argmax wrapper used for ONNX export.

    The ladder bot needs a single fused op -- observations and mask in, action
    ids out -- with no torch dependency at runtime. Keeping the export shape
    separate from ``Actor`` means the training graph can change freely without
    breaking the deployed artifact's interface.
    """

    def __init__(self, actor: Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.actor(obs, mask), dim=-1).to(torch.int64)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

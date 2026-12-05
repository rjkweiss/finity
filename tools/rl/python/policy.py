"""Finity RL - the masked actor-critic network and device choice (PyTorch).

Two separate MLPs (actor and critic), tanh, orthogonal initialisation: the
standard PPO setup. The actor outputs one logit per action index; illegal
indices are set to -1e9 before the softmax, so they get probability exactly 0
and never receive gradient.

Sampling uses the Gumbel-max trick (argmax of logits + Gumbel noise), which
draws exactly from the softmax but needs only rand, log, add and argmax, all
plain MPS operations, instead of multinomial.
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

MASKED_LOGIT = -1e9


def pick_device(preference: str = "mps") -> torch.device:
    """
    `mps` (default, decision D9) uses the Apple GPU and falls back to the
    CPU only where MPS does not exist.
    """
    if preference in ("mps", "auto"):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if preference == "mps":
            print(
                "[device] MPS is not available here; using the CPU",
                file=sys.stderr
            )
        return torch.device("cpu")
    return torch.device(preference)


def _init(
    layer: nn.Linear,
    std: float = float(np.sqrt(2)),
    bias: float = 0.0
) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class MaskedActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_count: int, hidden: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            _init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            _init(nn.Linear(hidden, hidden)), nn.Tanh(),
            _init(nn.Linear(hidden, action_count), std=0.01),
        )
        self.critic = nn.Sequential(
            _init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            _init(nn.Linear(hidden, hidden)), nn.Tanh(),
            _init(nn.Linear(hidden, 1), std=1.0),
        )

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def masked_logits(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        return self.actor(obs).masked_fill(~mask, MASKED_LOGIT)

    def act(self, obs: torch.Tensor, mask: torch.Tensor, greedy: bool = False):
        """
        Returns (action, log-probability of that action, value) for a batch.
        """
        logits = self.masked_logits(obs, mask)
        if greedy:
            action = logits.argmax(dim=-1)
        else:
            u = torch.rand_like(logits).clamp_(1e-10, 1 - 1e-7)
            action = (logits - torch.log(-torch.log(u))).argmax(dim=-1)
        logp = (
            torch.log_softmax(logits, dim=-1)
            .gather(-1, action.unsqueeze(-1))
            .squeeze(-1)
        )
        return action, logp, self.value(obs)

    def evaluate(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        action: torch.Tensor
    ):
        """
        Returns log-probability, legal-action entropy, and value for a batch.
        """
        logp_all = torch.log_softmax(self.masked_logits(obs, mask), dim=-1)
        logp = logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(dim=-1)
        return logp, entropy, self.value(obs)

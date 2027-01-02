"""
Define separate masked actor and value networks for two-player learning
and choose a PyTorch device.
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

MASKED_LOGIT = -1e9


def pick_device(preference: str = "mps") -> torch.device:
    """
    Select MPS when available for auto or mps, with CPU fallback.
    Args:
        preference: Device preference, default mps.
    Returns:
        Resolved PyTorch device.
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
    """
    Initialize a linear layer in place using orthogonal weights and a
    constant bias.
    Args:
        layer: Dense layer to initialize.
        std: Gain applied to the orthogonal matrix.
        bias: Initial value of each bias.
    Returns:
        The initialized layer.
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class MaskedActorCritic(nn.Module):
    """
    Pair independent tanh policy and value networks with a legal-action mask.
    """
    def __init__(self, obs_dim: int, action_count: int, hidden: int = 256):
        """
        Build two hidden layers for each network and initialize their outputs.
        Args:
            obs_dim: Number of features per observation.
            action_count: Number of action IDs before masking.
            hidden: Units per hidden layer, default 256.
        Returns:
            None.
        """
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
        """
        Estimate discounted returns for a batch.
        Args:
            obs: Batch of observation tensors, one row per decision.
        Returns:
            One scalar critic estimate per row.
        """
        return self.critic(obs).squeeze(-1)

    def masked_logits(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Suppress unavailable action scores before selection.
        Args:
            obs: Batch of observation tensors, one row per decision.
            mask: Boolean tensor with true at legal action IDs.
        Returns:
            Action logits with a large negative value at illegal IDs.
        """
        return self.actor(obs).masked_fill(~mask, MASKED_LOGIT)

    def act(self, obs: torch.Tensor, mask: torch.Tensor, greedy: bool = False):
        """
        Select legal actions greedily or by sampling with Gumbel noise.
        Args:
            obs: Batch of observation tensors, one row per decision.
            mask: Boolean tensor with true at legal action IDs.
            greedy: Use the highest legal logit when true.
        Returns:
            Action IDs, selected log probabilities and critic values.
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
        Evaluate selected actions under the masked policy.
        Args:
            obs: Batch of observation tensors, one row per decision.
            mask: Boolean tensor with true at legal action IDs.
            action: One selected action ID per row.
        Returns:
            Log probabilities of the actions, legal-action entropy and
            critic values.
        """
        logp_all = torch.log_softmax(self.masked_logits(obs, mask), dim=-1)
        logp = logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(dim=-1)
        return logp, entropy, self.value(obs)

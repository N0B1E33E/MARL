from __future__ import annotations

import torch
from torch import nn


class QPlusFixSumMixer(nn.Module):
    """Q+FIX-sum joint action-value mixer.

    ``Q_tot = sum(q_i) + w(s, u) * stopgrad(sum(q_i - v_i)) + b(s)``.
    Since each advantage is non-positive and ``w > -1``, decentralized greedy
    actions are also joint greedy actions.
    """

    def __init__(
        self,
        state_dim: int,
        n_agents: int,
        n_actions: int,
        hidden_dim: int = 64,
        detach_advantages: bool = True,
        weight_epsilon: float = 1e-10,
    ) -> None:
        super().__init__()
        if state_dim < 1 or n_agents < 1 or n_actions < 1 or hidden_dim < 1:
            raise ValueError("All QPlusFixSumMixer dimensions must be positive.")
        if weight_epsilon <= 0:
            raise ValueError("weight_epsilon must be positive.")

        self.state_dim = state_dim
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.detach_advantages = detach_advantages
        self.weight_epsilon = weight_epsilon

        state_action_dim = state_dim + n_agents * n_actions
        self.weight_network = nn.Sequential(
            nn.Linear(state_action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.bias_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def fixing_weight(
        self,
        states: torch.Tensor,
        actions_onehot: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``w(s, u)`` with shape ``[..., 1]``."""
        self._validate_state_actions(states, actions_onehot)
        flat_actions = actions_onehot.reshape(*states.shape[:-1], -1)
        raw_weight = self.weight_network(
            torch.cat((states, flat_actions), dim=-1)
        )
        return (raw_weight + 1.0).abs() - 1.0 + self.weight_epsilon

    def forward(
        self,
        agent_qs: torch.Tensor,
        agent_max_qs: torch.Tensor,
        states: torch.Tensor,
        actions_onehot: torch.Tensor,
    ) -> torch.Tensor:
        """Mix selected Q values; output shape is the shared leading shape."""
        expected_q_shape = (*states.shape[:-1], self.n_agents)
        if agent_qs.shape != expected_q_shape:
            raise ValueError(
                f"agent_qs must have shape {expected_q_shape}, got "
                f"{tuple(agent_qs.shape)}."
            )
        if agent_max_qs.shape != expected_q_shape:
            raise ValueError(
                f"agent_max_qs must have shape {expected_q_shape}, got "
                f"{tuple(agent_max_qs.shape)}."
            )
        self._validate_state_actions(states, actions_onehot)

        advantages = agent_qs - agent_max_qs
        if self.detach_advantages:
            advantages = advantages.detach()

        base_value = agent_qs.sum(dim=-1, keepdim=True)
        summed_advantage = advantages.sum(dim=-1, keepdim=True)
        joint_q = (
            base_value
            + self.fixing_weight(states, actions_onehot) * summed_advantage
            + self.bias_network(states)
        )
        return joint_q.squeeze(-1)

    def _validate_state_actions(
        self,
        states: torch.Tensor,
        actions_onehot: torch.Tensor,
    ) -> None:
        if states.shape[-1] != self.state_dim:
            raise ValueError(
                f"states must end in state_dim={self.state_dim}, got "
                f"{tuple(states.shape)}."
            )
        expected_actions = (*states.shape[:-1], self.n_agents, self.n_actions)
        if actions_onehot.shape != expected_actions:
            raise ValueError(
                f"actions_onehot must have shape {expected_actions}, got "
                f"{tuple(actions_onehot.shape)}."
            )


__all__ = ["QPlusFixSumMixer"]

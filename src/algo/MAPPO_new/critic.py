import math

import torch
from torch import nn


class Critic(nn.Module):
    """Agent-specific centralized value network."""

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        n_agents: int,
        n_actions: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.input_dim = state_dim + obs_dim + n_actions + n_agents

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer(
            "agent_ids",
            torch.eye(n_agents, dtype=torch.float32),
            persistent=False,
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        linear_layers = [layer for layer in self.network if isinstance(layer, nn.Linear)]
        for layer in linear_layers[:-1]:
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(linear_layers[-1].weight)
        nn.init.zeros_(linear_layers[-1].bias)

    def build_inputs(
        self,
        states: torch.Tensor,
        obs: torch.Tensor,
        avail_actions: torch.Tensor,
        active_masks: torch.Tensor,
    ) -> torch.Tensor:
        if states.ndim < 1 or states.shape[-1] != self.state_dim:
            raise ValueError(
                f"states must end with state_dim={self.state_dim}, "
                f"got {tuple(states.shape)}."
            )
        expected_obs = (*states.shape[:-1], self.n_agents, self.obs_dim)
        expected_avail = (*states.shape[:-1], self.n_agents, self.n_actions)
        expected_active = (*states.shape[:-1], self.n_agents)
        if obs.shape != expected_obs:
            raise ValueError(
                f"obs must have shape {expected_obs}, got {tuple(obs.shape)}."
            )
        if avail_actions.shape != expected_avail:
            raise ValueError(
                f"avail_actions must have shape {expected_avail}, "
                f"got {tuple(avail_actions.shape)}."
            )
        if active_masks.shape != expected_active:
            raise ValueError(
                f"active_masks must have shape {expected_active}, "
                f"got {tuple(active_masks.shape)}."
            )
        if torch.any((active_masks != 0) & (active_masks != 1)):
            raise ValueError("active_masks must contain only 0 or 1.")

        expanded_states = states.unsqueeze(-2).expand(
            *states.shape[:-1], self.n_agents, self.state_dim
        )
        centralized = torch.cat((expanded_states, obs, avail_actions), dim=-1)
        centralized = centralized * active_masks.to(dtype=states.dtype).unsqueeze(-1)
        ids = self.agent_ids.to(dtype=states.dtype).expand(
            *states.shape[:-1], self.n_agents, self.n_agents
        )
        return torch.cat((centralized, ids), dim=-1)

    def forward(
        self,
        states: torch.Tensor,
        obs: torch.Tensor,
        avail_actions: torch.Tensor,
        active_masks: torch.Tensor,
    ) -> torch.Tensor:
        inputs = self.build_inputs(states, obs, avail_actions, active_masks)
        return self.network(self.input_norm(inputs)).squeeze(-1)

    @property
    def output_layer(self) -> nn.Linear:
        layer = self.network[-1]
        if not isinstance(layer, nn.Linear):
            raise RuntimeError("Critic output layer must be nn.Linear.")
        return layer

    @torch.no_grad()
    def rescale_output_for_popart(
        self,
        old_mean: torch.Tensor,
        old_standard_deviation: torch.Tensor,
        new_mean: torch.Tensor,
        new_standard_deviation: torch.Tensor,
    ) -> torch.Tensor:
        """Preserve raw value predictions after normalization-stat updates."""
        statistics = (
            old_mean,
            old_standard_deviation,
            new_mean,
            new_standard_deviation,
        )
        if any(statistic.numel() != 1 for statistic in statistics):
            raise ValueError("PopArt statistics must be scalar tensors.")
        if not all(
            bool(torch.isfinite(statistic).item()) for statistic in statistics
        ):
            raise ValueError("PopArt statistics must be finite.")
        if (
            old_standard_deviation.item() <= 0.0
            or new_standard_deviation.item() <= 0.0
        ):
            raise ValueError("PopArt standard deviations must be positive.")

        scale = old_standard_deviation / new_standard_deviation
        layer = self.output_layer
        layer.weight.mul_(scale)
        layer.bias.mul_(old_standard_deviation)
        layer.bias.add_(old_mean - new_mean)
        layer.bias.div_(new_standard_deviation)
        return scale

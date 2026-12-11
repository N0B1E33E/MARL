import math

import torch
from torch import nn
from torch.distributions import Categorical


class Actor(nn.Module):
    """Shared recurrent policy with agent identity and previous-action inputs."""

    def __init__(
        self,
        obs_dim: int,
        n_agents: int,
        n_actions: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.input_dim = obs_dim + n_actions + n_agents

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.input_layer = nn.Linear(self.input_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, n_actions)

        self.register_buffer(
            "agent_ids",
            torch.eye(n_agents, dtype=torch.float32),
            persistent=False,
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.orthogonal_(self.input_layer.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.input_layer.bias)

        for weight in self.gru.weight_ih.chunk(3, dim=0):
            nn.init.orthogonal_(weight)
        for weight in self.gru.weight_hh.chunk(3, dim=0):
            nn.init.orthogonal_(weight)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)

        nn.init.orthogonal_(self.output_layer.weight, gain=0.01)
        nn.init.zeros_(self.output_layer.bias)

    def init_hidden(
        self,
        batch_size: int,
        device: torch.device | str,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return torch.zeros(
            batch_size,
            self.n_agents,
            self.hidden_dim,
            device=device,
            dtype=self.input_layer.weight.dtype,
        )

    def build_inputs(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> torch.Tensor:
        if obs.ndim < 2 or obs.shape[-2:] != (self.n_agents, self.obs_dim):
            raise ValueError(
                "obs must end with "
                f"[n_agents, obs_dim]=[{self.n_agents}, {self.obs_dim}], "
                f"got {tuple(obs.shape)}."
            )
        expected_previous_shape = (*obs.shape[:-1], self.n_actions)
        if previous_actions.shape != expected_previous_shape:
            raise ValueError(
                "previous_actions must have shape "
                f"{expected_previous_shape}, got {tuple(previous_actions.shape)}."
            )

        ids = self.agent_ids.to(dtype=obs.dtype).expand(
            *obs.shape[:-2], self.n_agents, self.n_agents
        )
        return torch.cat((obs, previous_actions, ids), dim=-1)

    def _validate_step_shapes(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> None:
        if obs.ndim != 3 or obs.shape[1:] != (self.n_agents, self.obs_dim):
            raise ValueError(
                "obs must have shape "
                f"[B, {self.n_agents}, {self.obs_dim}], got {tuple(obs.shape)}."
            )
        batch_size = obs.shape[0]
        expected_previous = (batch_size, self.n_agents, self.n_actions)
        expected_hidden = (batch_size, self.n_agents, self.hidden_dim)
        if previous_actions.shape != expected_previous:
            raise ValueError(
                f"previous_actions must have shape {expected_previous}, "
                f"got {tuple(previous_actions.shape)}."
            )
        if hidden.shape != expected_hidden:
            raise ValueError(
                f"hidden must have shape {expected_hidden}, got {tuple(hidden.shape)}."
            )
        if avail_actions.shape != expected_previous:
            raise ValueError(
                f"avail_actions must have shape {expected_previous}, "
                f"got {tuple(avail_actions.shape)}."
            )
        if torch.any(avail_actions.sum(dim=-1) <= 0):
            raise ValueError("Every agent must have at least one available action.")

    def forward(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> tuple[Categorical, torch.Tensor]:
        self._validate_step_shapes(obs, previous_actions, hidden, avail_actions)
        batch_size = obs.shape[0]

        inputs = self.build_inputs(obs, previous_actions)
        features = torch.relu(self.input_layer(self.input_norm(inputs)))
        next_hidden = self.gru(
            features.reshape(batch_size * self.n_agents, self.hidden_dim),
            hidden.reshape(batch_size * self.n_agents, self.hidden_dim),
        ).reshape(batch_size, self.n_agents, self.hidden_dim)
        logits = self.output_layer(next_hidden)
        logits = logits.masked_fill(avail_actions == 0, -torch.inf)
        return Categorical(logits=logits), next_hidden

    def select_action(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, next_hidden = self.forward(
            obs, previous_actions, hidden, avail_actions
        )
        actions = distribution.sample()
        return actions, distribution.log_prob(actions), next_hidden

    def greedy_action(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, next_hidden = self.forward(
            obs, previous_actions, hidden, avail_actions
        )
        actions = distribution.logits.argmax(dim=-1)
        return actions, distribution.log_prob(actions), next_hidden

    def evaluate_sequence(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        avail_actions: torch.Tensor,
        actions: torch.Tensor,
        initial_hidden: torch.Tensor,
        filled_masks: torch.Tensor,
        active_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.ndim != 4 or obs.shape[2:] != (self.n_agents, self.obs_dim):
            raise ValueError(
                "obs must have shape "
                f"[B, T, {self.n_agents}, {self.obs_dim}], got {tuple(obs.shape)}."
            )
        batch_size, sequence_length = obs.shape[:2]
        expected_action_inputs = (
            batch_size,
            sequence_length,
            self.n_agents,
            self.n_actions,
        )
        expected_actions = (batch_size, sequence_length, self.n_agents)
        expected_hidden = (batch_size, self.n_agents, self.hidden_dim)
        if previous_actions.shape != expected_action_inputs:
            raise ValueError(
                f"previous_actions must have shape {expected_action_inputs}, "
                f"got {tuple(previous_actions.shape)}."
            )
        if avail_actions.shape != expected_action_inputs:
            raise ValueError(
                f"avail_actions must have shape {expected_action_inputs}, "
                f"got {tuple(avail_actions.shape)}."
            )
        if actions.shape != expected_actions:
            raise ValueError(
                f"actions must have shape {expected_actions}, got {tuple(actions.shape)}."
            )
        if initial_hidden.shape != expected_hidden:
            raise ValueError(
                f"initial_hidden must have shape {expected_hidden}, "
                f"got {tuple(initial_hidden.shape)}."
            )
        if filled_masks.shape != expected_actions:
            raise ValueError(
                f"filled_masks must have shape {expected_actions}, "
                f"got {tuple(filled_masks.shape)}."
            )
        if active_masks.shape != expected_actions:
            raise ValueError(
                f"active_masks must have shape {expected_actions}, "
                f"got {tuple(active_masks.shape)}."
            )
        if torch.any((filled_masks != 0) & (filled_masks != 1)):
            raise ValueError("filled_masks must contain only 0 or 1.")
        if torch.any((active_masks != 0) & (active_masks != 1)):
            raise ValueError("active_masks must contain only 0 or 1.")

        hidden = initial_hidden
        log_probs = []
        entropies = []
        for time_index in range(sequence_length):
            active = active_masks[:, time_index].to(
                dtype=hidden.dtype
            ).unsqueeze(-1)
            hidden = hidden * active
            distribution, candidate_hidden = self.forward(
                obs[:, time_index],
                previous_actions[:, time_index],
                hidden,
                avail_actions[:, time_index],
            )
            step_actions = actions[:, time_index]
            log_probs.append(distribution.log_prob(step_actions))
            entropies.append(distribution.entropy())

            filled = filled_masks[:, time_index].to(dtype=torch.bool).unsqueeze(-1)
            hidden = torch.where(filled, candidate_hidden, hidden)

        return torch.stack(log_probs, dim=1), torch.stack(entropies, dim=1)

from __future__ import annotations

import torch
from torch import nn


class RecurrentQAgent(nn.Module):
    """One parameter-shared recurrent Q network for every agent.

    The network consumes the local observation, the previous action and a
    one-hot agent identifier.  The identifier lets a shared network learn
    agent-specific behaviour while retaining parameter sharing.
    """

    def __init__(
        self,
        obs_dim: int,
        n_agents: int,
        n_actions: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if obs_dim < 1 or n_agents < 1 or n_actions < 1 or hidden_dim < 1:
            raise ValueError("All RecurrentQAgent dimensions must be positive.")

        self.obs_dim = obs_dim
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.input_dim = obs_dim + n_actions + n_agents

        self.input_layer = nn.Linear(self.input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.recurrent_layer = nn.GRUCell(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, n_actions)
        self.register_buffer(
            "agent_ids",
            torch.eye(n_agents, dtype=torch.float32),
            persistent=False,
        )

    def build_inputs(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Build ``[..., n_agents, input_dim]`` network inputs."""
        if obs.shape[-2:] != (self.n_agents, self.obs_dim):
            raise ValueError(
                "obs must end in "
                f"[{self.n_agents}, {self.obs_dim}], got {tuple(obs.shape)}."
            )
        if previous_actions.shape != (*obs.shape[:-1], self.n_actions):
            raise ValueError(
                "previous_actions must have shape "
                f"{(*obs.shape[:-1], self.n_actions)}, got "
                f"{tuple(previous_actions.shape)}."
            )

        ids_shape = (*obs.shape[:-2], self.n_agents, self.n_agents)
        agent_ids = self.agent_ids.to(dtype=obs.dtype).expand(ids_shape)
        return torch.cat((obs, previous_actions, agent_ids), dim=-1)

    def init_hidden(
        self,
        batch_size: int,
        n_agents: int | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return a zero hidden state with shape ``[B, N, hidden_dim]``."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if n_agents is not None and n_agents != self.n_agents:
            raise ValueError(
                f"This network was built for {self.n_agents} agents, "
                f"not {n_agents}."
            )
        parameter = self.input_layer.weight
        target_device = parameter.device if device is None else torch.device(device)
        return torch.zeros(
            batch_size,
            self.n_agents,
            self.hidden_dim,
            dtype=parameter.dtype,
            device=target_device,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one recurrent step.

        Args:
            inputs: ``[B, N, obs_dim + n_actions + n_agents]``.
            hidden: ``[B, N, hidden_dim]``.
        Returns:
            Q values ``[B, N, n_actions]`` and next hidden state
            ``[B, N, hidden_dim]``.
        """
        if inputs.ndim != 3 or inputs.shape[1:] != (
            self.n_agents,
            self.input_dim,
        ):
            raise ValueError(
                "inputs must have shape "
                f"[B, {self.n_agents}, {self.input_dim}], got "
                f"{tuple(inputs.shape)}."
            )
        expected_hidden = (inputs.shape[0], self.n_agents, self.hidden_dim)
        if hidden.shape != expected_hidden:
            raise ValueError(
                f"hidden must have shape {expected_hidden}, got "
                f"{tuple(hidden.shape)}."
            )

        batch_size = inputs.shape[0]
        flat_inputs = inputs.reshape(batch_size * self.n_agents, self.input_dim)
        flat_hidden = hidden.reshape(batch_size * self.n_agents, self.hidden_dim)
        encoded = self.activation(self.input_layer(flat_inputs))
        next_hidden = self.recurrent_layer(encoded, flat_hidden)
        q_values = self.output_layer(next_hidden)
        return (
            q_values.reshape(batch_size, self.n_agents, self.n_actions),
            next_hidden.reshape(batch_size, self.n_agents, self.hidden_dim),
        )

    def unroll(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a full sequence shaped ``[B, L, N, ...]``."""
        if obs.ndim != 4:
            raise ValueError("obs must have shape [B, L, N, obs_dim].")
        inputs = self.build_inputs(obs, previous_actions)
        batch_size, sequence_length = obs.shape[:2]
        if hidden is None:
            hidden = self.init_hidden(batch_size, device=obs.device)

        q_steps: list[torch.Tensor] = []
        for step in range(sequence_length):
            q_values, hidden = self(inputs[:, step], hidden)
            q_steps.append(q_values)
        return torch.stack(q_steps, dim=1), hidden


__all__ = ["RecurrentQAgent"]

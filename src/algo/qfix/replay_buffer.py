from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch


@dataclass(frozen=True)
class Episode:
    """One complete episode with observations at both ends of every step.

    Shapes are ``obs[T+1,N,O]``, ``states[T+1,S]``,
    ``avail_actions[T+1,N,A]``, ``actions[T,N]`` and ``[T]`` for rewards and
    the two boundary flags.
    """

    obs: torch.Tensor
    states: torch.Tensor
    avail_actions: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor

    def __post_init__(self) -> None:
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape [T, N].")
        length, n_agents = self.actions.shape
        if length < 1:
            raise ValueError("An Episode must contain at least one transition.")
        if self.obs.ndim != 3 or self.obs.shape[:2] != (length + 1, n_agents):
            raise ValueError("obs must have shape [T+1, N, obs_dim].")
        if self.states.ndim != 2 or self.states.shape[0] != length + 1:
            raise ValueError("states must have shape [T+1, state_dim].")
        if (
            self.avail_actions.ndim != 3
            or self.avail_actions.shape[:2] != (length + 1, n_agents)
        ):
            raise ValueError(
                "avail_actions must have shape [T+1, N, n_actions]."
            )
        for name, tensor in (
            ("rewards", self.rewards),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
        ):
            if tensor.shape != (length,):
                raise ValueError(f"{name} must have shape [T].")
        if self.actions.dtype != torch.long:
            raise ValueError("actions must use torch.long indices.")

    @property
    def length(self) -> int:
        return self.actions.shape[0]

    def to(self, device: torch.device | str) -> "Episode":
        return Episode(
            obs=self.obs.to(device),
            states=self.states.to(device),
            avail_actions=self.avail_actions.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            terminated=self.terminated.to(device),
            truncated=self.truncated.to(device),
        )

    def clone_to_cpu(self) -> "Episode":
        return Episode(
            obs=self.obs.detach().cpu().clone(),
            states=self.states.detach().cpu().clone(),
            avail_actions=self.avail_actions.detach().cpu().clone(),
            actions=self.actions.detach().cpu().clone(),
            rewards=self.rewards.detach().cpu().clone(),
            terminated=self.terminated.detach().cpu().clone(),
            truncated=self.truncated.detach().cpu().clone(),
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        cpu_episode = self.clone_to_cpu()
        return {
            "obs": cpu_episode.obs,
            "states": cpu_episode.states,
            "avail_actions": cpu_episode.avail_actions,
            "actions": cpu_episode.actions,
            "rewards": cpu_episode.rewards,
            "terminated": cpu_episode.terminated,
            "truncated": cpu_episode.truncated,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, torch.Tensor]) -> "Episode":
        return cls(
            obs=state["obs"],
            states=state["states"],
            avail_actions=state["avail_actions"],
            actions=state["actions"],
            rewards=state["rewards"],
            terminated=state["terminated"],
            truncated=state["truncated"],
        ).clone_to_cpu()


@dataclass(frozen=True)
class EpisodeBatch:
    """Padded episodes; ``filled[B,T]`` identifies real transitions."""

    obs: torch.Tensor
    states: torch.Tensor
    avail_actions: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    filled: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.actions.shape[0]

    @property
    def max_sequence_length(self) -> int:
        return self.actions.shape[1]

    def to(self, device: torch.device | str) -> "EpisodeBatch":
        return EpisodeBatch(
            obs=self.obs.to(device),
            states=self.states.to(device),
            avail_actions=self.avail_actions.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            terminated=self.terminated.to(device),
            truncated=self.truncated.to(device),
            filled=self.filled.to(device),
        )


class EpisodeReplayBuffer:
    """A fixed-capacity FIFO replay of complete episodes."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive.")
        self.capacity = capacity
        self.episodes: list[Episode] = []
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.episodes)

    def add(self, episode: Episode) -> None:
        self.episodes.append(episode.clone_to_cpu())
        if len(self.episodes) > self.capacity:
            del self.episodes[0]

    def sample(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
    ) -> EpisodeBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if batch_size > len(self.episodes):
            raise ValueError(
                f"Cannot sample {batch_size} episodes from {len(self.episodes)}."
            )
        episodes = self._rng.sample(self.episodes, batch_size)
        return collate_episodes(episodes).to(device)

    def clear(self) -> None:
        self.episodes.clear()

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "episodes": [episode.state_dict() for episode in self.episodes],
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        stored_capacity = int(state["capacity"])
        if stored_capacity != self.capacity:
            raise ValueError(
                "Replay capacity mismatch: checkpoint has "
                f"{stored_capacity}, buffer has {self.capacity}."
            )
        episodes = [
            Episode.from_state_dict(episode_state)
            for episode_state in state["episodes"]
        ]
        if len(episodes) > self.capacity:
            raise ValueError("Checkpoint contains more episodes than capacity.")
        self.episodes = episodes
        self._rng.setstate(state["rng_state"])


def collate_episodes(episodes: list[Episode]) -> EpisodeBatch:
    if not episodes:
        raise ValueError("At least one episode is required.")

    first = episodes[0]
    n_agents = first.actions.shape[1]
    obs_dim = first.obs.shape[-1]
    state_dim = first.states.shape[-1]
    n_actions = first.avail_actions.shape[-1]
    for episode in episodes[1:]:
        dimensions = (
            episode.actions.shape[1],
            episode.obs.shape[-1],
            episode.states.shape[-1],
            episode.avail_actions.shape[-1],
        )
        if dimensions != (n_agents, obs_dim, state_dim, n_actions):
            raise ValueError("All episodes in a batch must share dimensions.")

    batch_size = len(episodes)
    max_length = max(episode.length for episode in episodes)
    obs = torch.zeros(
        batch_size,
        max_length + 1,
        n_agents,
        obs_dim,
        dtype=first.obs.dtype,
    )
    states = torch.zeros(
        batch_size,
        max_length + 1,
        state_dim,
        dtype=first.states.dtype,
    )
    avail_actions = torch.zeros(
        batch_size,
        max_length + 1,
        n_agents,
        n_actions,
        dtype=first.avail_actions.dtype,
    )
    actions = torch.zeros(
        batch_size,
        max_length,
        n_agents,
        dtype=torch.long,
    )
    rewards = torch.zeros(
        batch_size,
        max_length,
        dtype=first.rewards.dtype,
    )
    terminated = torch.zeros(batch_size, max_length, dtype=torch.bool)
    truncated = torch.zeros(batch_size, max_length, dtype=torch.bool)
    filled = torch.zeros(batch_size, max_length, dtype=torch.bool)

    for batch_index, episode in enumerate(episodes):
        length = episode.length
        obs[batch_index, : length + 1] = episode.obs
        states[batch_index, : length + 1] = episode.states
        avail_actions[batch_index, : length + 1] = episode.avail_actions
        actions[batch_index, :length] = episode.actions
        rewards[batch_index, :length] = episode.rewards
        terminated[batch_index, :length] = episode.terminated.bool()
        truncated[batch_index, :length] = episode.truncated.bool()
        filled[batch_index, :length] = True

    return EpisodeBatch(
        obs=obs,
        states=states,
        avail_actions=avail_actions,
        actions=actions,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        filled=filled,
    )


__all__ = [
    "Episode",
    "EpisodeBatch",
    "EpisodeReplayBuffer",
    "collate_episodes",
]

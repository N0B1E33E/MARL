from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Episode:
    """One complete multi-agent episode before time padding.

    ``L`` is the episode length, ``N`` the number of agents, ``O`` the
    observation dimension, ``S`` the global-state dimension, and ``A`` the
    number of discrete actions.
    """

    obs: torch.Tensor
    states: torch.Tensor
    avail_actions: torch.Tensor
    previous_actions: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_normalized_values: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    active_masks: torch.Tensor

    @property
    def length(self) -> int:
        return self.obs.shape[0]


@dataclass(frozen=True)
class RolloutBatch:
    """A padded batch of complete episodes.

    Agent data use ``[B, T, N, ...]``. Global state and environment-level
    signals use ``[B, T, ...]``. ``filled_masks`` marks real timesteps and is
    false for time padding.
    """

    obs: torch.Tensor
    states: torch.Tensor
    avail_actions: torch.Tensor
    previous_actions: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_normalized_values: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    active_masks: torch.Tensor
    filled_masks: torch.Tensor

    def to(self, device: torch.device | str) -> "RolloutBatch":
        return RolloutBatch(
            obs=self.obs.to(device),
            states=self.states.to(device),
            avail_actions=self.avail_actions.to(device),
            previous_actions=self.previous_actions.to(device),
            actions=self.actions.to(device),
            old_log_probs=self.old_log_probs.to(device),
            old_normalized_values=self.old_normalized_values.to(device),
            values=self.values.to(device),
            next_values=self.next_values.to(device),
            rewards=self.rewards.to(device),
            terminated=self.terminated.to(device),
            truncated=self.truncated.to(device),
            active_masks=self.active_masks.to(device),
            filled_masks=self.filled_masks.to(device),
        )


_FLOAT_FIELDS = (
    "obs",
    "states",
    "avail_actions",
    "previous_actions",
    "old_log_probs",
    "old_normalized_values",
    "values",
    "next_values",
    "rewards",
)

_EPISODE_FIELDS = (
    "obs",
    "states",
    "avail_actions",
    "previous_actions",
    "actions",
    "old_log_probs",
    "old_normalized_values",
    "values",
    "next_values",
    "rewards",
    "terminated",
    "truncated",
    "active_masks",
)


class RolloutBuffer:
    def __init__(self) -> None:
        self.episodes: list[Episode] = []

    def add_episode(self, episode: Episode) -> None:
        self._validate_episode(episode)
        if self.episodes:
            self._validate_compatible(episode, self.episodes[0])

        stored_episode = Episode(
            **{
                name: getattr(episode, name).detach().cpu().clone()
                for name in _EPISODE_FIELDS
            }
        )
        self.episodes.append(stored_episode)

    def clear(self) -> None:
        self.episodes.clear()

    def __len__(self) -> int:
        return len(self.episodes)

    def to_batch(
        self,
        device: torch.device | str = "cpu",
    ) -> RolloutBatch:
        if not self.episodes:
            raise ValueError("Cannot create a rollout batch from an empty buffer.")

        first = self.episodes[0]
        batch_size = len(self.episodes)
        max_length = max(episode.length for episode in self.episodes)
        n_agents = first.obs.shape[1]
        obs_dim = first.obs.shape[2]
        state_dim = first.states.shape[1]
        n_actions = first.avail_actions.shape[2]

        obs = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            obs_dim,
            dtype=first.obs.dtype,
        )
        states = torch.zeros(
            batch_size,
            max_length,
            state_dim,
            dtype=first.states.dtype,
        )
        avail_actions = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            n_actions,
            dtype=first.avail_actions.dtype,
        )
        # A padded row still has one legal placeholder action, so a masked
        # categorical distribution never receives an all-zero availability row.
        avail_actions[..., 0] = 1
        previous_actions = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            n_actions,
            dtype=first.previous_actions.dtype,
        )
        actions = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=first.actions.dtype,
        )
        old_log_probs = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=first.old_log_probs.dtype,
        )
        old_normalized_values = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=first.old_normalized_values.dtype,
        )
        values = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=first.values.dtype,
        )
        next_values = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=first.next_values.dtype,
        )
        rewards = torch.zeros(
            batch_size,
            max_length,
            dtype=first.rewards.dtype,
        )
        terminated = torch.zeros(
            batch_size,
            max_length,
            dtype=torch.bool,
        )
        truncated = torch.zeros(
            batch_size,
            max_length,
            dtype=torch.bool,
        )
        active_masks = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=torch.bool,
        )
        filled_masks = torch.zeros(
            batch_size,
            max_length,
            n_agents,
            dtype=torch.bool,
        )

        for batch_index, episode in enumerate(self.episodes):
            length = episode.length
            obs[batch_index, :length].copy_(episode.obs)
            states[batch_index, :length].copy_(episode.states)
            avail_actions[batch_index, :length].copy_(episode.avail_actions)
            previous_actions[batch_index, :length].copy_(
                episode.previous_actions
            )
            actions[batch_index, :length].copy_(episode.actions)
            old_log_probs[batch_index, :length].copy_(episode.old_log_probs)
            old_normalized_values[batch_index, :length].copy_(
                episode.old_normalized_values
            )
            values[batch_index, :length].copy_(episode.values)
            next_values[batch_index, :length].copy_(episode.next_values)
            rewards[batch_index, :length].copy_(episode.rewards)
            terminated[batch_index, :length].copy_(episode.terminated)
            truncated[batch_index, :length].copy_(episode.truncated)
            active_masks[batch_index, :length].copy_(episode.active_masks)
            filled_masks[batch_index, :length] = True

        return RolloutBatch(
            obs=obs,
            states=states,
            avail_actions=avail_actions,
            previous_actions=previous_actions,
            actions=actions,
            old_log_probs=old_log_probs,
            old_normalized_values=old_normalized_values,
            values=values,
            next_values=next_values,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            active_masks=active_masks,
            filled_masks=filled_masks,
        ).to(device)

    @staticmethod
    def _validate_episode(episode: Episode) -> None:
        if not isinstance(episode, Episode):
            raise TypeError(
                f"episode must be an Episode, got {type(episode).__name__}."
            )

        for name in _EPISODE_FIELDS:
            value = getattr(episode, name)
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"episode.{name} must be a torch.Tensor, "
                    f"got {type(value).__name__}."
                )

        expected_ndim = {
            "obs": 3,
            "states": 2,
            "avail_actions": 3,
            "previous_actions": 3,
            "actions": 2,
            "old_log_probs": 2,
            "old_normalized_values": 2,
            "values": 2,
            "next_values": 2,
            "rewards": 1,
            "terminated": 1,
            "truncated": 1,
            "active_masks": 2,
        }
        for name, ndim in expected_ndim.items():
            actual_ndim = getattr(episode, name).ndim
            if actual_ndim != ndim:
                raise ValueError(
                    f"episode.{name} must have {ndim} dimensions, "
                    f"got shape {tuple(getattr(episode, name).shape)}."
                )

        length, n_agents, obs_dim = episode.obs.shape
        if length < 1 or n_agents < 1 or obs_dim < 1:
            raise ValueError(
                "episode.obs dimensions L, N, and O must all be positive, "
                f"got {tuple(episode.obs.shape)}."
            )
        if episode.states.shape[1] < 1:
            raise ValueError("episode.states must have a positive state dimension.")
        if episode.avail_actions.shape[2] < 1:
            raise ValueError(
                "episode.avail_actions must have a positive action dimension."
            )

        expected_shapes = {
            "states": (length, episode.states.shape[1]),
            "avail_actions": (
                length,
                n_agents,
                episode.avail_actions.shape[2],
            ),
            "previous_actions": (
                length,
                n_agents,
                episode.avail_actions.shape[2],
            ),
            "actions": (length, n_agents),
            "old_log_probs": (length, n_agents),
            "old_normalized_values": (length, n_agents),
            "values": (length, n_agents),
            "next_values": (length, n_agents),
            "rewards": (length,),
            "terminated": (length,),
            "truncated": (length,),
            "active_masks": (length, n_agents),
        }
        for name, shape in expected_shapes.items():
            actual_shape = tuple(getattr(episode, name).shape)
            if actual_shape != shape:
                raise ValueError(
                    f"episode.{name} must have shape {shape}, "
                    f"got {actual_shape}."
                )

        for name in _FLOAT_FIELDS:
            if not getattr(episode, name).is_floating_point():
                raise TypeError(f"episode.{name} must use a floating dtype.")
        if episode.actions.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError("episode.actions must use an integer dtype.")
        for name in ("terminated", "truncated", "active_masks"):
            if getattr(episode, name).dtype != torch.bool:
                raise TypeError(f"episode.{name} must use torch.bool.")

        if torch.any(episode.terminated & episode.truncated):
            raise ValueError(
                "A timestep cannot be both naturally terminated and truncated."
            )
        boundaries = episode.terminated | episode.truncated
        if torch.any(boundaries[:-1]):
            raise ValueError("An episode boundary may only occur at the final step.")
        if not bool(boundaries[-1].item()):
            raise ValueError(
                "A complete episode must terminate or truncate at its final step."
            )

    @staticmethod
    def _validate_compatible(episode: Episode, first: Episode) -> None:
        expected_tail_shapes = {
            name: tuple(getattr(first, name).shape[1:])
            for name in _EPISODE_FIELDS
        }
        for name, expected_shape in expected_tail_shapes.items():
            actual_shape = tuple(getattr(episode, name).shape[1:])
            if actual_shape != expected_shape:
                raise ValueError(
                    f"episode.{name} trailing shape must be {expected_shape}, "
                    f"got {actual_shape}."
                )

            expected_dtype = getattr(first, name).dtype
            actual_dtype = getattr(episode, name).dtype
            if actual_dtype != expected_dtype:
                raise TypeError(
                    f"episode.{name} dtype must be {expected_dtype}, "
                    f"got {actual_dtype}."
                )

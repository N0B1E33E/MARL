from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.algo.MAPPO_new.actor import Actor
from src.algo.MAPPO_new.buffer import Episode
from src.algo.MAPPO_new.critic import Critic
from src.algo.MAPPO_new.value_norm import ValueNorm
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep


class MAPPOEpisodeRunner:
    """Collect one complete recurrent MAPPO episode at a time."""

    def __init__(
        self,
        env: MultiAgentEnv,
        actor: Actor,
        critic: Critic,
        value_normalizer: ValueNorm,
        device: torch.device | str = "cpu",
    ) -> None:
        self.env = env
        self.actor = actor
        self.critic = critic
        self.value_normalizer = value_normalizer
        self.device = torch.device(device)
        self.env_info = env.get_env_info()

        actor_dimensions = (
            actor.obs_dim,
            actor.n_agents,
            actor.n_actions,
        )
        environment_actor_dimensions = (
            self.env_info.obs_dim,
            self.env_info.n_agents,
            self.env_info.n_actions,
        )
        if actor_dimensions != environment_actor_dimensions:
            raise ValueError(
                "MAPPO actor dimensions must match the environment "
                f"{environment_actor_dimensions}, got {actor_dimensions}."
            )

        critic_dimensions = (
            critic.state_dim,
            critic.obs_dim,
            critic.n_agents,
            critic.n_actions,
        )
        environment_critic_dimensions = (
            self.env_info.state_dim,
            self.env_info.obs_dim,
            self.env_info.n_agents,
            self.env_info.n_actions,
        )
        if critic_dimensions != environment_critic_dimensions:
            raise ValueError(
                "MAPPO critic dimensions must match the environment "
                f"{environment_critic_dimensions}, got "
                f"{critic_dimensions}."
            )

    def collect_episode(self) -> tuple[Episode, float, bool | None]:
        """Collect a complete episode, or propagate an environment failure.

        Transitions are committed to the returned ``Episode`` only after
        ``env.step`` succeeds.  If StarCraft II loses its protocol connection,
        the exception therefore unwinds this method and the local partial
        trajectory is discarded.
        """
        time_step = self.env.reset()
        hidden = self.actor.init_hidden(batch_size=1, device=self.device)
        self._validate_hidden(hidden)
        previous_actions = torch.zeros(
            (1, self.env_info.n_agents, self.env_info.n_actions),
            dtype=torch.float32,
            device=self.device,
        )

        observations: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        available_actions: list[torch.Tensor] = []
        stored_previous_actions: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        old_log_probs: list[torch.Tensor] = []
        old_normalized_values: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        next_values: list[torch.Tensor] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        active_masks: list[torch.Tensor] = []
        episode_return = 0.0

        while True:
            obs, state, avail_actions = self._snapshot_tensors(time_step)
            active_mask = self._active_mask(avail_actions)
            hidden = self._mask_hidden(hidden, active_mask)
            previous_actions = self._mask_previous_actions(
                previous_actions,
                active_mask,
            )

            with torch.no_grad():
                normalized_value = self.critic(
                    state.unsqueeze(0),
                    obs.unsqueeze(0),
                    avail_actions.unsqueeze(0),
                    active_mask.unsqueeze(0),
                )
                self._validate_agent_matrix(
                    normalized_value,
                    "critic normalized values",
                )
                raw_value = self.value_normalizer.denormalize(
                    normalized_value
                )
                self._validate_agent_matrix(raw_value, "critic raw values")

                (
                    selected_actions,
                    selected_log_probs,
                    next_hidden,
                ) = self.actor.select_action(
                    obs.unsqueeze(0),
                    previous_actions,
                    hidden,
                    avail_actions.unsqueeze(0),
                )

            self._validate_actor_outputs(
                selected_actions,
                selected_log_probs,
                next_hidden,
            )

            # Do not append anything before step succeeds.  A protocol error
            # must never expose a partially collected episode to the learner.
            next_time_step = self.env.step(
                selected_actions.squeeze(0)
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            self._validate_done_flags(next_time_step)

            if next_time_step.terminated:
                raw_next_value = torch.zeros_like(raw_value)
                next_active_mask = None
            else:
                (
                    next_obs,
                    next_state,
                    next_avail_actions,
                ) = self._snapshot_tensors(next_time_step)
                next_active_mask = self._active_mask(next_avail_actions)
                with torch.no_grad():
                    next_normalized_value = self.critic(
                        next_state.unsqueeze(0),
                        next_obs.unsqueeze(0),
                        next_avail_actions.unsqueeze(0),
                        next_active_mask.unsqueeze(0),
                    )
                    self._validate_agent_matrix(
                        next_normalized_value,
                        "critic next normalized values",
                    )
                    raw_next_value = self.value_normalizer.denormalize(
                        next_normalized_value
                    )
                    self._validate_agent_matrix(
                        raw_next_value,
                        "critic next raw values",
                    )

            observations.append(self._cpu_copy(obs))
            states.append(self._cpu_copy(state))
            available_actions.append(self._cpu_copy(avail_actions))
            stored_previous_actions.append(
                self._cpu_copy(previous_actions.squeeze(0))
            )
            actions.append(self._cpu_copy(selected_actions.squeeze(0)))
            old_log_probs.append(
                self._cpu_copy(selected_log_probs.squeeze(0))
            )
            old_normalized_values.append(
                self._cpu_copy(normalized_value.squeeze(0))
            )
            values.append(self._cpu_copy(raw_value.squeeze(0)))
            next_values.append(
                self._cpu_copy(raw_next_value.squeeze(0))
            )
            active_masks.append(self._cpu_copy(active_mask))
            rewards.append(float(next_time_step.reward))
            terminated.append(bool(next_time_step.terminated))
            truncated.append(bool(next_time_step.truncated))
            episode_return += float(next_time_step.reward)

            episode_finished = (
                next_time_step.terminated or next_time_step.truncated
            )
            if episode_finished:
                episode = Episode(
                    obs=torch.stack(observations),
                    states=torch.stack(states),
                    avail_actions=torch.stack(available_actions),
                    previous_actions=torch.stack(stored_previous_actions),
                    actions=torch.stack(actions),
                    old_log_probs=torch.stack(old_log_probs),
                    old_normalized_values=torch.stack(
                        old_normalized_values
                    ),
                    values=torch.stack(values),
                    next_values=torch.stack(next_values),
                    rewards=torch.tensor(rewards, dtype=torch.float32),
                    terminated=torch.tensor(terminated, dtype=torch.bool),
                    truncated=torch.tensor(truncated, dtype=torch.bool),
                    active_masks=torch.stack(active_masks),
                )
                battle_won = next_time_step.info.get("battle_won")
                if battle_won is not None:
                    battle_won = bool(battle_won)
                return episode, episode_return, battle_won

            if len(actions) >= self.env_info.episode_limit:
                raise RuntimeError(
                    "Environment exceeded episode_limit without reporting "
                    "terminated or truncated."
                )

            assert next_active_mask is not None
            hidden = self._mask_hidden(next_hidden, next_active_mask)
            previous_actions = F.one_hot(
                selected_actions,
                num_classes=self.env_info.n_actions,
            ).to(dtype=torch.float32, device=self.device)
            previous_actions = self._mask_previous_actions(
                previous_actions,
                next_active_mask,
            )
            time_step = next_time_step

    def _snapshot_tensors(
        self,
        time_step: TimeStep,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(
            time_step.obs,
            dtype=torch.float32,
            device=self.device,
        ).clone()
        state = torch.as_tensor(
            time_step.state,
            dtype=torch.float32,
            device=self.device,
        ).clone()
        avail_actions = torch.as_tensor(
            time_step.avail_actions,
            dtype=torch.float32,
            device=self.device,
        ).clone()

        expected_obs_shape = (
            self.env_info.n_agents,
            self.env_info.obs_dim,
        )
        expected_state_shape = (self.env_info.state_dim,)
        expected_avail_shape = (
            self.env_info.n_agents,
            self.env_info.n_actions,
        )
        if tuple(obs.shape) != expected_obs_shape:
            raise ValueError(
                f"Observation shape must be {expected_obs_shape}, got "
                f"{tuple(obs.shape)}."
            )
        if tuple(state.shape) != expected_state_shape:
            raise ValueError(
                f"State shape must be {expected_state_shape}, got "
                f"{tuple(state.shape)}."
            )
        if tuple(avail_actions.shape) != expected_avail_shape:
            raise ValueError(
                "Available-action shape must be "
                f"{expected_avail_shape}, got {tuple(avail_actions.shape)}."
            )
        if not torch.all(avail_actions.any(dim=-1)):
            raise ValueError(
                "Every acting agent row must contain at least one available "
                "action; inactive SMAC agents must expose action 0 (no-op)."
            )
        return obs, state, avail_actions

    @staticmethod
    def _active_mask(avail_actions: torch.Tensor) -> torch.Tensor:
        # SMAC reserves action 0 for no-op.  An agent with no available action
        # beyond no-op is dead/inactive even though its row is still valid for
        # categorical action selection.
        return avail_actions[..., 1:].to(dtype=torch.bool).any(dim=-1)

    @staticmethod
    def _cpu_copy(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().cpu().clone()

    def _validate_hidden(self, hidden: torch.Tensor) -> None:
        expected_prefix = (1, self.env_info.n_agents)
        if hidden.ndim != 3 or tuple(hidden.shape[:2]) != expected_prefix:
            raise ValueError(
                "Actor hidden state must have shape [1, n_agents, H], "
                f"got {tuple(hidden.shape)}."
            )

    def _validate_agent_matrix(
        self,
        tensor: torch.Tensor,
        name: str,
    ) -> None:
        expected_shape = (1, self.env_info.n_agents)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got "
                f"{tuple(tensor.shape)}."
            )

    def _validate_actor_outputs(
        self,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        next_hidden: torch.Tensor,
    ) -> None:
        self._validate_agent_matrix(actions, "Actor actions")
        self._validate_agent_matrix(log_probs, "Actor log probabilities")
        if actions.dtype != torch.long:
            raise TypeError(
                "Actor actions must use torch.long, got "
                f"{actions.dtype}."
            )
        self._validate_hidden(next_hidden)

    @staticmethod
    def _validate_done_flags(time_step: TimeStep) -> None:
        if time_step.terminated and time_step.truncated:
            raise ValueError(
                "An environment transition cannot be both terminated and "
                "truncated."
            )

    @staticmethod
    def _mask_hidden(
        hidden: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        return hidden * active_mask.unsqueeze(0).unsqueeze(-1).to(
            dtype=hidden.dtype
        )

    @staticmethod
    def _mask_previous_actions(
        previous_actions: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        return previous_actions * active_mask.unsqueeze(0).unsqueeze(-1).to(
            dtype=previous_actions.dtype
        )


class MAPPOGreedyEpisodeRunner:
    """Evaluate a recurrent MAPPO actor with deterministic greedy actions."""

    def __init__(
        self,
        env: MultiAgentEnv,
        actor: Actor,
        device: torch.device | str = "cpu",
    ) -> None:
        self.env = env
        self.actor = actor
        self.device = torch.device(device)
        self.env_info = env.get_env_info()

        actor_dimensions = (
            actor.obs_dim,
            actor.n_agents,
            actor.n_actions,
        )
        environment_dimensions = (
            self.env_info.obs_dim,
            self.env_info.n_agents,
            self.env_info.n_actions,
        )
        if actor_dimensions != environment_dimensions:
            raise ValueError(
                "MAPPO actor dimensions must match the environment "
                f"{environment_dimensions}, got {actor_dimensions}."
            )

    def collect_episode(self) -> tuple[float, bool | None]:
        time_step = self.env.reset()
        hidden = self.actor.init_hidden(batch_size=1, device=self.device)
        previous_actions = torch.zeros(
            (1, self.env_info.n_agents, self.env_info.n_actions),
            dtype=torch.float32,
            device=self.device,
        )
        episode_return = 0.0
        episode_steps = 0

        while True:
            obs, _, avail_actions = self._snapshot_tensors(time_step)
            active_mask = MAPPOEpisodeRunner._active_mask(avail_actions)
            hidden = MAPPOEpisodeRunner._mask_hidden(hidden, active_mask)
            previous_actions = MAPPOEpisodeRunner._mask_previous_actions(
                previous_actions,
                active_mask,
            )

            with torch.no_grad():
                (
                    selected_actions,
                    _,
                    next_hidden,
                ) = self.actor.greedy_action(
                    obs.unsqueeze(0),
                    previous_actions,
                    hidden,
                    avail_actions.unsqueeze(0),
                )

            expected_actions_shape = (1, self.env_info.n_agents)
            if tuple(selected_actions.shape) != expected_actions_shape:
                raise ValueError(
                    "Actor greedy actions must have shape "
                    f"{expected_actions_shape}, got "
                    f"{tuple(selected_actions.shape)}."
                )
            if selected_actions.dtype != torch.long:
                raise TypeError(
                    "Actor greedy actions must use torch.long, got "
                    f"{selected_actions.dtype}."
                )
            if (
                next_hidden.ndim != 3
                or tuple(next_hidden.shape[:2])
                != (1, self.env_info.n_agents)
            ):
                raise ValueError(
                    "Actor hidden state must have shape [1, n_agents, H], "
                    f"got {tuple(next_hidden.shape)}."
                )

            next_time_step = self.env.step(
                selected_actions.squeeze(0)
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            MAPPOEpisodeRunner._validate_done_flags(next_time_step)
            episode_return += float(next_time_step.reward)
            episode_steps += 1

            if next_time_step.terminated or next_time_step.truncated:
                battle_won = next_time_step.info.get("battle_won")
                if battle_won is not None:
                    battle_won = bool(battle_won)
                return episode_return, battle_won

            if episode_steps >= self.env_info.episode_limit:
                raise RuntimeError(
                    "Environment exceeded episode_limit without reporting "
                    "terminated or truncated."
                )

            _, _, next_avail_actions = self._snapshot_tensors(next_time_step)
            next_active_mask = MAPPOEpisodeRunner._active_mask(
                next_avail_actions
            )
            hidden = MAPPOEpisodeRunner._mask_hidden(
                next_hidden,
                next_active_mask,
            )
            previous_actions = F.one_hot(
                selected_actions,
                num_classes=self.env_info.n_actions,
            ).to(dtype=torch.float32, device=self.device)
            previous_actions = MAPPOEpisodeRunner._mask_previous_actions(
                previous_actions,
                next_active_mask,
            )
            time_step = next_time_step

    def _snapshot_tensors(
        self,
        time_step: TimeStep,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Reuse the exact training-runner shape and no-op checks without
        # constructing a critic or value normalizer.
        obs = torch.as_tensor(
            time_step.obs,
            dtype=torch.float32,
            device=self.device,
        ).clone()
        state = torch.as_tensor(
            time_step.state,
            dtype=torch.float32,
            device=self.device,
        ).clone()
        avail_actions = torch.as_tensor(
            time_step.avail_actions,
            dtype=torch.float32,
            device=self.device,
        ).clone()

        expected_obs_shape = (
            self.env_info.n_agents,
            self.env_info.obs_dim,
        )
        expected_state_shape = (self.env_info.state_dim,)
        expected_avail_shape = (
            self.env_info.n_agents,
            self.env_info.n_actions,
        )
        if tuple(obs.shape) != expected_obs_shape:
            raise ValueError(
                f"Observation shape must be {expected_obs_shape}, got "
                f"{tuple(obs.shape)}."
            )
        if tuple(state.shape) != expected_state_shape:
            raise ValueError(
                f"State shape must be {expected_state_shape}, got "
                f"{tuple(state.shape)}."
            )
        if tuple(avail_actions.shape) != expected_avail_shape:
            raise ValueError(
                "Available-action shape must be "
                f"{expected_avail_shape}, got {tuple(avail_actions.shape)}."
            )
        if not torch.all(avail_actions.any(dim=-1)):
            raise ValueError(
                "Every acting agent row must contain at least one available "
                "action; inactive SMAC agents must expose action 0 (no-op)."
            )
        return obs, state, avail_actions

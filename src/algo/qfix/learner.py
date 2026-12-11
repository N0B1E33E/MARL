from __future__ import annotations

from copy import deepcopy
from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam

from .agent import RecurrentQAgent
from .mixer import QPlusFixSumMixer
from .replay_buffer import EpisodeBatch


def build_td_lambda_targets(
    rewards: torch.Tensor,
    target_next_values: torch.Tensor,
    terminated: torch.Tensor,
    filled: torch.Tensor,
    gamma: float = 0.99,
    td_lambda: float = 0.6,
) -> torch.Tensor:
    """Build padded TD(lambda) targets with truncation bootstrap semantics.

    ``terminated=True`` is the only boundary that removes the bootstrap.
    A time-limit truncation must therefore be represented by
    ``terminated=False``; its final target retains ``target_next_values``.
    """
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [B, T].")
    if target_next_values.shape != rewards.shape:
        raise ValueError("target_next_values must match rewards.")
    if terminated.shape != rewards.shape or filled.shape != rewards.shape:
        raise ValueError("terminated and filled must match rewards.")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1].")
    if not 0.0 <= td_lambda <= 1.0:
        raise ValueError("td_lambda must be in [0, 1].")
    if torch.any(filled[:, 1:].bool() & ~filled[:, :-1].bool()):
        raise ValueError("filled must be a contiguous prefix in every episode.")

    targets = torch.zeros_like(target_next_values)
    running_return = torch.zeros_like(rewards[:, 0])
    filled_bool = filled.bool()
    for step in range(rewards.shape[1] - 1, -1, -1):
        has_valid_successor = (
            filled_bool[:, step + 1]
            if step + 1 < rewards.shape[1]
            else torch.zeros_like(filled_bool[:, step])
        )
        lambda_bootstrap = (
            (1.0 - td_lambda) * target_next_values[:, step]
            + td_lambda * running_return
        )
        bootstrap = torch.where(
            has_valid_successor,
            lambda_bootstrap,
            target_next_values[:, step],
        )
        continues = 1.0 - terminated[:, step].to(rewards.dtype)
        current_return = rewards[:, step] + gamma * continues * bootstrap
        current_return = torch.where(
            filled_bool[:, step],
            current_return,
            torch.zeros_like(current_return),
        )
        targets[:, step] = current_return
        running_return = current_return

    return targets


class QFIXLearner:
    """Double-Q recurrent learner for Q+FIX-sum."""

    def __init__(
        self,
        agent: RecurrentQAgent,
        mixer: QPlusFixSumMixer,
        device: torch.device | str = "cpu",
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        td_lambda: float = 0.6,
        max_grad_norm: float = 10.0,
        target_update_interval_episodes: int = 200,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if not 0.0 <= td_lambda <= 1.0:
            raise ValueError("td_lambda must be in [0, 1].")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")
        if target_update_interval_episodes < 1:
            raise ValueError(
                "target_update_interval_episodes must be positive."
            )
        if (
            agent.n_agents != mixer.n_agents
            or agent.n_actions != mixer.n_actions
        ):
            raise ValueError("Agent and mixer dimensions do not match.")

        self.device = torch.device(device)
        self.agent = agent.to(self.device)
        self.mixer = mixer.to(self.device)
        self.target_agent = deepcopy(self.agent).to(self.device)
        self.target_mixer = deepcopy(self.mixer).to(self.device)
        self.target_agent.requires_grad_(False)
        self.target_mixer.requires_grad_(False)

        self.gamma = gamma
        self.td_lambda = td_lambda
        self.max_grad_norm = max_grad_norm
        self.target_update_interval_episodes = (
            target_update_interval_episodes
        )
        self.completed_updates = 0
        self.last_target_update_episode = 0

        self._trainable_parameters = list(
            chain(self.agent.parameters(), self.mixer.parameters())
        )
        self.optimizer = Adam(
            self._trainable_parameters,
            lr=learning_rate,
        )

    def hard_update_targets(self) -> None:
        self.target_agent.load_state_dict(self.agent.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def update(
        self,
        batch: EpisodeBatch,
        episode_count: int,
    ) -> dict[str, float]:
        if episode_count < 1:
            raise ValueError("episode_count must be positive.")
        if episode_count < self.last_target_update_episode:
            raise ValueError(
                "episode_count cannot move backwards relative to the "
                "last target update."
            )
        batch = batch.to(self.device)
        self.agent.train()
        self.mixer.train()
        self.target_agent.eval()
        self.target_mixer.eval()

        batch_size, max_length, n_agents = batch.actions.shape
        if n_agents != self.agent.n_agents:
            raise ValueError("Batch agent count does not match the learner.")
        if batch.obs.shape[:3] != (batch_size, max_length + 1, n_agents):
            raise ValueError("Batch obs must have shape [B, T+1, N, obs_dim].")
        self._validate_available_actions(batch)

        previous_actions = self._previous_actions(batch.actions, batch.obs.dtype)
        online_q_values, _ = self.agent.unroll(batch.obs, previous_actions)
        with torch.no_grad():
            target_q_values, _ = self.target_agent.unroll(
                batch.obs,
                previous_actions,
            )

        current_q_values = online_q_values[:, :-1]
        current_chosen_qs = current_q_values.gather(
            dim=-1,
            index=batch.actions.unsqueeze(-1),
        ).squeeze(-1)
        current_masked_qs = self._mask_unavailable(
            current_q_values,
            batch.avail_actions[:, :-1],
        )
        current_max_qs = current_masked_qs.max(dim=-1).values
        current_actions_onehot = F.one_hot(
            batch.actions,
            num_classes=self.agent.n_actions,
        ).to(current_q_values.dtype)
        current_joint_q = self.mixer(
            current_chosen_qs,
            current_max_qs,
            batch.states[:, :-1],
            current_actions_onehot,
        )

        with torch.no_grad():
            next_avail_actions = batch.avail_actions[:, 1:]
            online_next_qs = self._mask_unavailable(
                online_q_values[:, 1:],
                next_avail_actions,
            )
            double_q_actions = online_next_qs.argmax(dim=-1)
            target_next_qs = target_q_values[:, 1:]
            target_chosen_qs = target_next_qs.gather(
                dim=-1,
                index=double_q_actions.unsqueeze(-1),
            ).squeeze(-1)
            target_masked_qs = self._mask_unavailable(
                target_next_qs,
                next_avail_actions,
            )
            target_max_qs = target_masked_qs.max(dim=-1).values
            double_q_actions_onehot = F.one_hot(
                double_q_actions,
                num_classes=self.agent.n_actions,
            ).to(target_next_qs.dtype)
            target_joint_q = self.target_mixer(
                target_chosen_qs,
                target_max_qs,
                batch.states[:, 1:],
                double_q_actions_onehot,
            )
            td_targets = build_td_lambda_targets(
                rewards=batch.rewards,
                target_next_values=target_joint_q,
                terminated=batch.terminated,
                filled=batch.filled,
                gamma=self.gamma,
                td_lambda=self.td_lambda,
            )

        mask = batch.filled.to(current_joint_q.dtype)
        td_error = current_joint_q - td_targets
        loss = 0.5 * (td_error.square() * mask).sum() / mask.sum()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = clip_grad_norm_(
            self._trainable_parameters,
            self.max_grad_norm,
        )
        self.optimizer.step()

        self.completed_updates += 1
        target_updated = (
            episode_count - self.last_target_update_episode
            >= self.target_update_interval_episodes
        )
        if target_updated:
            self.hard_update_targets()
            self.last_target_update_episode = episode_count

        valid_count = mask.sum()
        return {
            "loss": float(loss.detach()),
            "td_error_abs": float(
                (td_error.detach().abs() * mask).sum() / valid_count
            ),
            "q_mean": float(
                (current_joint_q.detach() * mask).sum() / valid_count
            ),
            "target_mean": float((td_targets * mask).sum() / valid_count),
            "grad_norm": float(grad_norm),
            "target_updated": float(target_updated),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent.state_dict(),
            "mixer": self.mixer.state_dict(),
            "target_agent": self.target_agent.state_dict(),
            "target_mixer": self.target_mixer.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "completed_updates": self.completed_updates,
            "last_target_update_episode": (
                self.last_target_update_episode
            ),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.agent.load_state_dict(state["agent"])
        self.mixer.load_state_dict(state["mixer"])
        self.target_agent.load_state_dict(state["target_agent"])
        self.target_mixer.load_state_dict(state["target_mixer"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.completed_updates = int(state["completed_updates"])
        self.last_target_update_episode = int(
            state["last_target_update_episode"]
        )
        for optimizer_state in self.optimizer.state.values():
            for key, value in optimizer_state.items():
                if isinstance(value, torch.Tensor):
                    optimizer_state[key] = value.to(self.device)

    def _previous_actions(
        self,
        actions: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch_size, max_length, n_agents = actions.shape
        previous_actions = torch.zeros(
            batch_size,
            max_length + 1,
            n_agents,
            self.agent.n_actions,
            dtype=dtype,
            device=actions.device,
        )
        previous_actions[:, 1:] = F.one_hot(
            actions,
            num_classes=self.agent.n_actions,
        ).to(dtype)
        return previous_actions

    @staticmethod
    def _mask_unavailable(
        q_values: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> torch.Tensor:
        available = avail_actions.bool()
        no_actions_reported = ~available.any(dim=-1, keepdim=True)
        effective_available = available | no_actions_reported
        return q_values.masked_fill(~effective_available, -1e9)

    @staticmethod
    def _validate_available_actions(batch: EpisodeBatch) -> None:
        current_has_action = batch.avail_actions[:, :-1].bool().any(dim=-1)
        current_required = batch.filled.bool().unsqueeze(-1)
        if torch.any(current_required & ~current_has_action):
            raise ValueError(
                "Each filled transition must report at least one current "
                "available action per agent."
             )
 
        next_has_action = batch.avail_actions[:, 1:].bool().any(dim=-1)
        next_required = (
            batch.filled.bool() & ~batch.terminated.bool()
        ).unsqueeze(-1)
        if torch.any(next_required & ~next_has_action):
            raise ValueError(
                "Each non-terminal next state, including a truncated state, "
                "must report at least one available action per agent."
            )


__all__ = ["QFIXLearner", "build_td_lambda_targets"]

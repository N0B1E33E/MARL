from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam

from .actor import Actor
from .buffer import RolloutBatch
from .critic import Critic
from .gae import compute_gae
from .value_norm import ValueNorm


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape != mask.shape:
        raise ValueError(
            "values and mask must have identical shapes, got "
            f"{tuple(values.shape)} and {tuple(mask.shape)}."
        )
    selected = values[mask.to(dtype=torch.bool)]
    if selected.numel() == 0:
        raise ValueError("Cannot reduce a tensor with an empty mask.")
    return selected.mean()


def _require_finite(
    name: str,
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> None:
    selected = values if mask is None else values[mask.to(dtype=torch.bool)]
    if selected.numel() == 0:
        raise ValueError(f"Cannot validate {name} with an empty mask.")
    if not bool(torch.isfinite(selected).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _normalize_advantages(
    advantages: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    selected = advantages[mask.to(dtype=torch.bool)].to(dtype=torch.float64)
    if selected.numel() == 0:
        raise ValueError("Cannot normalize advantages with an empty mask.")
    if not bool(torch.isfinite(selected).all().item()):
        raise ValueError("Advantages must contain only finite values.")

    mean = selected.mean()
    variance = selected.var(unbiased=False)
    normalized_selected = (selected - mean) / torch.sqrt(variance + 1e-8)
    if not bool(torch.isfinite(normalized_selected).all().item()):
        raise ValueError("Normalized advantages must contain only finite values.")

    normalized = torch.zeros_like(advantages)
    normalized[mask.to(dtype=torch.bool)] = normalized_selected.to(
        dtype=advantages.dtype
    )
    return normalized


def _huber_loss(error: torch.Tensor, delta: float) -> torch.Tensor:
    absolute_error = error.abs()
    quadratic = torch.minimum(
        absolute_error,
        torch.full_like(absolute_error, delta),
    )
    linear = absolute_error - quadratic
    return 0.5 * quadratic.square() + delta * linear


class MAPPO:
    """Recurrent MAPPO learner with centralized per-agent values."""

    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        value_normalizer: ValueNorm | None = None,
        actor_lr: float = 5e-4,
        critic_lr: float = 5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        value_coef: float = 1.0,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 10.0,
        update_epochs: int = 5,
        huber_delta: float = 10.0,
        rescale_critic_optimizer_state: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if actor_lr <= 0.0 or critic_lr <= 0.0:
            raise ValueError("actor_lr and critic_lr must be positive.")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1].")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1].")
        if not 0.0 < clip_coef < 1.0:
            raise ValueError("clip_coef must be in (0, 1).")
        if value_coef <= 0.0:
            raise ValueError("value_coef must be positive.")
        if entropy_coef < 0.0:
            raise ValueError("entropy_coef cannot be negative.")
        if max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive.")
        if update_epochs < 1:
            raise ValueError("update_epochs must be at least 1.")
        if huber_delta <= 0.0:
            raise ValueError("huber_delta must be positive.")

        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.value_normalizer = (
            value_normalizer if value_normalizer is not None else ValueNorm()
        ).to(self.device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.huber_delta = huber_delta
        self.rescale_critic_optimizer_state = (
            rescale_critic_optimizer_state
        )
        self.completed_updates = 0

        self.actor_optimizer = Adam(
            self.actor.parameters(), lr=actor_lr, eps=1e-5
        )
        self.critic_optimizer = Adam(
            self.critic.parameters(), lr=critic_lr, eps=1e-5
        )

    @torch.no_grad()
    def _update_value_normalizer(
        self,
        returns: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        output_layer = self.critic.output_layer
        old_mean, old_standard_deviation = self.value_normalizer.statistics(
            output_layer.weight
        )
        self.value_normalizer.update(returns, mask)
        new_mean, new_standard_deviation = self.value_normalizer.statistics(
            output_layer.weight
        )
        scale = self.critic.rescale_output_for_popart(
            old_mean=old_mean,
            old_standard_deviation=old_standard_deviation,
            new_mean=new_mean,
            new_standard_deviation=new_standard_deviation,
        )

        if self.rescale_critic_optimizer_state:
            scale_squared = scale.square()
            for parameter in (output_layer.weight, output_layer.bias):
                optimizer_state = self.critic_optimizer.state.get(parameter)
                if optimizer_state:
                    optimizer_state["exp_avg"].mul_(scale)
                    optimizer_state["exp_avg_sq"].mul_(scale_squared)

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        batch = batch.to(self.device)
        filled_mask = batch.filled_masks
        time_mask = filled_mask.all(dim=-1)
        policy_mask = filled_mask & batch.active_masks
        value_mask = filled_mask
        _require_finite("Observations", batch.obs, filled_mask)
        _require_finite("States", batch.states, time_mask)
        _require_finite("Available actions", batch.avail_actions, filled_mask)
        _require_finite(
            "Previous actions",
            batch.previous_actions,
            filled_mask,
        )
        _require_finite("Rewards", batch.rewards, time_mask)
        _require_finite("Values", batch.values, filled_mask)
        _require_finite("Next values", batch.next_values, filled_mask)
        _require_finite("Old log probabilities", batch.old_log_probs, filled_mask)
        _require_finite(
            "Old normalized values",
            batch.old_normalized_values,
            filled_mask,
        )

        advantages, returns = compute_gae(
            rewards=batch.rewards,
            values=batch.values,
            next_values=batch.next_values,
            terminated=batch.terminated,
            truncated=batch.truncated,
            filled_masks=batch.filled_masks,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        policy_mask_float = policy_mask.to(dtype=advantages.dtype)
        _require_finite("Advantages", advantages, policy_mask)
        _require_finite("Returns", returns, value_mask)
        normalized_advantages = _normalize_advantages(
            advantages,
            policy_mask,
        )

        metric_totals = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "policy_clip_fraction": 0.0,
            "value_clip_fraction": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
        }
        for _ in range(self.update_epochs):
            new_log_probs, entropy = self.actor.evaluate_sequence(
                obs=batch.obs,
                previous_actions=batch.previous_actions,
                avail_actions=batch.avail_actions,
                actions=batch.actions,
                initial_hidden=self.actor.init_hidden(
                    batch_size=batch.obs.shape[0],
                    device=self.device,
                ),
                filled_masks=batch.filled_masks,
                active_masks=batch.active_masks,
            )
            _require_finite("New log probabilities", new_log_probs, policy_mask)
            _require_finite("Policy entropy", entropy, policy_mask)
            log_ratio = new_log_probs - batch.old_log_probs
            _require_finite("Policy log ratios", log_ratio, policy_mask)
            ratio = log_ratio.exp()
            _require_finite("Policy ratios", ratio, policy_mask)
            unclipped_objective = ratio * normalized_advantages
            clipped_objective = torch.clamp(
                ratio,
                1.0 - self.clip_coef,
                1.0 + self.clip_coef,
            ) * normalized_advantages
            actor_loss = -_masked_mean(
                torch.minimum(unclipped_objective, clipped_objective),
                policy_mask_float,
            )
            entropy_mean = _masked_mean(entropy, policy_mask_float)
            actor_objective = actor_loss - self.entropy_coef * entropy_mean
            _require_finite("Actor objective", actor_objective)

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_objective.backward()
            actor_grad_norm = clip_grad_norm_(
                self.actor.parameters(),
                self.max_grad_norm,
                error_if_nonfinite=True,
            )
            self.actor_optimizer.step()

            # Match the official ValueNorm update location: each PPO epoch
            # updates the EMA from the value targets used by that epoch.
            # PopArt then rescales the critic head so the raw predictions do
            # not move solely because normalization coordinates changed.
            self._update_value_normalizer(returns, value_mask)
            normalized_returns = self.value_normalizer.normalize(returns)
            normalized_old_values = self.value_normalizer.normalize(
                batch.values
            )
            _require_finite(
                "Normalized returns",
                normalized_returns,
                value_mask,
            )
            _require_finite(
                "Normalized old values",
                normalized_old_values,
                value_mask,
            )

            normalized_values = self.critic(
                states=batch.states,
                obs=batch.obs,
                avail_actions=batch.avail_actions,
                active_masks=batch.active_masks,
            )
            _require_finite(
                "Normalized critic values",
                normalized_values,
                value_mask,
            )
            # The rollout values were recorded under the previous ValueNorm
            # coordinates. PopArt preserves their raw meaning, so clipping
            # must use those same raw values expressed in the new coordinates.
            clipped_values = normalized_old_values + torch.clamp(
                normalized_values - normalized_old_values,
                -self.clip_coef,
                self.clip_coef,
            )
            value_loss = torch.maximum(
                _huber_loss(
                    normalized_values - normalized_returns,
                    self.huber_delta,
                ),
                _huber_loss(
                    clipped_values - normalized_returns,
                    self.huber_delta,
                ),
            )
            value_mask_float = value_mask.to(dtype=value_loss.dtype)
            critic_loss = _masked_mean(value_loss, value_mask_float)
            critic_objective = self.value_coef * critic_loss
            _require_finite("Critic objective", critic_objective)

            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_objective.backward()
            critic_grad_norm = clip_grad_norm_(
                self.critic.parameters(),
                self.max_grad_norm,
                error_if_nonfinite=True,
            )
            self.critic_optimizer.step()

            with torch.no_grad():
                approximate_kl = _masked_mean(
                    (ratio - 1.0) - log_ratio, policy_mask_float
                )
                policy_clip_fraction = _masked_mean(
                    ((ratio - 1.0).abs() > self.clip_coef).to(
                        dtype=ratio.dtype
                    ),
                    policy_mask_float,
                )
                value_clip_fraction = _masked_mean(
                    (
                        (normalized_values - normalized_old_values).abs()
                        > self.clip_coef
                    ).to(dtype=normalized_values.dtype),
                    value_mask_float,
                )

            metric_totals["actor_loss"] += actor_loss.detach().item()
            metric_totals["critic_loss"] += critic_loss.detach().item()
            metric_totals["entropy"] += entropy_mean.detach().item()
            metric_totals["approx_kl"] += approximate_kl.item()
            metric_totals["policy_clip_fraction"] += policy_clip_fraction.item()
            metric_totals["value_clip_fraction"] += value_clip_fraction.item()
            metric_totals["actor_grad_norm"] += float(actor_grad_norm)
            metric_totals["critic_grad_norm"] += float(critic_grad_norm)

        with torch.no_grad():
            final_normalized_values = self.critic(
                states=batch.states,
                obs=batch.obs,
                avail_actions=batch.avail_actions,
                active_masks=batch.active_masks,
            )
            raw_predictions = self.value_normalizer.denormalize(
                final_normalized_values
            )
            _require_finite(
                "Final critic predictions",
                raw_predictions,
                value_mask,
            )
            selected_returns = returns[value_mask].to(dtype=torch.float64)
            selected_predictions = raw_predictions[value_mask].to(
                dtype=torch.float64
            )
            return_variance = selected_returns.var(unbiased=False)
            if return_variance.item() > 0.0:
                explained_variance_value = (
                    1.0
                    - (selected_returns - selected_predictions).var(
                        unbiased=False
                    )
                    / return_variance
                ).item()
            else:
                explained_variance_value = 0.0

        self.completed_updates += 1
        metrics = {
            name: total / self.update_epochs
            for name, total in metric_totals.items()
        }
        metrics["loss"] = (
            metrics["actor_loss"]
            + self.value_coef * metrics["critic_loss"]
            - self.entropy_coef * metrics["entropy"]
        )
        metrics["explained_variance"] = explained_variance_value
        metrics["active_fraction"] = (
            policy_mask_float.sum()
            / batch.filled_masks.to(dtype=policy_mask_float.dtype).sum()
        ).item()
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "value_normalizer": self.value_normalizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "completed_updates": self.completed_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.value_normalizer.load_state_dict(state["value_normalizer"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.completed_updates = int(state["completed_updates"])
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for optimizer_state in optimizer.state.values():
                for name, value in optimizer_state.items():
                    if torch.is_tensor(value):
                        optimizer_state[name] = value.to(self.device)


__all__ = ["MAPPO"]

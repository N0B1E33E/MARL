import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam

from .actor import Actor
from .buffer import RolloutBatch
from .critic import Critic
from .gae import compute_gae


class MAPPO:
    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        device: torch.device | str = "cpu",
    ):
        if update_epochs < 1:
            raise ValueError("update_epochs must be at least 1.")

        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs

        self.actor_optimizer = Adam(
            self.actor.parameters(),
            lr=actor_lr,
        )
        self.critic_optimizer = Adam(
            self.critic.parameters(),
            lr=critic_lr,
        )

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        advantages, returns = compute_gae(
            rewards=batch.rewards,
            values=batch.values,
            next_values=batch.next_values,
            terminated=batch.terminated,
            truncated=batch.truncated,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

        rollout_length, n_agents, obs_dim = batch.obs.shape
        n_actions = batch.avail_actions.shape[-1]

        flat_obs = batch.obs.reshape(
            rollout_length * n_agents,
            obs_dim,
        )
        flat_avail_actions = batch.avail_actions.reshape(
            rollout_length * n_agents,
            n_actions,
        )
        flat_actions = batch.actions.reshape(-1)
        flat_old_log_probs = batch.old_log_probs.reshape(-1)
        flat_advantages = advantages[:, None].expand(
            -1,
            n_agents,
        ).reshape(-1)

        metric_totals = {
            "loss": 0.0,
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy": 0.0,
            "clip_fraction": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
        }

        for _ in range(self.update_epochs):
            new_log_probs, entropy = self.actor.evaluate_actions(
                flat_obs,
                flat_avail_actions,
                flat_actions,
            )

            log_ratio = new_log_probs - flat_old_log_probs
            ratio = log_ratio.exp()

            unclipped_objective = ratio * flat_advantages
            clipped_objective = torch.clamp(
                ratio,
                1.0 - self.clip_coef,
                1.0 + self.clip_coef,
            ) * flat_advantages

            actor_loss = -torch.minimum(
                unclipped_objective,
                clipped_objective,
            ).mean()
            entropy_mean = entropy.mean()

            predicted_values = self.critic(batch.states)
            critic_loss = 0.5 * (
                predicted_values - returns
            ).pow(2).mean()

            loss = (
                actor_loss
                + self.value_coef * critic_loss
                - self.entropy_coef * entropy_mean
            )

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()

            actor_grad_norm = clip_grad_norm_(
                self.actor.parameters(),
                self.max_grad_norm,
            )
            critic_grad_norm = clip_grad_norm_(
                self.critic.parameters(),
                self.max_grad_norm,
            )

            self.actor_optimizer.step()
            self.critic_optimizer.step()

            with torch.no_grad():
                clip_fraction = (
                    (ratio - 1.0).abs() > self.clip_coef
                ).float().mean()

            metric_totals["loss"] += loss.detach().item()
            metric_totals["actor_loss"] += actor_loss.detach().item()
            metric_totals["critic_loss"] += critic_loss.detach().item()
            metric_totals["entropy"] += entropy_mean.detach().item()
            metric_totals["clip_fraction"] += clip_fraction.item()
            metric_totals["actor_grad_norm"] += float(actor_grad_norm)
            metric_totals["critic_grad_norm"] += float(critic_grad_norm)

        return {
            name: total / self.update_epochs
            for name, total in metric_totals.items()
        }


__all__ = ["MAPPO", "compute_gae"]

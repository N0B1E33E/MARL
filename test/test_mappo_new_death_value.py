import numpy as np
import torch

from src.algo.MAPPO_new.actor import Actor
from src.algo.MAPPO_new.buffer import RolloutBuffer
from src.algo.MAPPO_new.critic import Critic
from src.algo.MAPPO_new.gae import compute_gae
from src.algo.MAPPO_new.mappo import MAPPO
from src.algo.MAPPO_new.runner import MAPPOEpisodeRunner
from src.algo.MAPPO_new.value_norm import ValueNorm
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep


class AliveThenDeadEnv(MultiAgentEnv):
    """Two-step episode where agent 1 is dead on the second timestep."""

    def __init__(self) -> None:
        self.step_count = 0

    def reset(self) -> TimeStep:
        self.step_count = 0
        return self._time_step(
            avail_actions=np.array(
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        )

    def step(self, action: np.ndarray) -> TimeStep:
        self.step_count += 1
        if self.step_count == 1:
            return self._time_step(
                avail_actions=np.array(
                    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                    dtype=np.float32,
                )
            )
        return self._time_step(
            avail_actions=np.zeros((2, 3), dtype=np.float32),
            reward=2.0,
            terminated=True,
        )

    def _time_step(
        self,
        avail_actions: np.ndarray,
        reward: float = 0.0,
        terminated: bool = False,
    ) -> TimeStep:
        return TimeStep(
            obs=np.full((2, 1), self.step_count, dtype=np.float32),
            state=np.full(2, self.step_count, dtype=np.float32),
            avail_actions=avail_actions,
            reward=reward,
            terminated=terminated,
            truncated=False,
            info={},
        )

    def get_env_info(self) -> EnvInfo:
        return EnvInfo(
            n_agents=2,
            obs_dim=1,
            state_dim=2,
            n_actions=3,
            episode_limit=2,
        )

    def close(self) -> None:
        pass


class GradientRecordingCritic(Critic):
    def __init__(self) -> None:
        super().__init__(
            state_dim=2,
            obs_dim=1,
            n_agents=2,
            n_actions=3,
            hidden_dim=8,
        )
        self.outputs_with_grad: list[torch.Tensor] = []

    def forward(
        self,
        states: torch.Tensor,
        obs: torch.Tensor,
        avail_actions: torch.Tensor,
        active_masks: torch.Tensor,
    ) -> torch.Tensor:
        values = super().forward(states, obs, avail_actions, active_masks)
        if torch.is_grad_enabled() and values.requires_grad:
            values.retain_grad()
            self.outputs_with_grad.append(values)
        return values


def test_death_value_is_trained_and_included_in_value_norm() -> None:
    torch.manual_seed(901)
    actor = Actor(
        obs_dim=1,
        n_agents=2,
        n_actions=3,
        hidden_dim=8,
    )
    critic = GradientRecordingCritic()
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
    value_normalizer = ValueNorm()
    learner = MAPPO(
        actor=actor,
        critic=critic,
        value_normalizer=value_normalizer,
        actor_lr=1e-3,
        critic_lr=1e-3,
        update_epochs=1,
        device="cpu",
    )
    runner = MAPPOEpisodeRunner(
        env=AliveThenDeadEnv(),
        actor=actor,
        critic=critic,
        value_normalizer=value_normalizer,
        device="cpu",
    )

    episode, _, _ = runner.collect_episode()
    assert torch.equal(
        episode.active_masks,
        torch.tensor([[True, True], [True, False]]),
    )

    buffer = RolloutBuffer()
    buffer.add_episode(episode)
    batch = buffer.to_batch()
    _, returns = compute_gae(
        rewards=batch.rewards,
        values=batch.values,
        next_values=batch.next_values,
        terminated=batch.terminated,
        truncated=batch.truncated,
        filled_masks=batch.filled_masks,
        gamma=learner.gamma,
        gae_lambda=learner.gae_lambda,
    )
    value_mask = batch.filled_masks
    policy_mask = value_mask & batch.active_masks
    expected_value_mean = returns[value_mask].mean()
    old_policy_only_mean = returns[policy_mask].mean()
    assert not torch.isclose(expected_value_mean, old_policy_only_mean)

    critic.outputs_with_grad.clear()
    learner.update(batch)

    assert len(critic.outputs_with_grad) == 1
    critic_output = critic.outputs_with_grad[0]
    assert critic_output.grad is not None
    death_value_gradient = critic_output.grad[0, 1, 1]
    assert death_value_gradient.abs().item() > 0.0

    normalized_mean, _ = value_normalizer.statistics(torch.tensor(0.0))
    torch.testing.assert_close(
        normalized_mean,
        expected_value_mean,
        rtol=1e-5,
        atol=1e-6,
    )
    assert not torch.isclose(normalized_mean, old_policy_only_mean)

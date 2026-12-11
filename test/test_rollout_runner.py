import numpy as np
import torch

from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.critic import Critic
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep
from src.envs.toy_env import ToyEnv
from src.runner.rollout_runner import RolloutRunner


class TwoStepTruncatingEnv(MultiAgentEnv):
    def __init__(self):
        self.step_count = 0

    def _time_step(self, truncated: bool = False) -> TimeStep:
        return TimeStep(
            obs=np.array([[self.step_count]], dtype=np.float32),
            state=np.array([self.step_count], dtype=np.float32),
            avail_actions=np.ones((1, 1), dtype=np.float32),
            reward=float(self.step_count > 0),
            terminated=False,
            truncated=truncated,
            info={},
        )

    def reset(self) -> TimeStep:
        self.step_count = 0
        return self._time_step()

    def step(self, action: np.ndarray) -> TimeStep:
        self.step_count += 1
        return self._time_step(truncated=self.step_count == 2)

    def get_env_info(self) -> EnvInfo:
        return EnvInfo(
            n_agents=1,
            obs_dim=1,
            state_dim=1,
            n_actions=1,
            episode_limit=2,
        )

    def close(self) -> None:
        pass


class OnlyActionActor:
    def select_action(self, obs, avail_actions):
        n_agents = obs.shape[0]
        return (
            torch.zeros(n_agents, dtype=torch.long),
            torch.zeros(n_agents),
        )


class StateValueCritic:
    def __call__(self, states):
        return states[..., 0]


def test_runner_collects_and_resets_one_step_episodes():
    torch.manual_seed(3)

    env = ToyEnv()
    info = env.get_env_info()
    actor = Actor(info.obs_dim, info.n_actions)
    critic = Critic(info.state_dim)
    runner = RolloutRunner(
        env=env,
        actor=actor,
        critic=critic,
    )

    batch, episode_returns = runner.collect(8)

    assert batch.obs.shape == (8, 2, 2)
    assert batch.states.shape == (8, 2)
    assert batch.actions.shape == (8, 2)
    assert batch.old_log_probs.shape == (8, 2)
    assert batch.values.shape == (8,)
    assert batch.next_values.shape == (8,)
    assert len(episode_returns) == 8
    assert torch.all(batch.terminated == 1)
    assert torch.all(batch.truncated == 0)
    assert torch.all(batch.next_values == 0)

    env.close()


def test_runner_bootstraps_truncation_before_reset():
    env = TwoStepTruncatingEnv()
    runner = RolloutRunner(
        env=env,
        actor=OnlyActionActor(),
        critic=StateValueCritic(),
    )

    batch, episode_returns = runner.collect(3)

    assert torch.equal(
        batch.truncated,
        torch.tensor([0.0, 1.0, 0.0]),
    )
    assert torch.equal(batch.terminated, torch.zeros(3))
    assert torch.equal(
        batch.next_values,
        torch.tensor([1.0, 2.0, 1.0]),
    )
    assert episode_returns == [2.0]

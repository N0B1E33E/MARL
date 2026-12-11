import numpy as np
import pytest
import torch

from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep
from src.runner.qfix_runner import QFIXEpisodeRunner


class RecordingAgent(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.obs_dim = 1
        self.n_agents = 2
        self.n_actions = 3
        self.inputs: list[torch.Tensor] = []

    def build_inputs(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = obs.shape[0]
        agent_ids = torch.eye(2, device=obs.device).expand(
            batch_size, -1, -1
        )
        return torch.cat((obs, previous_actions, agent_ids), dim=-1)

    def init_hidden(self, batch_size, n_agents=None, device=None):
        return torch.zeros(batch_size, n_agents, 1, device=device)

    def forward(self, inputs, hidden):
        self.inputs.append(inputs.detach().cpu().clone())
        q_values = torch.tensor(
            [[[2.0, 1.0, 100.0], [2.0, 100.0, 3.0]]],
            device=inputs.device,
        )
        return q_values, hidden + 1.0


class TwoStepMaskedEnv(MultiAgentEnv):
    def __init__(self) -> None:
        self.step_count = 0
        self.received_actions: list[np.ndarray] = []

    def reset(self) -> TimeStep:
        self.step_count = 0
        self.received_actions.clear()
        return self._time_step(
            avail_actions=np.array(
                [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        )

    def step(self, action: np.ndarray) -> TimeStep:
        self.received_actions.append(action.copy())
        self.step_count += 1
        if self.step_count == 1:
            return self._time_step(
                avail_actions=np.array(
                    [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    dtype=np.float32,
                ),
                reward=1.5,
            )
        return self._time_step(
            avail_actions=np.zeros((2, 3), dtype=np.float32),
            reward=2.0,
            terminated=True,
            info={"battle_won": True},
        )

    def _time_step(
        self,
        avail_actions: np.ndarray,
        reward: float = 0.0,
        terminated: bool = False,
        info: dict | None = None,
    ) -> TimeStep:
        return TimeStep(
            obs=np.full((2, 1), self.step_count, dtype=np.float32),
            state=np.full(2, self.step_count, dtype=np.float32),
            avail_actions=avail_actions,
            reward=reward,
            terminated=terminated,
            truncated=False,
            info={} if info is None else info,
        )

    def get_env_info(self) -> EnvInfo:
        return EnvInfo(2, 1, 2, 3, 2)

    def close(self) -> None:
        pass


class FailedStepEnv(TwoStepMaskedEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        raise RuntimeError("simulated protocol loss")


def test_qfix_runner_collects_complete_episode_and_respects_masks():
    agent = RecordingAgent()
    env = TwoStepMaskedEnv()
    runner = QFIXEpisodeRunner(env, agent)

    episode, episode_return, battle_won = runner.collect_episode(epsilon=0.0)

    assert [actions.tolist() for actions in env.received_actions] == [
        [1, 2],
        [0, 0],
    ]
    assert episode.obs.shape == (3, 2, 1)
    assert episode.states.shape == (3, 2)
    assert episode.avail_actions.shape == (3, 2, 3)
    assert episode.actions.shape == (2, 2)
    assert torch.equal(
        episode.actions,
        torch.tensor([[1, 2], [0, 0]]),
    )
    assert torch.equal(
        episode.rewards,
        torch.tensor([1.5, 2.0]),
    )
    assert episode_return == 3.5
    assert battle_won is True

    # The first recurrent input has no previous action.  The second contains
    # the one-hot encoding of actions [1, 2] from the preceding transition.
    assert torch.equal(agent.inputs[0][0, :, 1:4], torch.zeros(2, 3))
    assert torch.equal(
        agent.inputs[1][0, :, 1:4],
        torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )


def test_qfix_runner_propagates_failed_step_without_returning_episode():
    runner = QFIXEpisodeRunner(FailedStepEnv(), RecordingAgent())

    with pytest.raises(RuntimeError, match="simulated protocol loss"):
        runner.collect_episode(epsilon=0.0)


def test_qfix_runner_rejects_out_of_range_epsilon():
    runner = QFIXEpisodeRunner(TwoStepMaskedEnv(), RecordingAgent())

    with pytest.raises(ValueError, match="epsilon must be in"):
        runner.collect_episode(epsilon=1.01)

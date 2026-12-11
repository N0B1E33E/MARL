import numpy as np
import pytest
import torch

from src.algo.MAPPO_new.actor import Actor
from src.algo.MAPPO_new.buffer import RolloutBuffer
from src.algo.MAPPO_new.critic import Critic
from src.algo.MAPPO_new.runner import (
    MAPPOEpisodeRunner,
    MAPPOGreedyEpisodeRunner,
)
from src.algo.MAPPO_new.value_norm import ValueNorm
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep


class RecordingActor(Actor):
    def __init__(self) -> None:
        super().__init__(obs_dim=1, n_agents=2, n_actions=3, hidden_dim=8)
        self.hidden_inputs: list[torch.Tensor] = []
        self.previous_action_inputs: list[torch.Tensor] = []

    def _record(
        self,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
    ) -> None:
        self.hidden_inputs.append(hidden.detach().cpu().clone())
        self.previous_action_inputs.append(
            previous_actions.detach().cpu().clone()
        )

    def select_action(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._record(previous_actions, hidden)
        return super().select_action(
            obs,
            previous_actions,
            hidden,
            avail_actions,
        )

    def greedy_action(
        self,
        obs: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._record(previous_actions, hidden)
        return super().greedy_action(
            obs,
            previous_actions,
            hidden,
            avail_actions,
        )


class TwoStepEnv(MultiAgentEnv):
    def __init__(self) -> None:
        self.step_count = 0
        self.received_actions: list[np.ndarray] = []

    def reset(self) -> TimeStep:
        self.step_count = 0
        self.received_actions.clear()
        return self._time_step(
            avail_actions=np.array(
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        )

    def step(self, action: np.ndarray) -> TimeStep:
        self.received_actions.append(action.copy())
        self.step_count += 1
        if self.step_count == 1:
            return self._time_step(
                avail_actions=np.array(
                    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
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
        truncated: bool = False,
        info: dict | None = None,
    ) -> TimeStep:
        return TimeStep(
            obs=np.full((2, 1), self.step_count, dtype=np.float32),
            state=np.full(2, self.step_count, dtype=np.float32),
            avail_actions=avail_actions,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={} if info is None else info,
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


class OneStepTruncatedEnv(TwoStepEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        self.received_actions.append(action.copy())
        self.step_count += 1
        return self._time_step(
            avail_actions=np.array(
                [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            reward=0.5,
            truncated=True,
        )

    def get_env_info(self) -> EnvInfo:
        return EnvInfo(2, 1, 2, 3, 1)


class FailedStepEnv(TwoStepEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        raise RuntimeError("simulated protocol loss")


class NeverEndingEnv(OneStepTruncatedEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        self.received_actions.append(action.copy())
        self.step_count += 1
        return self._time_step(
            avail_actions=np.array(
                [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            reward=0.0,
        )


def build_components() -> tuple[RecordingActor, Critic, ValueNorm]:
    actor = RecordingActor()
    critic = Critic(
        state_dim=2,
        obs_dim=1,
        n_agents=2,
        n_actions=3,
        hidden_dim=8,
    )
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.network[-1].bias.fill_(2.0)

    value_normalizer = ValueNorm()
    value_normalizer.update(
        torch.tensor([1.0, 3.0]),
        torch.tensor([True, True]),
    )
    return actor, critic, value_normalizer


def test_runner_collects_episode_with_agent_masks_and_raw_values():
    actor, critic, value_normalizer = build_components()
    env = TwoStepEnv()
    runner = MAPPOEpisodeRunner(
        env,
        actor,
        critic,
        value_normalizer,
    )

    episode, episode_return, battle_won = runner.collect_episode()

    assert [action.tolist() for action in env.received_actions] == [
        [1, 2],
        [2, 0],
    ]
    assert episode_return == 3.5
    assert battle_won is True
    assert episode.obs.shape == (2, 2, 1)
    assert episode.states.shape == (2, 2)
    assert episode.avail_actions.shape == (2, 2, 3)
    assert episode.previous_actions.shape == (2, 2, 3)
    assert episode.actions.shape == (2, 2)
    assert torch.equal(
        episode.active_masks,
        torch.tensor([[True, True], [True, False]]),
    )
    assert torch.equal(
        episode.previous_actions[0],
        torch.zeros(2, 3),
    )
    assert torch.equal(
        episode.previous_actions[1],
        torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    assert torch.allclose(
        episode.old_normalized_values,
        torch.full((2, 2), 2.0),
    )
    expected_raw = value_normalizer.denormalize(torch.tensor(2.0))
    assert torch.allclose(
        episode.values,
        torch.full((2, 2), expected_raw.item()),
    )
    assert torch.allclose(
        episode.next_values[0],
        torch.full((2,), expected_raw.item()),
    )
    assert torch.equal(episode.next_values[1], torch.zeros(2))

    # The real recurrent actor sees zeros for a dead agent on the next step.
    assert torch.equal(actor.hidden_inputs[1][0, 1], torch.zeros(8))
    assert torch.equal(
        actor.previous_action_inputs[1][0, 1],
        torch.zeros(3),
    )

    # Exercise the strict Episode contract used by the learner.
    buffer = RolloutBuffer()
    buffer.add_episode(episode)

    runner.collect_episode()
    assert torch.equal(actor.hidden_inputs[2], torch.zeros(1, 2, 8))
    assert torch.equal(
        actor.previous_action_inputs[2],
        torch.zeros(1, 2, 3),
    )


def test_runner_bootstraps_a_truncated_episode():
    actor, critic, value_normalizer = build_components()
    runner = MAPPOEpisodeRunner(
        OneStepTruncatedEnv(),
        actor,
        critic,
        value_normalizer,
    )

    episode, episode_return, battle_won = runner.collect_episode()

    expected_raw = value_normalizer.denormalize(torch.tensor(2.0))
    assert episode_return == 0.5
    assert battle_won is None
    assert torch.equal(episode.terminated, torch.tensor([False]))
    assert torch.equal(episode.truncated, torch.tensor([True]))
    assert torch.allclose(
        episode.next_values,
        torch.full((1, 2), expected_raw.item()),
    )


def test_runner_propagates_failed_step_without_returning_partial_episode():
    actor, critic, value_normalizer = build_components()
    runner = MAPPOEpisodeRunner(
        FailedStepEnv(),
        actor,
        critic,
        value_normalizer,
    )

    with pytest.raises(RuntimeError, match="simulated protocol loss"):
        runner.collect_episode()


def test_runners_enforce_episode_limit():
    actor, critic, value_normalizer = build_components()
    training_runner = MAPPOEpisodeRunner(
        NeverEndingEnv(),
        actor,
        critic,
        value_normalizer,
    )

    with pytest.raises(RuntimeError, match="exceeded episode_limit"):
        training_runner.collect_episode()

    evaluation_runner = MAPPOGreedyEpisodeRunner(NeverEndingEnv(), actor)
    with pytest.raises(RuntimeError, match="exceeded episode_limit"):
        evaluation_runner.collect_episode()


def test_greedy_runner_uses_recurrent_policy_and_action_masks():
    actor, _, _ = build_components()
    env = TwoStepEnv()
    runner = MAPPOGreedyEpisodeRunner(env, actor)

    episode_return, battle_won = runner.collect_episode()

    assert episode_return == 3.5
    assert battle_won is True
    assert [action.tolist() for action in env.received_actions] == [
        [1, 2],
        [2, 0],
    ]
    assert torch.equal(actor.hidden_inputs[1][0, 1], torch.zeros(8))
    assert torch.equal(
        actor.previous_action_inputs[1][0, 1],
        torch.zeros(3),
    )

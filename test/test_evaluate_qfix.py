import random

import numpy as np
import pytest
import torch

from src.algo.qfix import RecurrentQAgent
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep
from src.envs.smacv2 import SMACv2ProtocolError
from src import evaluate_qfix as evaluation_module
from src.evaluate_qfix import (
    compare_untrained_and_checkpoint,
    wilson_score_interval,
)
from src.qfix_checkpoint import (
    load_qfix_agent_checkpoint,
    save_qfix_checkpoint,
)


ENV_INFO = EnvInfo(
    n_agents=2,
    obs_dim=1,
    state_dim=1,
    n_actions=2,
    episode_limit=1,
)
TRAINING_SEED = 17


def checkpoint_config(max_protocol_recoveries: int = 1) -> dict:
    return {
        "algorithm": "q+fix-sum",
        "environment": {
            "name": "smacv2",
            "seed": TRAINING_SEED,
            "race": "terran",
            "map": "10gen_terran",
            "n_units": 5,
            "n_enemies": 5,
            "difficulty": "7",
            "reward_sparse": False,
            "bootstrap_time_limit": False,
        },
        "agent": {
            "hidden_dim": 4,
            "previous_action_input": True,
            "agent_id_input": True,
        },
        "protocol_recovery": {
            "max_rebuilds_per_episode": max_protocol_recoveries,
        },
    }


class EvaluationLearnerState:
    def __init__(self, agent: RecurrentQAgent) -> None:
        self.agent = agent

    def state_dict(self) -> dict:
        return {
            "agent": self.agent.state_dict(),
            "completed_updates": 3,
            "last_target_update_episode": 2,
        }


class UnusedReplayState:
    def state_dict(self) -> dict:
        return {"sentinel": torch.tensor([123.0])}


def save_evaluation_checkpoint(
    path,
    agent: RecurrentQAgent,
    max_protocol_recoveries: int = 1,
) -> None:
    save_qfix_checkpoint(
        path=path,
        learner=EvaluationLearnerState(agent),
        replay_buffer=UnusedReplayState(),
        completed_update=3,
        environment_steps=30,
        completed_episodes=4,
        protocol_restarts=0,
        config=checkpoint_config(max_protocol_recoveries),
        env_info=ENV_INFO,
    )


def greedy_actions(agent: RecurrentQAgent) -> np.ndarray:
    obs = torch.zeros(1, ENV_INFO.n_agents, ENV_INFO.obs_dim)
    previous_actions = torch.zeros(
        1,
        ENV_INFO.n_agents,
        ENV_INFO.n_actions,
    )
    inputs = agent.build_inputs(obs, previous_actions)
    hidden = agent.init_hidden(batch_size=1)
    with torch.no_grad():
        q_values, _ = agent(inputs, hidden)
    return q_values.argmax(dim=-1).squeeze(0).numpy()


class OneStepBattleEnv(MultiAgentEnv):
    def __init__(
        self,
        winning_actions: np.ndarray,
        report_battle_won: bool = True,
    ) -> None:
        self.winning_actions = winning_actions
        self.report_battle_won = report_battle_won
        self.finished = True
        self.reset_count = 0
        self.close_count = 0

    def reset(self) -> TimeStep:
        self.finished = False
        self.reset_count += 1
        return TimeStep(
            obs=np.zeros((2, 1), dtype=np.float32),
            state=np.zeros(1, dtype=np.float32),
            avail_actions=np.ones((2, 2), dtype=np.float32),
            reward=0.0,
            terminated=False,
            truncated=False,
            info={},
        )

    def step(self, action: np.ndarray) -> TimeStep:
        if self.finished:
            raise RuntimeError("reset required")
        self.finished = True
        won = bool(np.array_equal(action, self.winning_actions))
        info = {"battle_won": won} if self.report_battle_won else {}
        return TimeStep(
            obs=np.zeros((2, 1), dtype=np.float32),
            state=np.zeros(1, dtype=np.float32),
            avail_actions=np.zeros((2, 2), dtype=np.float32),
            reward=float(won),
            terminated=True,
            truncated=False,
            info=info,
        )

    def get_env_info(self) -> EnvInfo:
        return ENV_INFO

    def close(self) -> None:
        self.close_count += 1


class ProtocolFailureEnv(OneStepBattleEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        raise SMACv2ProtocolError("simulated protocol loss")


class OrdinaryFailureEnv(OneStepBattleEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        raise RuntimeError("ordinary evaluation failure")


def trained_agent_opposite_to_untrained() -> tuple[RecurrentQAgent, np.ndarray]:
    torch.manual_seed(TRAINING_SEED)
    baseline_agent = RecurrentQAgent(1, 2, 2, hidden_dim=4)
    baseline_actions = greedy_actions(baseline_agent)
    trained_action = 1 if np.array_equal(
        baseline_actions,
        np.zeros(2, dtype=np.int64),
    ) else 0

    trained_agent = RecurrentQAgent(1, 2, 2, hidden_dim=4)
    with torch.no_grad():
        for parameter in trained_agent.parameters():
            parameter.zero_()
        trained_agent.output_layer.bias[trained_action] = 1.0
    winning_actions = np.full(2, trained_action, dtype=np.int64)
    assert not np.array_equal(baseline_actions, winning_actions)
    return trained_agent, winning_actions


def test_agent_checkpoint_loader_does_not_restore_random_state(tmp_path):
    trained_agent, _ = trained_agent_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_agent)

    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    expected = (random.random(), np.random.random(), torch.rand(1))
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)

    loaded = load_qfix_agent_checkpoint(path)
    actual = (random.random(), np.random.random(), torch.rand(1))

    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    assert loaded.progress.completed_update == 3
    assert loaded.env_info == ENV_INFO
    for name, tensor in trained_agent.state_dict().items():
        assert torch.equal(loaded.agent_state[name], tensor)


def test_wilson_score_interval_for_three_wins_out_of_four():
    low, high = wilson_score_interval(wins=3, episodes=4)

    assert low == pytest.approx(0.3006, abs=1e-4)
    assert high == pytest.approx(0.9544, abs=1e-4)


def test_qfix_comparison_is_balanced_greedy_and_read_only(
    monkeypatch,
    tmp_path,
):
    trained_agent, winning_actions = trained_agent_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_agent)
    checkpoint_bytes = path.read_bytes()
    env = OneStepBattleEnv(winning_actions)
    build_arguments: list[dict] = []

    def build_environment(**kwargs):
        build_arguments.append(kwargs)
        return env

    epsilons: list[float] = []
    original_collect = evaluation_module.QFIXEpisodeRunner.collect_episode

    def collect_episode(runner, epsilon):
        epsilons.append(epsilon)
        return original_collect(runner, epsilon)

    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        build_environment,
    )
    monkeypatch.setattr(
        evaluation_module.QFIXEpisodeRunner,
        "collect_episode",
        collect_episode,
    )

    comparison = compare_untrained_and_checkpoint(
        checkpoint_path=path,
        episodes_per_model=4,
        evaluation_seed=222,
    )

    assert comparison.baseline.episodes == 4
    assert comparison.baseline.wins == 0
    assert comparison.checkpoint.episodes == 4
    assert comparison.checkpoint.wins == 4
    assert comparison.win_rate_difference == 1.0
    assert epsilons == [0.0] * 8
    assert env.reset_count == 8
    assert env.close_count == 1
    assert len(build_arguments) == 1
    assert build_arguments[0]["seed"] == 222
    assert build_arguments[0]["smac_race"] == "terran"
    assert path.read_bytes() == checkpoint_bytes


def test_qfix_comparison_recovers_protocol_loss(
    monkeypatch,
    tmp_path,
):
    trained_agent, winning_actions = trained_agent_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_agent)
    environments = [
        ProtocolFailureEnv(winning_actions),
        OneStepBattleEnv(winning_actions),
    ]
    iterator = iter(environments)
    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        lambda **kwargs: next(iterator),
    )

    comparison = compare_untrained_and_checkpoint(
        checkpoint_path=path,
        episodes_per_model=1,
        evaluation_seed=5,
    )

    assert (
        comparison.baseline.protocol_restarts
        + comparison.checkpoint.protocol_restarts
        == 1
    )
    assert comparison.baseline.episodes == 1
    assert comparison.checkpoint.episodes == 1
    assert [env.close_count for env in environments] == [1, 1]


def test_qfix_comparison_requires_battle_won(
    monkeypatch,
    tmp_path,
):
    trained_agent, winning_actions = trained_agent_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_agent)
    env = OneStepBattleEnv(
        winning_actions,
        report_battle_won=False,
    )
    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        lambda **kwargs: env,
    )

    with pytest.raises(RuntimeError, match="battle_won"):
        compare_untrained_and_checkpoint(
            checkpoint_path=path,
            episodes_per_model=1,
        )

    assert env.close_count == 1


def test_qfix_comparison_does_not_retry_ordinary_failure(
    monkeypatch,
    tmp_path,
):
    trained_agent, winning_actions = trained_agent_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_agent)
    env = OrdinaryFailureEnv(winning_actions)
    build_calls = 0

    def build_environment(**kwargs):
        nonlocal build_calls
        build_calls += 1
        return env

    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        build_environment,
    )

    with pytest.raises(RuntimeError, match="ordinary evaluation failure"):
        compare_untrained_and_checkpoint(
            checkpoint_path=path,
            episodes_per_model=1,
        )

    assert build_calls == 1
    assert env.close_count == 1


def test_qfix_comparison_protocol_recovery_is_bounded(
    monkeypatch,
    tmp_path,
):
    trained_agent, winning_actions = trained_agent_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(
        path,
        trained_agent,
        max_protocol_recoveries=1,
    )
    environments = [
        ProtocolFailureEnv(winning_actions),
        ProtocolFailureEnv(winning_actions),
    ]
    iterator = iter(environments)
    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        lambda **kwargs: next(iterator),
    )

    with pytest.raises(RuntimeError, match="recovery limit exceeded"):
        compare_untrained_and_checkpoint(
            checkpoint_path=path,
            episodes_per_model=1,
        )

    assert [env.close_count for env in environments] == [1, 1]


def test_qfix_comparison_rejects_zero_episodes_before_loading():
    with pytest.raises(ValueError, match="at least 1"):
        compare_untrained_and_checkpoint(
            checkpoint_path="does-not-exist.pt",
            episodes_per_model=0,
        )

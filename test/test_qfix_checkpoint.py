from copy import deepcopy

import pytest
import torch

from src.envs.base import EnvInfo
from src.qfix_checkpoint import (
    load_qfix_checkpoint,
    save_qfix_checkpoint,
)


ENV_INFO = EnvInfo(
    n_agents=2,
    obs_dim=3,
    state_dim=4,
    n_actions=2,
    episode_limit=5,
)
CONFIG = {
    "environment": {"name": "toy", "seed": 7},
    "qfix": {"hidden_dim": 8, "replay_capacity": 4},
}


class DummyStateful:
    def __init__(self, value: float):
        self.state = {
            "tensor": torch.tensor([value]),
            "items": [torch.tensor([value + 1])],
        }

    def state_dict(self):
        return deepcopy(self.state)

    def load_state_dict(self, state):
        self.state = deepcopy(state)


class DummyLearner(DummyStateful):
    def __init__(
        self,
        value: float,
        completed_updates: int,
        last_target_update_episode: int = 0,
    ):
        super().__init__(value)
        self.state["completed_updates"] = completed_updates
        self.state["last_target_update_episode"] = (
            last_target_update_episode
        )


def assert_state_equal(left, right):
    assert torch.equal(left["tensor"], right["tensor"])
    assert torch.equal(left["items"][0], right["items"][0])


def test_qfix_checkpoint_overwrites_and_restores_all_state(tmp_path):
    path = tmp_path / "qfix" / "latest.pt"
    learner = DummyLearner(
        1.0,
        completed_updates=10,
        last_target_update_episode=10,
    )
    replay = DummyStateful(2.0)

    save_qfix_checkpoint(
        path=path,
        learner=learner,
        replay_buffer=replay,
        completed_update=10,
        environment_steps=30,
        completed_episodes=12,
        protocol_restarts=1,
        config=CONFIG,
        env_info=ENV_INFO,
    )
    learner.state["tensor"] += 4
    learner.state["completed_updates"] = 20
    learner.state["last_target_update_episode"] = 20
    replay.state["items"][0] += 5
    save_qfix_checkpoint(
        path=path,
        learner=learner,
        replay_buffer=replay,
        completed_update=20,
        environment_steps=60,
        completed_episodes=25,
        protocol_restarts=2,
        config=CONFIG,
        env_info=ENV_INFO,
    )

    assert list(path.parent.iterdir()) == [path]
    restored_learner = DummyLearner(-1.0, completed_updates=0)
    restored_replay = DummyStateful(-2.0)
    progress = load_qfix_checkpoint(
        path=path,
        learner=restored_learner,
        replay_buffer=restored_replay,
        expected_config=CONFIG,
        expected_env_info=ENV_INFO,
        device="cpu",
    )

    assert progress.completed_update == 20
    assert progress.environment_steps == 60
    assert progress.completed_episodes == 25
    assert progress.protocol_restarts == 2
    assert_state_equal(learner.state, restored_learner.state)
    assert_state_equal(replay.state, restored_replay.state)


def test_qfix_checkpoint_mismatch_fails_before_mutation(tmp_path):
    path = tmp_path / "latest.pt"
    save_qfix_checkpoint(
        path=path,
        learner=DummyLearner(1.0, completed_updates=1),
        replay_buffer=DummyStateful(2.0),
        completed_update=1,
        environment_steps=1,
        completed_episodes=1,
        protocol_restarts=0,
        config=CONFIG,
        env_info=ENV_INFO,
    )
    learner = DummyLearner(9.0, completed_updates=0)
    replay = DummyStateful(8.0)
    original_learner = learner.state_dict()
    original_replay = replay.state_dict()

    with pytest.raises(ValueError, match="configuration"):
        load_qfix_checkpoint(
            path=path,
            learner=learner,
            replay_buffer=replay,
            expected_config={**CONFIG, "qfix": {}},
            expected_env_info=ENV_INFO,
            device="cpu",
        )

    assert_state_equal(original_learner, learner.state)
    assert_state_equal(original_replay, replay.state)


def test_qfix_checkpoint_rejects_mappo_before_mutation(tmp_path):
    path = tmp_path / "latest.pt"
    save_qfix_checkpoint(
        path=path,
        learner=DummyLearner(1.0, completed_updates=1),
        replay_buffer=DummyStateful(2.0),
        completed_update=1,
        environment_steps=1,
        completed_episodes=1,
        protocol_restarts=0,
        config=CONFIG,
        env_info=ENV_INFO,
    )
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["algorithm"] = "mappo"
    torch.save(checkpoint, path)
    learner = DummyLearner(9.0, completed_updates=0)
    replay = DummyStateful(8.0)
    original_learner = learner.state_dict()
    original_replay = replay.state_dict()

    with pytest.raises(ValueError, match=r"not Q\+FIX-sum"):
        load_qfix_checkpoint(
            path=path,
            learner=learner,
            replay_buffer=replay,
            expected_config=CONFIG,
            expected_env_info=ENV_INFO,
            device="cpu",
        )

    assert_state_equal(original_learner, learner.state)
    assert_state_equal(original_replay, replay.state)

from copy import deepcopy

import numpy as np
import pytest

from src.envs.smacv2 import (
    SMACv2Env,
    SMACv2ProtocolError,
    make_capability_config,
)


class FakeSMACv2Backend:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.kwargs["capability_config"]["team_gen"]["mutated"] = True
        self.steps = 0
        self.closed = False
        self.terminate_by_limit = True
        self.last_actions = None

    def get_env_info(self):
        return {
            "n_agents": 2,
            "obs_shape": 3,
            "state_shape": 5,
            "n_actions": 4,
            "episode_limit": 2,
        }

    def reset(self):
        self.steps = 0
        return self.get_obs(), self.get_state()

    def get_obs(self):
        return np.full((2, 3), self.steps, dtype=np.float64)

    def get_state(self):
        return np.full(5, self.steps, dtype=np.float64)

    def get_avail_actions(self):
        return np.ones((2, 4), dtype=np.int32)

    def step(self, actions):
        self.last_actions = actions
        self.steps += 1
        done = self.steps == 2
        info = {}
        if done and self.terminate_by_limit:
            info["episode_limit"] = True
        elif done:
            info["battle_won"] = False
        return 1.5, done, info

    def close(self):
        self.closed = True


@pytest.fixture
def fake_backend(monkeypatch):
    monkeypatch.setattr(
        SMACv2Env,
        "_create_backend",
        staticmethod(FakeSMACv2Backend),
    )


def test_smacv2_adapter_converts_shapes_and_time_limit(fake_backend):
    config = make_capability_config("terran", 2, 2)
    original_config = deepcopy(config)
    env = SMACv2Env(
        capability_config=config,
        map_name="10gen_terran",
        bootstrap_time_limit=True,
    )

    assert config == original_config
    assert env.get_env_info().n_agents == 2
    assert env.get_env_info().obs_dim == 3
    assert env.get_env_info().state_dim == 5

    first = env.reset()
    assert first.obs.shape == (2, 3)
    assert first.state.shape == (5,)
    assert first.avail_actions.shape == (2, 4)
    assert first.obs.dtype == np.float32
    assert first.state.dtype == np.float32
    assert first.avail_actions.dtype == np.float32

    middle = env.step(np.array([0, 1], dtype=np.int64))
    assert not middle.terminated
    assert not middle.truncated
    assert env._backend.last_actions == [0, 1]

    final = env.step(np.array([1, 0], dtype=np.int64))
    assert not final.terminated
    assert final.truncated
    assert final.info["episode_limit"]

    with pytest.raises(RuntimeError, match="call reset"):
        env.step(np.array([0, 0], dtype=np.int64))

    env.close()
    assert env._backend.closed


def test_smacv2_adapter_can_treat_time_limit_as_terminal(fake_backend):
    env = SMACv2Env(
        capability_config=make_capability_config("terran", 2, 2),
        bootstrap_time_limit=False,
    )
    env.reset()
    env.step(np.array([0, 0], dtype=np.int64))
    final = env.step(np.array([0, 0], dtype=np.int64))

    assert final.terminated
    assert not final.truncated
    assert final.info["episode_limit"]


def test_smacv2_adapter_preserves_natural_termination(fake_backend):
    env = SMACv2Env(
        capability_config=make_capability_config("terran", 2, 2),
    )
    env._backend.terminate_by_limit = False
    env.reset()
    env.step(np.array([0, 0], dtype=np.int64))
    final = env.step(np.array([0, 0], dtype=np.int64))

    assert final.terminated
    assert not final.truncated


def test_smacv2_adapter_rejects_non_integer_actions(fake_backend):
    env = SMACv2Env(
        capability_config=make_capability_config("terran", 2, 2),
    )
    env.reset()

    with pytest.raises(TypeError, match="integer action IDs"):
        env.step(np.array([0.0, 1.0], dtype=np.float32))


def test_smacv2_adapter_rejects_protocol_failure_transition(fake_backend):
    env = SMACv2Env(
        capability_config=make_capability_config("terran", 2, 2),
    )
    env.reset()
    env._backend.step = lambda actions: (0.0, True, {})

    with pytest.raises(
        SMACv2ProtocolError,
        match="protocol connection",
    ):
        env.step(np.array([0, 0], dtype=np.int64))

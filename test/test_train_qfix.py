from pathlib import Path

import pytest
import torch

from src.envs.smacv2 import SMACv2ProtocolError
from src.envs.base import EnvInfo
from src.envs.toy_env import ToyEnv
from src import train_qfix as train_qfix_module


def assert_nested_equal(left, right) -> None:
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def small_training_args(checkpoint_path: Path) -> dict:
    return {
        "updates": 1,
        "seed": 13,
        "device_name": "cpu",
        "log_interval": 100,
        "checkpoint_path": checkpoint_path,
        "hidden_dim": 8,
        "mixer_hidden_dim": 8,
        "target_update_interval": 2,
        "replay_capacity": 4,
        "batch_size": 2,
        "episodes_per_update": 1,
    }


class CountingToyEnv(ToyEnv):
    def __init__(self) -> None:
        super().__init__()
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


class ProtocolFailureEnv(CountingToyEnv):
    def step(self, action):
        raise SMACv2ProtocolError("simulated protocol loss")


class OrdinaryFailureEnv(CountingToyEnv):
    def step(self, action):
        raise RuntimeError("ordinary implementation bug")


class MismatchedEnv(CountingToyEnv):
    def get_env_info(self) -> EnvInfo:
        return EnvInfo(
            n_agents=3,
            obs_dim=2,
            state_dim=2,
            n_actions=2,
            episode_limit=1,
        )


def test_qfix_discards_failed_episode_and_recovers(monkeypatch, tmp_path):
    failed_env = ProtocolFailureEnv()
    replacement_env = CountingToyEnv()
    environments = iter((failed_env, replacement_env))
    monkeypatch.setattr(
        train_qfix_module,
        "build_environment",
        lambda **kwargs: next(environments),
    )
    args = small_training_args(tmp_path / "latest.pt")
    args.update(
        {
            "env_name": "smacv2",
            "batch_size": 1,
            "max_protocol_recoveries": 1,
        }
    )

    result = train_qfix_module.train_qfix(**args)

    assert result["protocol_restarts"] == 1
    assert result["completed_episodes"] == 1
    assert result["environment_steps"] == 1
    checkpoint = torch.load(args["checkpoint_path"], weights_only=True)
    assert len(checkpoint["replay_buffer"]["episodes"]) == 1
    assert failed_env.close_count == 1
    assert replacement_env.close_count == 1


def test_qfix_does_not_retry_an_ordinary_runtime_error(
    monkeypatch,
    tmp_path,
):
    env = OrdinaryFailureEnv()
    build_calls = 0

    def build_environment(**kwargs):
        nonlocal build_calls
        build_calls += 1
        return env

    monkeypatch.setattr(
        train_qfix_module,
        "build_environment",
        build_environment,
    )
    args = small_training_args(tmp_path / "latest.pt")
    args["batch_size"] = 1

    with pytest.raises(RuntimeError, match="ordinary implementation bug"):
        train_qfix_module.train_qfix(**args)

    assert build_calls == 1
    assert env.close_count == 1
    assert not args["checkpoint_path"].exists()


def test_qfix_protocol_recovery_is_bounded(monkeypatch, tmp_path):
    environments = [ProtocolFailureEnv(), ProtocolFailureEnv()]
    environment_iterator = iter(environments)
    monkeypatch.setattr(
        train_qfix_module,
        "build_environment",
        lambda **kwargs: next(environment_iterator),
    )
    args = small_training_args(tmp_path / "latest.pt")
    args.update(
        {
            "batch_size": 1,
            "max_protocol_recoveries": 1,
        }
    )

    with pytest.raises(RuntimeError, match="recovery limit exceeded"):
        train_qfix_module.train_qfix(**args)

    assert [env.close_count for env in environments] == [1, 1]
    assert not args["checkpoint_path"].exists()


def test_qfix_recovery_rejects_environment_dimension_change(
    monkeypatch,
    tmp_path,
):
    environments = [ProtocolFailureEnv(), MismatchedEnv()]
    environment_iterator = iter(environments)
    monkeypatch.setattr(
        train_qfix_module,
        "build_environment",
        lambda **kwargs: next(environment_iterator),
    )
    args = small_training_args(tmp_path / "latest.pt")
    args["batch_size"] = 1

    with pytest.raises(
        RuntimeError,
        match="does not match the original environment",
    ):
        train_qfix_module.train_qfix(**args)

    assert [env.close_count for env in environments] == [1, 1]
    assert not args["checkpoint_path"].exists()


def test_qfix_resume_matches_uninterrupted_toy_training(tmp_path):
    continuous_path = tmp_path / "continuous.pt"
    resumed_path = tmp_path / "resumed.pt"
    continuous_args = small_training_args(continuous_path)
    continuous_args["updates"] = 2
    split_args = small_training_args(resumed_path)

    train_qfix_module.train_qfix(**continuous_args)
    train_qfix_module.train_qfix(**split_args)
    split_args.update({"updates": 2, "resume": True})
    train_qfix_module.train_qfix(**split_args)

    continuous = torch.load(continuous_path, weights_only=True)
    resumed = torch.load(resumed_path, weights_only=True)
    assert continuous["completed_update"] == 2
    assert resumed["completed_update"] == 2
    assert_nested_equal(continuous["learner"], resumed["learner"])
    assert_nested_equal(
        continuous["replay_buffer"],
        resumed["replay_buffer"],
    )


def test_qfix_can_stop_by_accepted_environment_steps(tmp_path):
    args = small_training_args(tmp_path / "step-budget.pt")
    args.update(
        {
            "updates": None,
            "max_environment_steps": 3,
        }
    )

    result = train_qfix_module.train_qfix(**args)

    assert result["environment_steps"] == 3
    assert result["completed_episodes"] == 3
    assert result["completed_update"] == 2
    checkpoint = torch.load(args["checkpoint_path"], weights_only=True)
    assert checkpoint["environment_steps"] == 3
    assert checkpoint["completed_update"] == 2


def test_default_qfix_checkpoint_path_uses_qfix_namespace():
    path = train_qfix_module.default_qfix_checkpoint_path(
        env_name="smacv2",
        seed=1,
        smac_race="terran",
        smac_n_units=5,
        smac_n_enemies=5,
        smac_difficulty="7",
        smac_reward_sparse=False,
        smac_bootstrap_time_limit=False,
    )

    assert path == Path(
        "checkpoints/qfix/"
        "qfix_sum_smacv2_terran_5v5_d7_dense_terminal_seed1/"
        "latest.pt"
    )

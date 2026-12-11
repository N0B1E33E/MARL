from copy import deepcopy
from pathlib import Path

import pytest
import torch

from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.critic import Critic
from src.algo.MAPPO.mappo import MAPPO
from src.checkpoint import load_checkpoint, save_checkpoint
from src.envs.base import EnvInfo
from src import train as train_module


ENV_INFO = EnvInfo(
    n_agents=2,
    obs_dim=2,
    state_dim=2,
    n_actions=2,
    episode_limit=1,
)
CONFIG = {
    "environment": {"name": "toy", "seed": 1},
    "rollout_steps": 4,
}


def make_algorithm() -> MAPPO:
    return MAPPO(
        actor=Actor(obs_dim=2, n_actions=2, hidden_dim=8),
        critic=Critic(state_dim=2, hidden_dim=8),
        update_epochs=1,
    )


def optimizer_step(algorithm: MAPPO) -> None:
    algorithm.actor_optimizer.zero_grad()
    actor_loss = sum(
        parameter.square().sum()
        for parameter in algorithm.actor.parameters()
    )
    actor_loss.backward()
    algorithm.actor_optimizer.step()

    algorithm.critic_optimizer.zero_grad()
    critic_loss = sum(
        parameter.square().sum()
        for parameter in algorithm.critic.parameters()
    )
    critic_loss.backward()
    algorithm.critic_optimizer.step()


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


def test_checkpoint_overwrites_and_restores_complete_training_state(
    tmp_path,
):
    checkpoint_path = tmp_path / "folder with spaces" / "latest.pt"
    source = make_algorithm()
    optimizer_step(source)

    save_checkpoint(
        path=checkpoint_path,
        algorithm=source,
        completed_update=10,
        environment_steps=40,
        config=CONFIG,
        env_info=ENV_INFO,
    )
    optimizer_step(source)
    save_checkpoint(
        path=checkpoint_path,
        algorithm=source,
        completed_update=20,
        environment_steps=80,
        config=CONFIG,
        env_info=ENV_INFO,
    )

    files = list(checkpoint_path.parent.iterdir())
    assert files == [checkpoint_path]
    raw_checkpoint = torch.load(
        checkpoint_path,
        weights_only=True,
    )
    assert raw_checkpoint["algorithm"] == "mappo"
    assert raw_checkpoint["completed_update"] == 20

    restored = make_algorithm()
    progress = load_checkpoint(
        path=checkpoint_path,
        algorithm=restored,
        expected_config=CONFIG,
        expected_env_info=ENV_INFO,
        device="cpu",
    )

    assert progress.completed_update == 20
    assert progress.environment_steps == 80
    assert_nested_equal(
        source.actor.state_dict(),
        restored.actor.state_dict(),
    )
    assert_nested_equal(
        source.critic.state_dict(),
        restored.critic.state_dict(),
    )
    assert_nested_equal(
        source.actor_optimizer.state_dict(),
        restored.actor_optimizer.state_dict(),
    )
    assert_nested_equal(
        source.critic_optimizer.state_dict(),
        restored.critic_optimizer.state_dict(),
    )


def test_checkpoint_configuration_mismatch_fails_before_model_load(
    tmp_path,
):
    checkpoint_path = tmp_path / "latest.pt"
    source = make_algorithm()
    optimizer_step(source)
    save_checkpoint(
        path=checkpoint_path,
        algorithm=source,
        completed_update=10,
        environment_steps=40,
        config=CONFIG,
        env_info=ENV_INFO,
    )

    restored = make_algorithm()
    original_actor = deepcopy(restored.actor.state_dict())

    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(
            path=checkpoint_path,
            algorithm=restored,
            expected_config={**CONFIG, "rollout_steps": 8},
            expected_env_info=ENV_INFO,
            device="cpu",
        )

    assert_nested_equal(original_actor, restored.actor.state_dict())


def test_mappo_checkpoint_rejects_another_algorithm_before_load(
    tmp_path,
):
    checkpoint_path = tmp_path / "latest.pt"
    source = make_algorithm()
    save_checkpoint(
        path=checkpoint_path,
        algorithm=source,
        completed_update=1,
        environment_steps=1,
        config=CONFIG,
        env_info=ENV_INFO,
    )
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["algorithm"] = "q+fix-sum"
    torch.save(checkpoint, checkpoint_path)
    restored = make_algorithm()
    original_actor = deepcopy(restored.actor.state_dict())

    with pytest.raises(ValueError, match="not MAPPO"):
        load_checkpoint(
            path=checkpoint_path,
            algorithm=restored,
            expected_config=CONFIG,
            expected_env_info=ENV_INFO,
            device="cpu",
        )

    assert_nested_equal(original_actor, restored.actor.state_dict())


def test_known_version_one_mappo_checkpoint_still_loads(tmp_path):
    checkpoint_path = tmp_path / "legacy.pt"
    source = make_algorithm()
    optimizer_step(source)
    save_checkpoint(
        path=checkpoint_path,
        algorithm=source,
        completed_update=10,
        environment_steps=40,
        config=CONFIG,
        env_info=ENV_INFO,
    )
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["version"] = 1
    del checkpoint["algorithm"]
    torch.save(checkpoint, checkpoint_path)

    restored = make_algorithm()
    progress = load_checkpoint(
        path=checkpoint_path,
        algorithm=restored,
        expected_config=CONFIG,
        expected_env_info=ENV_INFO,
        device="cpu",
    )

    assert progress.completed_update == 10
    assert_nested_equal(source.actor.state_dict(), restored.actor.state_dict())


def test_train_saves_every_ten_updates_and_at_final(
    monkeypatch,
    tmp_path,
):
    saved_updates = []

    def record_checkpoint(**kwargs):
        saved_updates.append(kwargs["completed_update"])
        return tmp_path / "latest.pt"

    monkeypatch.setattr(
        train_module,
        "save_checkpoint",
        record_checkpoint,
    )

    train_module.train(
        updates=21,
        rollout_steps=1,
        seed=1,
        device_name="cpu",
        log_interval=100,
        checkpoint_path=tmp_path / "latest.pt",
    )

    assert saved_updates == [10, 20, 21]


def test_train_resume_uses_updates_as_total_target(tmp_path):
    checkpoint_path = tmp_path / "latest.pt"
    common_args = {
        "rollout_steps": 2,
        "seed": 5,
        "device_name": "cpu",
        "log_interval": 100,
        "checkpoint_path": checkpoint_path,
    }

    train_module.train(updates=2, **common_args)
    first = torch.load(checkpoint_path, weights_only=True)
    assert first["completed_update"] == 2
    assert first["environment_steps"] == 4

    train_module.train(updates=3, resume=True, **common_args)
    resumed = torch.load(checkpoint_path, weights_only=True)
    assert resumed["completed_update"] == 3
    assert resumed["environment_steps"] == 6

    with pytest.raises(ValueError, match="must be larger"):
        train_module.train(updates=3, resume=True, **common_args)


def test_resumed_toy_training_matches_uninterrupted_training(tmp_path):
    continuous_path = tmp_path / "continuous.pt"
    resumed_path = tmp_path / "resumed.pt"
    common_args = {
        "rollout_steps": 2,
        "seed": 11,
        "device_name": "cpu",
        "log_interval": 100,
    }

    train_module.train(
        updates=4,
        checkpoint_path=continuous_path,
        **common_args,
    )
    train_module.train(
        updates=2,
        checkpoint_path=resumed_path,
        **common_args,
    )
    train_module.train(
        updates=4,
        checkpoint_path=resumed_path,
        resume=True,
        **common_args,
    )

    continuous = torch.load(continuous_path, weights_only=True)
    resumed = torch.load(resumed_path, weights_only=True)

    assert resumed["completed_update"] == 4
    assert resumed["environment_steps"] == 8
    assert_nested_equal(continuous["actor"], resumed["actor"])
    assert_nested_equal(continuous["critic"], resumed["critic"])
    assert_nested_equal(
        continuous["actor_optimizer"],
        resumed["actor_optimizer"],
    )
    assert_nested_equal(
        continuous["critic_optimizer"],
        resumed["critic_optimizer"],
    )


def test_default_checkpoint_paths_separate_smac_runs():
    common_args = {
        "env_name": "smacv2",
        "rollout_steps": 256,
        "smac_race": "terran",
        "smac_n_units": 5,
        "smac_n_enemies": 5,
        "smac_difficulty": "7",
        "smac_reward_sparse": False,
        "smac_bootstrap_time_limit": False,
    }

    first_path = train_module.default_checkpoint_path(
        seed=1,
        **common_args,
    )
    second_path = train_module.default_checkpoint_path(
        seed=2,
        **common_args,
    )

    assert first_path == Path(
        "checkpoints/mappo/"
        "smacv2_terran_5v5_d7_dense_terminal_rollout256_seed1/"
        "latest.pt"
    )
    assert first_path != second_path

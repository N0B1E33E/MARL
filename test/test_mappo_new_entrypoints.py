import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.algo.MAPPO_new.actor import Actor
from src.algo.MAPPO_new.checkpoint import save_checkpoint
from src.algo.MAPPO_new.critic import Critic
from src.algo.MAPPO_new.mappo import MAPPO
from src.algo.MAPPO_new import evaluate as evaluation_module
from src.algo.MAPPO_new import train as training_module
from src.algo.MAPPO_new.evaluate import compare_untrained_and_checkpoint
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep
from src.envs.smacv2 import SMACv2ProtocolError


ENV_INFO = EnvInfo(
    n_agents=2,
    obs_dim=1,
    state_dim=1,
    n_actions=2,
    episode_limit=1,
)
TRAINING_SEED = 17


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


def small_training_args(checkpoint_path: Path, metrics_path: Path) -> dict:
    return {
        "updates": 1,
        "seed": 13,
        "device_name": "cpu",
        "log_interval": 100,
        "checkpoint_path": checkpoint_path,
        "metrics_path": metrics_path,
        "hidden_dim": 4,
        "transitions_per_update": 1,
        "update_epochs": 1,
    }


def checkpoint_config() -> dict:
    return {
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
        "hidden_dim": 4,
        "transitions_per_update": 1,
        "protocol_recovery": {"max_rebuilds_per_episode": 3},
        "mappo": {},
    }


def make_learner(actor: Actor) -> MAPPO:
    learner = MAPPO(
        actor=actor,
        critic=Critic(
            state_dim=1,
            obs_dim=1,
            n_agents=2,
            n_actions=2,
            hidden_dim=4,
        ),
        update_epochs=1,
    )
    learner.completed_updates = 3
    return learner


def trained_actor() -> Actor:
    actor = Actor(
        obs_dim=1,
        n_agents=2,
        n_actions=2,
        hidden_dim=4,
    )
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.output_layer.bias[1] = 1.0
    return actor


def save_evaluation_checkpoint(path: Path) -> None:
    save_checkpoint(
        path=path,
        learner=make_learner(trained_actor()),
        completed_update=3,
        environment_steps=30,
        completed_episodes=6,
        protocol_restarts=0,
        elapsed_seconds=12.0,
        config=checkpoint_config(),
        env_info=ENV_INFO,
        recent_returns=(0.0, 1.0),
        recent_wins=(0.0, 1.0),
        best_update=3,
        best_training_return=0.5,
        best_training_win_rate=0.5,
    )


class OneStepBattleEnv(MultiAgentEnv):
    def __init__(self, report_battle_won: bool = True) -> None:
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
        won = bool(np.all(action == 1))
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


def zero_policy_actor(
    env_info: EnvInfo,
    hidden_dim: int,
    device: torch.device,
) -> Actor:
    actor = Actor(
        obs_dim=env_info.obs_dim,
        n_agents=env_info.n_agents,
        n_actions=env_info.n_actions,
        hidden_dim=hidden_dim,
    ).to(device)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
    actor.requires_grad_(False)
    actor.eval()
    return actor


def test_toy_training_writes_isolated_checkpoint_and_jsonl(tmp_path):
    checkpoint_path = tmp_path / "mappo_new" / "latest.pt"
    metrics_path = tmp_path / "mappo_new" / "metrics.jsonl"

    training_args = small_training_args(checkpoint_path, metrics_path)
    training_args["transitions_per_update"] = 3
    result = training_module.train(**training_args)

    assert result["completed_update"] == 1
    assert result["completed_episodes"] == 3
    assert result["environment_steps"] == 3
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    best_checkpoint = torch.load(
        checkpoint_path.with_name("best.pt"),
        weights_only=True,
    )
    assert checkpoint["algorithm"] == "mappo_new"
    assert checkpoint["completed_update"] == 1
    assert checkpoint["config"]["transitions_per_update"] == 3
    assert checkpoint["config"]["mappo"][
        "rescale_critic_optimizer_state"
    ] is False
    assert best_checkpoint["completed_update"] == 1
    assert best_checkpoint["training_history"] == checkpoint[
        "training_history"
    ]
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["algorithm"] == "mappo_new"
    assert records[0]["update"] == 1
    assert records[0]["environment_steps"] == 3
    assert records[0]["rollout_transitions"] == 3
    assert records[0]["best_update"] == 1
    assert records[0]["elapsed_seconds"] >= 0.0


def test_final_rollout_uses_remaining_environment_step_budget(tmp_path):
    checkpoint_path = tmp_path / "budget" / "latest.pt"
    metrics_path = tmp_path / "budget" / "metrics.jsonl"
    training_args = small_training_args(checkpoint_path, metrics_path)
    training_args.update(
        {
            "updates": None,
            "max_environment_steps": 5,
            "transitions_per_update": 3,
        }
    )

    result = training_module.train(**training_args)

    assert result["completed_update"] == 2
    assert result["completed_episodes"] == 5
    assert result["environment_steps"] == 5
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["rollout_transitions"] for record in records] == [3, 2]


def test_toy_resume_matches_uninterrupted_training(tmp_path):
    continuous_path = tmp_path / "continuous.pt"
    resumed_path = tmp_path / "resumed.pt"
    continuous_args = small_training_args(
        continuous_path, tmp_path / "continuous.jsonl"
    )
    continuous_args["updates"] = 2
    split_args = small_training_args(
        resumed_path, tmp_path / "resumed.jsonl"
    )

    training_module.train(**continuous_args)
    training_module.train(**split_args)
    split_args.update({"updates": 2, "resume": True})
    resumed_result = training_module.train(**split_args)

    continuous = torch.load(continuous_path, weights_only=True)
    resumed = torch.load(resumed_path, weights_only=True)
    continuous_best = torch.load(
        continuous_path.with_name("continuous.best.pt"),
        weights_only=True,
    )
    resumed_best = torch.load(
        resumed_path.with_name("resumed.best.pt"),
        weights_only=True,
    )
    assert resumed_result["completed_update"] == 2
    assert resumed_result["environment_steps"] == 2
    assert_nested_equal(continuous["learner"], resumed["learner"])
    assert continuous["training_history"] == resumed["training_history"]
    assert continuous_best["completed_update"] == resumed_best[
        "completed_update"
    ]
    assert continuous_best["training_history"] == resumed_best[
        "training_history"
    ]
    assert_nested_equal(
        continuous_best["learner"],
        resumed_best["learner"],
    )
    records = [
        json.loads(line)
        for line in (tmp_path / "resumed.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["update"] for record in records] == [1, 2]


def test_resume_rejects_other_adam_rescale_ab_arm(tmp_path):
    checkpoint_path = tmp_path / "ab" / "latest.pt"
    metrics_path = tmp_path / "ab" / "metrics.jsonl"
    training_args = small_training_args(checkpoint_path, metrics_path)
    training_module.train(**training_args)
    training_args.update(
        {
            "updates": 2,
            "resume": True,
            "rescale_critic_optimizer_state": True,
        }
    )

    with pytest.raises(ValueError, match="configuration does not match"):
        training_module.train(**training_args)


def test_resume_preserves_best_if_best_was_saved_before_latest(tmp_path):
    checkpoint_path = tmp_path / "reconcile" / "latest.pt"
    metrics_path = tmp_path / "reconcile" / "metrics.jsonl"
    training_args = small_training_args(checkpoint_path, metrics_path)
    training_module.train(**training_args)

    best_path = checkpoint_path.with_name("best.pt")
    best_payload = torch.load(best_path, weights_only=True)
    best_payload["completed_update"] = 2
    best_payload["environment_steps"] = 2
    best_payload["completed_episodes"] = 2
    best_payload["learner"]["completed_updates"] = 2
    best_payload["training_history"]["best_update"] = 2
    best_payload["training_history"]["best_training_return"] += 100.0
    torch.save(best_payload, best_path)
    expected_best_bytes = best_path.read_bytes()

    training_args.update({"updates": 2, "resume": True})
    training_module.train(**training_args)

    latest_payload = torch.load(checkpoint_path, weights_only=True)
    assert latest_payload["completed_update"] == 2
    assert latest_payload["training_history"]["best_update"] == 2
    assert latest_payload["training_history"][
        "best_training_return"
    ] == pytest.approx(
        best_payload["training_history"]["best_training_return"]
    )
    assert best_path.read_bytes() == expected_best_bytes


def test_evaluation_is_balanced_recurrent_greedy_and_read_only(
    monkeypatch,
    tmp_path,
):
    checkpoint_path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(checkpoint_path)
    checkpoint_bytes = checkpoint_path.read_bytes()
    env = OneStepBattleEnv()
    build_arguments: list[dict] = []

    monkeypatch.setattr(evaluation_module, "_build_actor", zero_policy_actor)

    def build_environment(**kwargs):
        build_arguments.append(kwargs)
        return env

    monkeypatch.setattr(
        evaluation_module, "build_environment", build_environment
    )

    comparison = compare_untrained_and_checkpoint(
        checkpoint_path=checkpoint_path,
        episodes_per_model=4,
        evaluation_seed=222,
    )

    assert comparison.baseline.episodes == 4
    assert comparison.baseline.wins == 0
    assert comparison.checkpoint.episodes == 4
    assert comparison.checkpoint.wins == 4
    assert comparison.win_rate_difference == 1.0
    assert env.reset_count == 8
    assert env.close_count == 1
    assert len(build_arguments) == 1
    assert build_arguments[0]["seed"] == 222
    assert checkpoint_path.read_bytes() == checkpoint_bytes


def test_evaluation_recovers_only_protocol_failure(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(checkpoint_path)
    environments = [ProtocolFailureEnv(), OneStepBattleEnv()]
    environment_iterator = iter(environments)
    monkeypatch.setattr(evaluation_module, "_build_actor", zero_policy_actor)
    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        lambda **kwargs: next(environment_iterator),
    )

    comparison = compare_untrained_and_checkpoint(
        checkpoint_path=checkpoint_path,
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


@pytest.mark.parametrize(
    ("rescale_optimizer_state", "ab_arm"),
    ((False, "adamrescale0"), (True, "adamrescale1")),
)
def test_default_checkpoint_path_uses_transition_target_and_ab_arm(
    rescale_optimizer_state,
    ab_arm,
):
    path = training_module.default_checkpoint_path(
        env_name="smacv2",
        seed=1,
        transitions_per_update=3_200,
        rescale_critic_optimizer_state=rescale_optimizer_state,
        smac_race="terran",
        smac_n_units=5,
        smac_n_enemies=5,
        smac_difficulty="7",
        smac_reward_sparse=False,
        smac_bootstrap_time_limit=False,
    )

    assert path == Path(
        "checkpoints/mappo_new/"
        "smacv2_terran_5v5_d7_dense_terminal_"
        f"transitions3200_{ab_arm}_seed1/"
        "latest.pt"
    )


def test_evaluation_rejects_zero_episodes_before_loading():
    with pytest.raises(ValueError, match="at least 1"):
        compare_untrained_and_checkpoint(
            checkpoint_path="does-not-exist.pt",
            episodes_per_model=0,
        )

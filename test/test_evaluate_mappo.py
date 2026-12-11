import random

import numpy as np
import pytest
import torch

from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.critic import Critic
from src.algo.MAPPO.mappo import MAPPO
from src.checkpoint import (
    load_mappo_actor_checkpoint,
    save_checkpoint,
)
from src.envs.base import EnvInfo, MultiAgentEnv, TimeStep
from src.envs.smacv2 import SMACv2ProtocolError
from src import evaluate_mappo as evaluation_module
from src.evaluate_mappo import (
    MAPPOEvaluationRunner,
    compare_untrained_and_checkpoint,
)


ENV_INFO = EnvInfo(
    n_agents=2,
    obs_dim=1,
    state_dim=1,
    n_actions=2,
    episode_limit=1,
)
TRAINING_SEED = 17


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
        "rollout_steps": 4,
        "hidden_dim": 4,
        "mappo": {},
    }


def make_algorithm(actor: Actor) -> MAPPO:
    return MAPPO(
        actor=actor,
        critic=Critic(state_dim=1, hidden_dim=4),
        update_epochs=1,
    )


def save_evaluation_checkpoint(path, actor: Actor) -> None:
    save_checkpoint(
        path=path,
        algorithm=make_algorithm(actor),
        completed_update=3,
        environment_steps=30,
        config=checkpoint_config(),
        env_info=ENV_INFO,
    )


def greedy_actions(actor: Actor) -> np.ndarray:
    obs = torch.zeros(ENV_INFO.n_agents, ENV_INFO.obs_dim)
    avail_actions = torch.ones(
        ENV_INFO.n_agents,
        ENV_INFO.n_actions,
    )
    with torch.no_grad():
        return actor(obs, avail_actions).probs.argmax(dim=-1).numpy()


class OneStepBattleEnv(MultiAgentEnv):
    def __init__(
        self,
        winning_actions: np.ndarray,
        report_battle_won: bool = True,
        available_actions: np.ndarray | None = None,
        env_info: EnvInfo = ENV_INFO,
    ) -> None:
        self.winning_actions = winning_actions
        self.report_battle_won = report_battle_won
        self.available_actions = (
            np.ones((2, 2), dtype=np.float32)
            if available_actions is None
            else available_actions
        )
        self.env_info = env_info
        self.finished = True
        self.reset_count = 0
        self.close_count = 0

    def reset(self) -> TimeStep:
        self.finished = False
        self.reset_count += 1
        return TimeStep(
            obs=np.zeros((2, 1), dtype=np.float32),
            state=np.zeros(1, dtype=np.float32),
            avail_actions=self.available_actions,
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
        return self.env_info

    def close(self) -> None:
        self.close_count += 1


class ProtocolFailureEnv(OneStepBattleEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        raise SMACv2ProtocolError("simulated protocol loss")


class OrdinaryFailureEnv(OneStepBattleEnv):
    def step(self, action: np.ndarray) -> TimeStep:
        raise RuntimeError("ordinary evaluation failure")


def trained_actor_opposite_to_untrained() -> tuple[Actor, np.ndarray]:
    torch.manual_seed(TRAINING_SEED)
    baseline_actor = Actor(1, 2, hidden_dim=4)
    baseline_actions = greedy_actions(baseline_actor)
    assert np.all(baseline_actions == baseline_actions[0])
    trained_action = 1 - int(baseline_actions[0])

    trained_actor = Actor(1, 2, hidden_dim=4)
    with torch.no_grad():
        for parameter in trained_actor.parameters():
            parameter.zero_()
        trained_actor.network[-1].bias[trained_action] = 1.0
    winning_actions = np.full(2, trained_action, dtype=np.int64)
    assert not np.array_equal(baseline_actions, winning_actions)
    return trained_actor, winning_actions


def test_actor_checkpoint_loader_does_not_restore_random_state(tmp_path):
    trained_actor, _ = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)

    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    expected = (random.random(), np.random.random(), torch.rand(1))
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)

    loaded = load_mappo_actor_checkpoint(path)
    actual = (random.random(), np.random.random(), torch.rand(1))

    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    assert loaded.progress.completed_update == 3
    assert loaded.env_info == ENV_INFO
    for name, tensor in trained_actor.state_dict().items():
        assert torch.equal(loaded.actor_state[name], tensor)


def test_actor_checkpoint_loader_supports_known_legacy_version(tmp_path):
    trained_actor, _ = trained_actor_opposite_to_untrained()
    path = tmp_path / "legacy.pt"
    save_evaluation_checkpoint(path, trained_actor)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["version"] = 1
    del checkpoint["algorithm"]
    torch.save(checkpoint, path)

    loaded = load_mappo_actor_checkpoint(path)

    assert loaded.progress.completed_update == 3
    assert loaded.env_info == ENV_INFO
    for name, tensor in trained_actor.state_dict().items():
        assert torch.equal(loaded.actor_state[name], tensor)


def test_mappo_comparison_is_balanced_greedy_and_read_only(
    monkeypatch,
    tmp_path,
):
    trained_actor, winning_actions = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)
    checkpoint_bytes = path.read_bytes()
    env = OneStepBattleEnv(winning_actions)
    build_arguments: list[dict] = []

    def build_environment(**kwargs):
        build_arguments.append(kwargs)
        return env

    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        build_environment,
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
    assert env.reset_count == 8
    assert env.close_count == 1
    assert len(build_arguments) == 1
    assert build_arguments[0]["seed"] == 222
    assert build_arguments[0]["smac_race"] == "terran"
    assert path.read_bytes() == checkpoint_bytes


def test_mappo_greedy_actions_respect_availability_mask():
    actor = Actor(1, 2, hidden_dim=4)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.network[-1].bias[1] = 10.0
    available_actions = np.array(
        [[1.0, 0.0], [1.0, 0.0]],
        dtype=np.float32,
    )
    env = OneStepBattleEnv(
        winning_actions=np.zeros(2, dtype=np.int64),
        available_actions=available_actions,
    )

    episode_return, battle_won = MAPPOEvaluationRunner(
        env,
        actor,
    ).collect_episode()

    assert episode_return == 1.0
    assert battle_won is True


def test_mappo_comparison_recovers_protocol_loss(
    monkeypatch,
    tmp_path,
):
    trained_actor, winning_actions = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)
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


def test_mappo_comparison_requires_battle_won(monkeypatch, tmp_path):
    trained_actor, winning_actions = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)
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


def test_mappo_comparison_does_not_retry_ordinary_failure(
    monkeypatch,
    tmp_path,
):
    trained_actor, winning_actions = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)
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


def test_mappo_comparison_protocol_recovery_is_bounded(
    monkeypatch,
    tmp_path,
):
    trained_actor, winning_actions = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)
    environments = [
        ProtocolFailureEnv(winning_actions)
        for _ in range(
            evaluation_module.MAX_PROTOCOL_RECOVERIES_PER_EPISODE + 1
        )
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

    assert [env.close_count for env in environments] == [1, 1, 1, 1]


def test_mappo_recovery_rejects_environment_dimension_change(
    monkeypatch,
    tmp_path,
):
    trained_actor, winning_actions = trained_actor_opposite_to_untrained()
    path = tmp_path / "latest.pt"
    save_evaluation_checkpoint(path, trained_actor)
    mismatched_info = EnvInfo(
        n_agents=2,
        obs_dim=2,
        state_dim=1,
        n_actions=2,
        episode_limit=1,
    )
    environments = [
        ProtocolFailureEnv(winning_actions),
        OneStepBattleEnv(
            winning_actions,
            env_info=mismatched_info,
        ),
    ]
    iterator = iter(environments)
    monkeypatch.setattr(
        evaluation_module,
        "build_environment",
        lambda **kwargs: next(iterator),
    )

    with pytest.raises(RuntimeError, match="dimensions"):
        compare_untrained_and_checkpoint(
            checkpoint_path=path,
            episodes_per_model=1,
        )

    assert [env.close_count for env in environments] == [1, 1]


def test_mappo_comparison_rejects_zero_episodes_before_loading():
    with pytest.raises(ValueError, match="at least 1"):
        compare_untrained_and_checkpoint(
            checkpoint_path="does-not-exist.pt",
            episodes_per_model=0,
        )

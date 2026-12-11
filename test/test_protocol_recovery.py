from pathlib import Path

import pytest

from src import train as train_module
from src.envs.base import EnvInfo
from src.envs.smacv2 import SMACv2ProtocolError


ENV_INFO = EnvInfo(
    n_agents=2,
    obs_dim=3,
    state_dim=5,
    n_actions=4,
    episode_limit=20,
)


class FakeEnvironment:
    def __init__(
        self,
        info: EnvInfo = ENV_INFO,
        failure: RuntimeError | None = None,
        batch: object | None = None,
    ):
        self.info = info
        self.failure = failure
        self.batch = batch
        self.close_calls = 0

    def get_env_info(self) -> EnvInfo:
        return self.info

    def collect(self, rollout_steps: int) -> tuple[object, list[float]]:
        if self.failure is not None:
            raise self.failure
        return self.batch, [float(rollout_steps)]

    def close(self) -> None:
        self.close_calls += 1


def install_training_fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    environments: list[FakeEnvironment],
) -> dict[str, list]:
    environment_iter = iter(environments)
    records: dict[str, list] = {
        "builds": [],
        "runner_envs": [],
        "updated_batches": [],
        "checkpoints": [],
    }

    def build_environment(**kwargs):
        records["builds"].append(kwargs)
        return next(environment_iter)

    class FakeRunner:
        def __init__(self, env, actor, critic, device):
            self.env = env
            records["runner_envs"].append(env)

        def collect(self, rollout_steps):
            return self.env.collect(rollout_steps)

    def update(algorithm, batch):
        records["updated_batches"].append(batch)
        return {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy": 0.0,
        }

    def save_checkpoint(**kwargs):
        records["checkpoints"].append(kwargs)
        return tmp_path / "latest.pt"

    monkeypatch.setattr(
        train_module,
        "build_environment",
        build_environment,
    )
    monkeypatch.setattr(train_module, "RolloutRunner", FakeRunner)
    monkeypatch.setattr(train_module.MAPPO, "update", update)
    monkeypatch.setattr(
        train_module,
        "save_checkpoint",
        save_checkpoint,
    )
    return records


def run_one_update(tmp_path: Path) -> None:
    train_module.train(
        updates=1,
        rollout_steps=4,
        seed=1,
        device_name="cpu",
        log_interval=1,
        env_name="smacv2",
        checkpoint_path=tmp_path / "latest.pt",
    )


def test_protocol_failure_rebuilds_and_retries_same_update(
    monkeypatch,
    tmp_path,
):
    failed_env = FakeEnvironment(
        failure=SMACv2ProtocolError("connection lost")
    )
    replacement_env = FakeEnvironment(batch="complete-rollout")
    records = install_training_fakes(
        monkeypatch,
        tmp_path,
        [failed_env, replacement_env],
    )

    run_one_update(tmp_path)

    assert len(records["builds"]) == 2
    assert records["runner_envs"] == [failed_env, replacement_env]
    assert records["updated_batches"] == ["complete-rollout"]
    assert len(records["checkpoints"]) == 1
    assert records["checkpoints"][0]["completed_update"] == 1
    assert records["checkpoints"][0]["environment_steps"] == 4
    assert failed_env.close_calls == 1
    assert replacement_env.close_calls == 1


def test_unrelated_runtime_error_is_not_caught(monkeypatch, tmp_path):
    error = RuntimeError("unrelated runner bug")
    env = FakeEnvironment(failure=error)
    records = install_training_fakes(
        monkeypatch,
        tmp_path,
        [env],
    )

    with pytest.raises(RuntimeError, match="unrelated runner bug") as raised:
        run_one_update(tmp_path)

    assert raised.value is error
    assert len(records["builds"]) == 1
    assert records["updated_batches"] == []
    assert records["checkpoints"] == []
    assert env.close_calls == 1


def test_protocol_recovery_stops_after_three_rebuilds(
    monkeypatch,
    tmp_path,
):
    environments = [
        FakeEnvironment(
            failure=SMACv2ProtocolError(f"disconnect {index}")
        )
        for index in range(4)
    ]
    records = install_training_fakes(
        monkeypatch,
        tmp_path,
        environments,
    )

    with pytest.raises(RuntimeError, match="recovery limit exceeded"):
        run_one_update(tmp_path)

    assert len(records["builds"]) == 4
    assert records["runner_envs"] == environments
    assert records["updated_batches"] == []
    assert records["checkpoints"] == []
    assert [env.close_calls for env in environments] == [1, 1, 1, 1]


def test_protocol_recovery_rejects_env_info_mismatch(
    monkeypatch,
    tmp_path,
):
    original_env = FakeEnvironment(
        failure=SMACv2ProtocolError("connection lost")
    )
    mismatched_env = FakeEnvironment(
        info=EnvInfo(
            n_agents=3,
            obs_dim=3,
            state_dim=5,
            n_actions=4,
            episode_limit=20,
        )
    )
    records = install_training_fakes(
        monkeypatch,
        tmp_path,
        [original_env, mismatched_env],
    )

    with pytest.raises(
        RuntimeError,
        match="does not match the original environment",
    ):
        run_one_update(tmp_path)

    assert len(records["builds"]) == 2
    assert records["runner_envs"] == [original_env]
    assert records["updated_batches"] == []
    assert records["checkpoints"] == []
    assert original_env.close_calls == 1
    assert mismatched_env.close_calls == 1

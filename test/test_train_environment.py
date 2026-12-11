import pytest

from src.envs.toy_env import ToyEnv
from src import train as train_module


def test_build_environment_returns_toy_env():
    env = train_module.build_environment(
        env_name="toy",
        seed=3,
    )

    assert isinstance(env, ToyEnv)


def test_build_environment_passes_official_smacv2_options(monkeypatch):
    captured = {}
    sentinel = object()

    def fake_make_env(name, **kwargs):
        captured["name"] = name
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(train_module, "make_env", fake_make_env)

    result = train_module.build_environment(
        env_name="smacv2",
        seed=17,
        smac_race="zerg",
        smac_n_units=10,
        smac_n_enemies=11,
        smac_difficulty="8",
        smac_reward_sparse=True,
        smac_bootstrap_time_limit=True,
    )

    assert result is sentinel
    assert captured["name"] == "smacv2"
    kwargs = captured["kwargs"]
    assert kwargs["map_name"] == "10gen_zerg"
    assert kwargs["seed"] == 17
    assert kwargs["difficulty"] == "8"
    assert kwargs["reward_sparse"] is True
    assert kwargs["continuing_episode"] is True
    assert kwargs["bootstrap_time_limit"] is True
    assert kwargs["capability_config"]["n_units"] == 10
    assert kwargs["capability_config"]["n_enemies"] == 11
    assert kwargs["capability_config"]["team_gen"][
        "exception_unit_types"
    ] == ["baneling"]
    assert kwargs["action_mask"] is True


def test_build_environment_always_requests_episode_limit_label(monkeypatch):
    captured = {}

    def fake_make_env(name, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(train_module, "make_env", fake_make_env)
    train_module.build_environment(
        env_name="smacv2",
        seed=1,
        smac_bootstrap_time_limit=False,
    )

    assert captured["continuing_episode"] is True
    assert captured["bootstrap_time_limit"] is False


def test_build_environment_rejects_mismatched_generated_map(monkeypatch):
    monkeypatch.setattr(
        train_module,
        "make_env",
        lambda *args, **kwargs: object(),
    )

    with pytest.raises(ValueError, match="matching race map"):
        train_module.build_environment(
            env_name="smacv2",
            seed=1,
            smac_race="terran",
            smac_map="10gen_protoss",
        )


def test_build_environment_rejects_unknown_difficulty(monkeypatch):
    monkeypatch.setattr(
        train_module,
        "make_env",
        lambda *args, **kwargs: object(),
    )

    with pytest.raises(ValueError, match="1-9 or A"):
        train_module.build_environment(
            env_name="smacv2",
            seed=1,
            smac_difficulty="impossible",
        )


@pytest.mark.parametrize(
    ("argument", "value"),
    (
        ("updates", 0),
        ("rollout_steps", 0),
        ("log_interval", 0),
    ),
)
def test_train_rejects_non_positive_loop_sizes(argument, value):
    kwargs = {
        "updates": 1,
        "rollout_steps": 1,
        "seed": 1,
        "device_name": "cpu",
        "log_interval": 1,
    }
    kwargs[argument] = value

    with pytest.raises(ValueError, match="at least 1"):
        train_module.train(**kwargs)

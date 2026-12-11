import copy
import math
import random

import numpy as np
import pytest
import torch

from src.algo.MAPPO_new.actor import Actor
from src.algo.MAPPO_new.buffer import RolloutBatch
from src.algo.MAPPO_new.checkpoint import (
    load_actor_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from src.algo.MAPPO_new.critic import Critic
from src.algo.MAPPO_new.mappo import MAPPO, _masked_mean
from src.envs.base import EnvInfo


N_AGENTS = 2
OBS_DIM = 3
STATE_DIM = 4
N_ACTIONS = 3
HIDDEN_DIM = 8


def _make_learner(
    update_epochs: int = 3,
    rescale_critic_optimizer_state: bool = False,
) -> MAPPO:
    return MAPPO(
        actor=Actor(
            obs_dim=OBS_DIM,
            n_agents=N_AGENTS,
            n_actions=N_ACTIONS,
            hidden_dim=HIDDEN_DIM,
        ),
        critic=Critic(
            state_dim=STATE_DIM,
            obs_dim=OBS_DIM,
            n_agents=N_AGENTS,
            n_actions=N_ACTIONS,
            hidden_dim=HIDDEN_DIM,
        ),
        actor_lr=1e-3,
        critic_lr=1e-3,
        update_epochs=update_epochs,
        rescale_critic_optimizer_state=rescale_critic_optimizer_state,
    )


def _make_batch(learner: MAPPO) -> RolloutBatch:
    torch.manual_seed(71)
    batch_size = 2
    sequence_length = 3
    obs = torch.randn(
        batch_size, sequence_length, N_AGENTS, OBS_DIM
    )
    states = torch.randn(batch_size, sequence_length, STATE_DIM)
    avail_actions = torch.ones(
        batch_size, sequence_length, N_AGENTS, N_ACTIONS
    )
    previous_actions = torch.zeros_like(avail_actions)
    previous_actions[:, 1:, :, 1] = 1.0
    actions = torch.zeros(
        batch_size, sequence_length, N_AGENTS, dtype=torch.long
    )
    filled_masks = torch.ones(
        batch_size, sequence_length, N_AGENTS, dtype=torch.bool
    )
    active_masks = filled_masks.clone()

    with torch.no_grad():
        old_log_probs, _ = learner.actor.evaluate_sequence(
            obs=obs,
            previous_actions=previous_actions,
            avail_actions=avail_actions,
            actions=actions,
            initial_hidden=learner.actor.init_hidden(
                batch_size=batch_size, device="cpu"
            ),
            filled_masks=filled_masks,
            active_masks=active_masks,
        )
        old_normalized_values = learner.critic(
            states=states,
            obs=obs,
            avail_actions=avail_actions,
            active_masks=active_masks,
        )
        values = learner.value_normalizer.denormalize(
            old_normalized_values
        )

    next_values = torch.zeros_like(values)
    next_values[:, :-1] = values[:, 1:]
    rewards = torch.tensor(
        [[0.1, 0.2, 1.0], [1.0, 0.3, -0.2]],
        dtype=torch.float32,
    )
    terminated = torch.zeros(
        batch_size, sequence_length, dtype=torch.bool
    )
    terminated[:, -1] = True
    truncated = torch.zeros_like(terminated)
    return RolloutBatch(
        obs=obs,
        states=states,
        avail_actions=avail_actions,
        previous_actions=previous_actions,
        actions=actions,
        old_log_probs=old_log_probs,
        old_normalized_values=old_normalized_values,
        values=values,
        next_values=next_values,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        active_masks=active_masks,
        filled_masks=filled_masks,
    )


def _parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _any_parameter_changed(
    before: list[torch.Tensor], module: torch.nn.Module
) -> bool:
    return any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, module.parameters(), strict=True)
    )


def _assert_nested_equal(left: object, right: object) -> None:
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, list):
        assert isinstance(right, list)
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def _checkpoint_history() -> dict[str, object]:
    return {
        "recent_returns": (0.5, 1.5),
        "recent_wins": (0.0, 1.0),
        "best_update": 1,
        "best_training_return": 1.0,
        "best_training_win_rate": 0.5,
    }


def test_update_changes_networks_and_updates_value_norm_each_epoch() -> None:
    learner = _make_learner(update_epochs=4)
    batch = _make_batch(learner)
    actor_before = _parameters(learner.actor)
    critic_before = _parameters(learner.critic)

    metrics = learner.update(batch)

    assert learner.completed_updates == 1
    assert _any_parameter_changed(actor_before, learner.actor)
    assert _any_parameter_changed(critic_before, learner.critic)
    assert learner.value_normalizer.debiasing_term.item() == pytest.approx(
        1.0 - learner.value_normalizer.beta ** learner.update_epochs
    )
    assert set(metrics) == {
        "actor_loss",
        "critic_loss",
        "entropy",
        "approx_kl",
        "policy_clip_fraction",
        "value_clip_fraction",
        "actor_grad_norm",
        "critic_grad_norm",
        "loss",
        "explained_variance",
        "active_fraction",
    }
    assert all(math.isfinite(value) for value in metrics.values())


def test_masked_mean_ignores_nonfinite_unselected_values() -> None:
    values = torch.tensor([1.5, torch.nan, torch.inf])
    mask = torch.tensor([True, False, False])

    result = _masked_mean(values, mask)

    torch.testing.assert_close(result, torch.tensor(1.5))


def test_value_norm_update_preserves_raw_critic_predictions() -> None:
    learner = _make_learner(update_epochs=1)
    batch = _make_batch(learner)
    for optimizer in (learner.actor_optimizer, learner.critic_optimizer):
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = 0.0

    with torch.no_grad():
        normalized_before = learner.critic(
            states=batch.states,
            obs=batch.obs,
            avail_actions=batch.avail_actions,
            active_masks=batch.active_masks,
        )
        raw_before = learner.value_normalizer.denormalize(
            normalized_before
        ).clone()
        normalizer_before = {
            name: value.detach().clone()
            for name, value in learner.value_normalizer.state_dict().items()
        }

    metrics = learner.update(batch)

    with torch.no_grad():
        normalized_after = learner.critic(
            states=batch.states,
            obs=batch.obs,
            avail_actions=batch.avail_actions,
            active_masks=batch.active_masks,
        )
        raw_after = learner.value_normalizer.denormalize(normalized_after)

    assert any(
        not torch.equal(
            learner.value_normalizer.state_dict()[name],
            old_value,
        )
        for name, old_value in normalizer_before.items()
    )
    torch.testing.assert_close(raw_after, raw_before, rtol=1e-5, atol=1e-5)
    assert metrics["value_clip_fraction"] == pytest.approx(0.0)


@pytest.mark.parametrize("rescale_optimizer_state", (False, True))
def test_adam_state_rescale_ablation(
    rescale_optimizer_state: bool,
) -> None:
    learner = _make_learner(
        update_epochs=1,
        rescale_critic_optimizer_state=rescale_optimizer_state,
    )
    learner.update(_make_batch(learner))
    output_layer = learner.critic.output_layer
    old_standard_deviation = learner.value_normalizer.statistics(
        output_layer.weight
    )[1]
    state_before = {
        parameter: {
            "exp_avg": learner.critic_optimizer.state[parameter][
                "exp_avg"
            ].clone(),
            "exp_avg_sq": learner.critic_optimizer.state[parameter][
                "exp_avg_sq"
            ].clone(),
        }
        for parameter in (output_layer.weight, output_layer.bias)
    }
    returns = torch.tensor(
        [
            [[-100.0, 100.0], [-80.0, 80.0]],
            [[-60.0, 60.0], [-40.0, 40.0]],
        ]
    )

    learner._update_value_normalizer(returns, torch.ones_like(returns))

    new_standard_deviation = learner.value_normalizer.statistics(
        output_layer.weight
    )[1]
    scale = old_standard_deviation / new_standard_deviation
    assert scale.item() != pytest.approx(1.0)
    for parameter in (output_layer.weight, output_layer.bias):
        optimizer_state = learner.critic_optimizer.state[parameter]
        expected_scale = scale if rescale_optimizer_state else 1.0
        expected_scale_squared = (
            scale.square() if rescale_optimizer_state else 1.0
        )
        torch.testing.assert_close(
            optimizer_state["exp_avg"],
            state_before[parameter]["exp_avg"] * expected_scale,
        )
        torch.testing.assert_close(
            optimizer_state["exp_avg_sq"],
            state_before[parameter]["exp_avg_sq"]
            * expected_scale_squared,
        )


@pytest.mark.parametrize(
    "field_name",
    ("obs", "old_log_probs", "values"),
)
def test_nonfinite_batch_fails_before_mutating_learner(
    field_name: str,
) -> None:
    learner = _make_learner(update_epochs=1)
    batch = _make_batch(learner)
    getattr(batch, field_name).reshape(-1)[0] = torch.inf
    before = copy.deepcopy(learner.state_dict())

    with pytest.raises(ValueError, match="finite"):
        learner.update(batch)

    _assert_nested_equal(before, learner.state_dict())


def test_checkpoint_roundtrip_restores_complete_learner_state(
    tmp_path,
) -> None:
    learner = _make_learner()
    learner.update(_make_batch(learner))
    expected_state = learner.state_dict()
    checkpoint_path = tmp_path / "latest.pt"
    config = {"environment": {"name": "toy", "seed": 3}}
    env_info = EnvInfo(
        n_agents=N_AGENTS,
        obs_dim=OBS_DIM,
        state_dim=STATE_DIM,
        n_actions=N_ACTIONS,
        episode_limit=3,
    )
    save_checkpoint(
        path=checkpoint_path,
        learner=learner,
        completed_update=1,
        environment_steps=6,
        completed_episodes=2,
        protocol_restarts=1,
        elapsed_seconds=12.5,
        config=config,
        env_info=env_info,
        **_checkpoint_history(),
    )

    restored = _make_learner()
    progress = load_checkpoint(
        path=checkpoint_path,
        learner=restored,
        expected_config=config,
        expected_env_info=env_info,
        device="cpu",
    )

    assert progress.completed_update == 1
    assert progress.environment_steps == 6
    assert progress.completed_episodes == 2
    assert progress.protocol_restarts == 1
    assert progress.elapsed_seconds == pytest.approx(12.5)
    assert progress.recent_returns == (0.5, 1.5)
    assert progress.recent_wins == (0.0, 1.0)
    assert progress.best_update == 1
    assert progress.best_training_return == pytest.approx(1.0)
    assert progress.best_training_win_rate == pytest.approx(0.5)
    _assert_nested_equal(expected_state, restored.state_dict())


def test_wrong_algorithm_is_rejected_before_mutating_learner(tmp_path) -> None:
    learner = _make_learner(update_epochs=1)
    learner.update(_make_batch(learner))
    config = {"environment": {"name": "toy", "seed": 3}}
    env_info = EnvInfo(N_AGENTS, OBS_DIM, STATE_DIM, N_ACTIONS, 3)
    checkpoint_path = tmp_path / "latest.pt"
    save_checkpoint(
        checkpoint_path,
        learner,
        completed_update=1,
        environment_steps=6,
        completed_episodes=2,
        protocol_restarts=0,
        elapsed_seconds=1.0,
        config=config,
        env_info=env_info,
        **_checkpoint_history(),
    )
    payload = torch.load(checkpoint_path, weights_only=True)
    payload["algorithm"] = "q+fix-sum"
    wrong_path = tmp_path / "wrong.pt"
    torch.save(payload, wrong_path)

    target = _make_learner(update_epochs=1)
    before = target.state_dict()
    with pytest.raises(ValueError, match="not MAPPO_new"):
        load_checkpoint(
            wrong_path,
            target,
            expected_config=config,
            expected_env_info=env_info,
            device="cpu",
        )
    _assert_nested_equal(before, target.state_dict())


def test_nonfinite_checkpoint_is_rejected_before_mutating_learner(
    tmp_path,
) -> None:
    learner = _make_learner(update_epochs=1)
    learner.update(_make_batch(learner))
    config = {"environment": {"name": "toy", "seed": 3}}
    env_info = EnvInfo(N_AGENTS, OBS_DIM, STATE_DIM, N_ACTIONS, 3)
    checkpoint_path = tmp_path / "latest.pt"
    save_checkpoint(
        checkpoint_path,
        learner,
        completed_update=1,
        environment_steps=6,
        completed_episodes=2,
        protocol_restarts=0,
        elapsed_seconds=1.0,
        config=config,
        env_info=env_info,
        **_checkpoint_history(),
    )
    payload = torch.load(checkpoint_path, weights_only=True)
    payload["learner"]["value_normalizer"]["running_mean_sq"] = torch.tensor(
        torch.inf,
        dtype=torch.float64,
    )
    invalid_path = tmp_path / "nonfinite.pt"
    torch.save(payload, invalid_path)

    target = _make_learner(update_epochs=1)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="finite"):
        load_checkpoint(
            invalid_path,
            target,
            expected_config=config,
            expected_env_info=env_info,
            device="cpu",
        )

    _assert_nested_equal(before, target.state_dict())


def test_version_one_checkpoint_is_evaluation_only(tmp_path) -> None:
    learner = _make_learner(update_epochs=1)
    learner.update(_make_batch(learner))
    checkpoint_path = tmp_path / "latest.pt"
    config = {"environment": {"name": "toy", "seed": 3}}
    env_info = EnvInfo(N_AGENTS, OBS_DIM, STATE_DIM, N_ACTIONS, 3)
    save_checkpoint(
        checkpoint_path,
        learner,
        completed_update=1,
        environment_steps=6,
        completed_episodes=2,
        protocol_restarts=0,
        elapsed_seconds=1.0,
        config=config,
        env_info=env_info,
        **_checkpoint_history(),
    )
    payload = torch.load(checkpoint_path, weights_only=True)
    payload["version"] = 1
    version_one_path = tmp_path / "version-one.pt"
    torch.save(payload, version_one_path)

    target = _make_learner(update_epochs=1)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="checkpoint version"):
        load_checkpoint(
            version_one_path,
            target,
            expected_config=config,
            expected_env_info=env_info,
            device="cpu",
        )

    _assert_nested_equal(before, target.state_dict())
    actor_checkpoint = load_actor_checkpoint(version_one_path)
    assert actor_checkpoint.progress.completed_update == 1
    _assert_nested_equal(
        actor_checkpoint.actor_state,
        learner.actor.state_dict(),
    )


def test_actor_only_load_does_not_mutate_random_state(tmp_path) -> None:
    learner = _make_learner(update_epochs=1)
    learner.update(_make_batch(learner))
    checkpoint_path = tmp_path / "latest.pt"
    config = {"environment": {"name": "toy", "seed": 3}}
    env_info = EnvInfo(N_AGENTS, OBS_DIM, STATE_DIM, N_ACTIONS, 3)
    save_checkpoint(
        checkpoint_path,
        learner,
        completed_update=1,
        environment_steps=6,
        completed_episodes=2,
        protocol_restarts=0,
        elapsed_seconds=1.0,
        config=config,
        env_info=env_info,
        **_checkpoint_history(),
    )

    random.seed(501)
    np.random.seed(502)
    torch.manual_seed(503)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()

    actor_checkpoint = load_actor_checkpoint(checkpoint_path)

    assert actor_checkpoint.progress.completed_update == 1
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert torch.equal(torch.get_rng_state(), torch_before)

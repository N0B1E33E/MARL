import pytest
import torch

from src.algo.MAPPO_new import Actor, Critic, ValueNorm


def test_actor_builds_observation_previous_action_and_agent_id_inputs() -> None:
    actor = Actor(obs_dim=2, n_agents=2, n_actions=3, hidden_dim=4)
    obs = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    previous = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])

    inputs = actor.build_inputs(obs, previous)

    assert inputs.shape == (1, 2, 7)
    torch.testing.assert_close(
        inputs[0, 0], torch.tensor([1., 2., 0., 1., 0., 1., 0.])
    )
    torch.testing.assert_close(
        inputs[0, 1], torch.tensor([3., 4., 1., 0., 0., 0., 1.])
    )


def test_actor_step_api_returns_expected_shapes_and_respects_action_mask() -> None:
    torch.manual_seed(4)
    actor = Actor(obs_dim=3, n_agents=2, n_actions=3, hidden_dim=5)
    obs = torch.randn(4, 2, 3)
    previous = torch.zeros(4, 2, 3)
    available = torch.tensor([[[1., 0., 0.], [0., 1., 0.]]]).expand(4, -1, -1)
    hidden = actor.init_hidden(batch_size=4, device="cpu")

    actions, log_probs, next_hidden = actor.select_action(
        obs, previous, hidden, available
    )
    greedy_actions, greedy_log_probs, greedy_hidden = actor.greedy_action(
        obs, previous, hidden, available
    )

    assert actions.shape == log_probs.shape == (4, 2)
    assert next_hidden.shape == (4, 2, 5)
    assert torch.equal(actions, torch.tensor([[0, 1]]).expand(4, -1))
    assert greedy_actions.shape == greedy_log_probs.shape == (4, 2)
    assert greedy_hidden.shape == (4, 2, 5)
    assert torch.equal(greedy_actions, torch.tensor([[0, 1]]).expand(4, -1))


def test_actor_rejects_agent_without_available_action() -> None:
    actor = Actor(obs_dim=3, n_agents=2, n_actions=3, hidden_dim=5)
    with pytest.raises(ValueError, match="at least one available action"):
        actor.select_action(
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2, 3),
            actor.init_hidden(1, "cpu"),
            torch.zeros(1, 2, 3),
        )


def test_actor_sequence_padding_does_not_advance_hidden_state() -> None:
    torch.manual_seed(8)
    actor = Actor(obs_dim=2, n_agents=2, n_actions=2, hidden_dim=4)
    obs = torch.randn(1, 3, 2, 2)
    changed_obs = obs.clone()
    changed_obs[:, 1] = 1000.0
    previous = torch.zeros(1, 3, 2, 2)
    available = torch.ones(1, 3, 2, 2)
    actions = torch.zeros(1, 3, 2, dtype=torch.long)
    initial_hidden = actor.init_hidden(1, "cpu")
    filled = torch.tensor([[[1., 1.], [0., 0.], [1., 1.]]])
    active = torch.ones_like(filled)

    log_probs, entropies = actor.evaluate_sequence(
        obs, previous, available, actions, initial_hidden, filled, active
    )
    changed_log_probs, changed_entropies = actor.evaluate_sequence(
        changed_obs,
        previous,
        available,
        actions,
        initial_hidden,
        filled,
        active,
    )

    assert log_probs.shape == entropies.shape == (1, 3, 2)
    torch.testing.assert_close(log_probs[:, 2], changed_log_probs[:, 2])
    torch.testing.assert_close(entropies[:, 2], changed_entropies[:, 2])


def test_actor_sequence_resets_dead_agent_hidden_state() -> None:
    torch.manual_seed(9)
    actor = Actor(obs_dim=2, n_agents=2, n_actions=2, hidden_dim=4)
    obs = torch.randn(1, 3, 2, 2)
    changed_obs = obs.clone()
    changed_obs[:, 1, 0] = 1000.0
    previous = torch.zeros(1, 3, 2, 2)
    available = torch.ones(1, 3, 2, 2)
    available[:, 1:, 0, 1] = 0.0
    actions = torch.zeros(1, 3, 2, dtype=torch.long)
    filled = torch.ones(1, 3, 2)
    active = torch.tensor([[[1., 1.], [0., 1.], [0., 1.]]])
    hidden = actor.init_hidden(1, "cpu")

    log_probs, _ = actor.evaluate_sequence(
        obs, previous, available, actions, hidden, filled, active
    )
    changed_log_probs, _ = actor.evaluate_sequence(
        changed_obs,
        previous,
        available,
        actions,
        hidden,
        filled,
        active,
    )

    torch.testing.assert_close(
        log_probs[:, 2, 0], changed_log_probs[:, 2, 0]
    )


def test_critic_zeros_dead_agent_features_except_identity() -> None:
    critic = Critic(
        state_dim=2, obs_dim=3, n_agents=2, n_actions=3, hidden_dim=5
    )
    states = torch.tensor([[7.0, 8.0]])
    obs = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    available = torch.ones(1, 2, 3)
    active = torch.tensor([[1.0, 0.0]])

    inputs = critic.build_inputs(states, obs, available, active)
    values = critic(states, obs, available, active)

    assert inputs.shape == (1, 2, 10)
    assert values.shape == (1, 2)
    torch.testing.assert_close(inputs[0, 1, :-2], torch.zeros(8))
    torch.testing.assert_close(inputs[0, 1, -2:], torch.tensor([0.0, 1.0]))


def test_critic_supports_unbatched_and_sequence_prefixes() -> None:
    critic = Critic(
        state_dim=2, obs_dim=3, n_agents=2, n_actions=3, hidden_dim=5
    )

    unbatched = critic(
        torch.zeros(2),
        torch.zeros(2, 3),
        torch.ones(2, 3),
        torch.ones(2),
    )
    sequenced = critic(
        torch.zeros(4, 6, 2),
        torch.zeros(4, 6, 2, 3),
        torch.ones(4, 6, 2, 3),
        torch.ones(4, 6, 2),
    )

    assert unbatched.shape == (2,)
    assert sequenced.shape == (4, 6, 2)


def test_value_norm_masked_update_and_round_trip() -> None:
    value_norm = ValueNorm(epsilon=1e-8)
    values = torch.tensor([[1.0, 100.0], [3.0, 5.0]])
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])

    value_norm.update(values, mask)

    expected_debiasing = torch.tensor(
        1.0 - value_norm.beta, dtype=torch.float64
    )
    torch.testing.assert_close(
        value_norm.debiasing_term,
        expected_debiasing,
    )
    mean, standard_deviation = value_norm.statistics(values)
    torch.testing.assert_close(mean, torch.tensor(3.0))
    torch.testing.assert_close(
        standard_deviation.square(), torch.tensor(8.0 / 3.0)
    )
    normalized = value_norm.normalize(values)
    torch.testing.assert_close(value_norm.denormalize(normalized), values)


def test_value_norm_uses_debiased_ema_and_variance_floor() -> None:
    value_norm = ValueNorm(beta=0.5)

    value_norm.update(torch.tensor([1.0, 3.0]), torch.ones(2))
    value_norm.update(torch.tensor([5.0, 7.0]), torch.ones(2))

    reference = torch.zeros(())
    mean, standard_deviation = value_norm.statistics(reference)
    expected_mean = torch.tensor((0.5 * 2.0 + 6.0) / 1.5)
    expected_mean_sq = torch.tensor((0.5 * 5.0 + 37.0) / 1.5)
    torch.testing.assert_close(mean, expected_mean)
    torch.testing.assert_close(
        standard_deviation.square(),
        expected_mean_sq - expected_mean.square(),
    )
    torch.testing.assert_close(
        value_norm.debiasing_term,
        torch.tensor(0.75, dtype=torch.float64),
    )

    constant_norm = ValueNorm(beta=0.5)
    constant_norm.update(torch.ones(4), torch.ones(4))
    _, constant_standard_deviation = constant_norm.statistics(reference)
    torch.testing.assert_close(
        constant_standard_deviation,
        torch.tensor(0.1),
    )


def test_value_norm_state_dict_round_trip_and_empty_mask_failure() -> None:
    source = ValueNorm()
    source.update(torch.tensor([2.0, 4.0]), torch.ones(2))
    restored = ValueNorm()
    restored.load_state_dict(source.state_dict())

    torch.testing.assert_close(restored.running_mean, source.running_mean)
    torch.testing.assert_close(
        restored.running_mean_sq,
        source.running_mean_sq,
    )
    torch.testing.assert_close(
        restored.debiasing_term,
        source.debiasing_term,
    )
    with pytest.raises(ValueError, match="at least one value"):
        restored.update(torch.ones(2), torch.zeros(2))


def test_value_norm_rejects_nonfinite_update_without_mutation() -> None:
    value_norm = ValueNorm()
    before = {
        name: value.detach().clone()
        for name, value in value_norm.state_dict().items()
    }

    with pytest.raises(ValueError, match="finite"):
        value_norm.update(
            torch.tensor([1.0, torch.inf]),
            torch.ones(2),
        )

    for name, expected in before.items():
        torch.testing.assert_close(value_norm.state_dict()[name], expected)

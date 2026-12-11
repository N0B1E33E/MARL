import math

import pytest
import torch

from src.algo.qfix import (
    Episode,
    QFIXLearner,
    QPlusFixSumMixer,
    RecurrentQAgent,
    build_td_lambda_targets,
    collate_episodes,
)


def make_train_episode(length: int, seed: int) -> Episode:
    generator = torch.Generator().manual_seed(seed)
    avail_actions = torch.ones(length + 1, 2, 3)
    avail_actions[-1] = 0.0
    return Episode(
        obs=torch.randn(length + 1, 2, 4, generator=generator),
        states=torch.randn(length + 1, 5, generator=generator),
        avail_actions=avail_actions,
        actions=torch.randint(0, 3, (length, 2), generator=generator),
        rewards=torch.randn(length, generator=generator) + 1.0,
        terminated=torch.tensor(
            [False] * (length - 1) + [True], dtype=torch.bool
        ),
        truncated=torch.zeros(length, dtype=torch.bool),
    )


def make_learner(target_update_interval: int = 2) -> QFIXLearner:
    return QFIXLearner(
        RecurrentQAgent(4, 2, 3, hidden_dim=8),
        QPlusFixSumMixer(5, 2, 3, hidden_dim=8),
        learning_rate=3e-3,
        td_lambda=0.6,
        target_update_interval_episodes=target_update_interval,
    )


def test_td_lambda_terminal_truncation_and_padding():
    rewards = torch.tensor([[1.0, 2.0, 99.0], [1.0, 2.0, 99.0]])
    next_values = torch.tensor([[10.0, 20.0, 99.0], [10.0, 20.0, 99.0]])
    terminated = torch.tensor([[False, True, False], [False, False, False]])
    filled = torch.tensor([[True, True, False], [True, True, False]])

    targets = build_td_lambda_targets(
        rewards,
        next_values,
        terminated,
        filled,
        gamma=0.5,
        td_lambda=1.0,
    )

    assert torch.allclose(targets[0], torch.tensor([2.0, 2.0, 0.0]))
    assert torch.allclose(targets[1], torch.tensor([7.0, 12.0, 0.0]))


def test_learner_updates_online_network_and_hard_syncs_targets():
    torch.manual_seed(11)
    batch = collate_episodes(
        [make_train_episode(2, 1), make_train_episode(4, 2)]
    )
    learner = make_learner(target_update_interval=2)

    first_metrics = learner.update(batch, episode_count=1)
    assert first_metrics["target_updated"] == 0.0
    assert all(math.isfinite(value) for value in first_metrics.values())
    assert any(
        not torch.equal(online, target)
        for online, target in zip(
            learner.agent.parameters(), learner.target_agent.parameters()
        )
    )

    second_metrics = learner.update(batch, episode_count=2)
    assert second_metrics["target_updated"] == 1.0
    for online, target in zip(
        learner.agent.parameters(), learner.target_agent.parameters()
    ):
        assert torch.equal(online, target)
    for online, target in zip(
        learner.mixer.parameters(), learner.target_mixer.parameters()
    ):
        assert torch.equal(online, target)


def test_double_q_uses_online_argmax_and_target_evaluation():
    agent = RecurrentQAgent(1, 1, 2, hidden_dim=4)
    mixer = QPlusFixSumMixer(1, 1, 2, hidden_dim=4)
    with torch.no_grad():
        for parameter in agent.parameters():
            parameter.zero_()
        agent.output_layer.bias.copy_(torch.tensor([0.0, 5.0]))
        for parameter in mixer.parameters():
            parameter.zero_()

    learner = QFIXLearner(
        agent,
        mixer,
        gamma=1.0,
        td_lambda=0.0,
        target_update_interval_episodes=100,
    )
    with torch.no_grad():
        learner.target_agent.output_layer.bias.copy_(torch.tensor([10.0, 0.0]))

    episode = Episode(
        obs=torch.zeros(2, 1, 1),
        states=torch.zeros(2, 1),
        avail_actions=torch.ones(2, 1, 2),
        actions=torch.zeros(1, 1, dtype=torch.long),
        rewards=torch.zeros(1),
        terminated=torch.tensor([False]),
        truncated=torch.tensor([True]),
    )
    metrics = learner.update(
        collate_episodes([episode]),
        episode_count=1,
    )

    # Online selects action 1; target evaluates it as zero. A target-network
    # argmax would instead yield approximately ten.
    assert abs(metrics["target_mean"]) < 1e-5


def test_loss_uses_official_half_masked_mean_squared_error():
    agent = RecurrentQAgent(1, 1, 2, hidden_dim=4)
    mixer = QPlusFixSumMixer(1, 1, 2, hidden_dim=4)
    with torch.no_grad():
        for parameter in agent.parameters():
            parameter.zero_()
        agent.output_layer.bias.copy_(torch.tensor([2.0, 1.0]))
        for parameter in mixer.parameters():
            parameter.zero_()

    learner = QFIXLearner(
        agent,
        mixer,
        target_update_interval_episodes=100,
    )
    episode = Episode(
        obs=torch.zeros(2, 1, 1),
        states=torch.zeros(2, 1),
        avail_actions=torch.tensor([[[1.0, 1.0]], [[0.0, 0.0]]]),
        actions=torch.zeros(1, 1, dtype=torch.long),
        rewards=torch.zeros(1),
        terminated=torch.tensor([True]),
        truncated=torch.tensor([False]),
    )

    metrics = learner.update(
        collate_episodes([episode]),
        episode_count=1,
    )

    assert metrics["loss"] == pytest.approx(2.0)


def test_truncated_transition_requires_bootstrap_action_set():
    learner = make_learner()
    episode = Episode(
        obs=torch.zeros(2, 2, 4),
        states=torch.zeros(2, 5),
        avail_actions=torch.cat(
            (torch.ones(1, 2, 3), torch.zeros(1, 2, 3)), dim=0
        ),
        actions=torch.zeros(1, 2, dtype=torch.long),
        rewards=torch.zeros(1),
        terminated=torch.tensor([False]),
        truncated=torch.tensor([True]),
    )
    with pytest.raises(ValueError, match="truncated"):
        learner.update(
            collate_episodes([episode]),
            episode_count=1,
        )


def test_learner_state_dict_restores_online_target_and_optimizer():
    torch.manual_seed(23)
    batch = collate_episodes([make_train_episode(3, 5)])
    learner = make_learner()
    learner.update(batch, episode_count=1)

    restored = make_learner()
    restored.load_state_dict(learner.state_dict())
    assert restored.completed_updates == learner.completed_updates
    assert (
        restored.last_target_update_episode
        == learner.last_target_update_episode
    )
    for restored_parameter, parameter in zip(
        restored.agent.parameters(), learner.agent.parameters()
    ):
        assert torch.equal(restored_parameter, parameter)
    for restored_parameter, parameter in zip(
        restored.target_mixer.parameters(), learner.target_mixer.parameters()
    ):
        assert torch.equal(restored_parameter, parameter)
    assert restored.optimizer.state_dict()["state"].keys() == (
        learner.optimizer.state_dict()["state"].keys()
    )

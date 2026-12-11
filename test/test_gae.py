import pytest
import torch

from src.algo.MAPPO.gae import compute_gae


def test_gae_with_natural_termination():
    rewards = torch.tensor([0.0, 1.0])
    values = torch.tensor([0.4, 0.6])
    next_values = torch.tensor([0.6, 0.0])
    terminated = torch.tensor([0.0, 1.0])
    truncated = torch.tensor([0.0, 0.0])

    advantages, returns = compute_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        terminated=terminated,
        truncated=truncated,
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(
        advantages,
        torch.tensor([0.5702, 0.4]),
        atol=1e-4,
    )
    assert torch.allclose(
        returns,
        torch.tensor([0.9702, 1.0]),
        atol=1e-4,
    )


def test_truncation_bootstraps_without_crossing_episode_boundary():
    rewards = torch.tensor([0.5])
    values = torch.tensor([0.2])
    next_values = torch.tensor([0.4])
    terminated = torch.tensor([0.0])
    truncated = torch.tensor([1.0])

    advantages, returns = compute_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        terminated=terminated,
        truncated=truncated,
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(
        advantages,
        torch.tensor([0.696]),
        atol=1e-4,
    )
    assert torch.allclose(
        returns,
        torch.tensor([0.896]),
        atol=1e-4,
    )


def test_gae_does_not_cross_into_the_next_episode():
    rewards = torch.tensor([0.5, 10.0])
    values = torch.tensor([0.2, 0.0])
    next_values = torch.tensor([0.4, 0.0])
    terminated = torch.tensor([0.0, 1.0])
    truncated = torch.tensor([1.0, 0.0])

    advantages, returns = compute_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        terminated=terminated,
        truncated=truncated,
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(
        advantages,
        torch.tensor([0.696, 10.0]),
        atol=1e-4,
    )
    assert torch.allclose(
        returns,
        torch.tensor([0.896, 10.0]),
        atol=1e-4,
    )


def test_gae_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="values must have shape"):
        compute_gae(
            rewards=torch.zeros(2),
            values=torch.zeros(2, 1),
            next_values=torch.zeros(2),
            terminated=torch.zeros(2),
            truncated=torch.zeros(2),
        )

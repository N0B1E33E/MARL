import pytest
import torch

from src.algo.MAPPO.actor import Actor


def test_evaluate_actions_recomputes_log_probs_with_gradients():
    torch.manual_seed(42)

    actor = Actor(
        obs_dim=2,
        n_actions=2,
        hidden_dim=64,
    )
    obs = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    avail_actions = torch.ones(2, 2)

    with torch.no_grad():
        actions, old_log_probs = actor.select_action(
            obs,
            avail_actions,
        )

    new_log_probs, entropy = actor.evaluate_actions(
        obs,
        avail_actions,
        actions,
    )

    assert new_log_probs.shape == (2,)
    assert entropy.shape == (2,)
    assert new_log_probs.requires_grad
    assert entropy.requires_grad
    assert torch.allclose(new_log_probs, old_log_probs)
    assert torch.all(entropy >= 0)

    loss = -(new_log_probs.mean() + 0.01 * entropy.mean())
    loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in actor.parameters()
    )


def test_evaluate_actions_respects_action_mask():
    actor = Actor(
        obs_dim=2,
        n_actions=2,
        hidden_dim=64,
    )
    obs = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    avail_actions = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    actions = torch.tensor([0, 1])

    log_probs, entropy = actor.evaluate_actions(
        obs,
        avail_actions,
        actions,
    )

    assert torch.allclose(log_probs, torch.zeros(2))
    assert torch.allclose(entropy, torch.zeros(2))


def test_actor_rejects_agent_without_available_actions():
    actor = Actor(
        obs_dim=2,
        n_actions=2,
        hidden_dim=64,
    )

    with pytest.raises(ValueError, match="at least one available action"):
        actor(
            obs=torch.tensor([[1.0, 0.0]]),
            avail_actions=torch.zeros(1, 2),
        )

import pytest
import torch

from src.algo.MAPPO_new.buffer import Episode, RolloutBuffer
from src.algo.MAPPO_new.gae import compute_gae


def make_episode(
    length: int,
    *,
    truncated: bool = False,
    offset: float = 0.0,
) -> Episode:
    n_agents = 2
    obs_dim = 3
    state_dim = 4
    n_actions = 3

    obs = (
        torch.arange(length * n_agents * obs_dim, dtype=torch.float32)
        .reshape(length, n_agents, obs_dim)
        + offset
    )
    states = (
        torch.arange(length * state_dim, dtype=torch.float32)
        .reshape(length, state_dim)
        + offset
    )
    avail_actions = torch.ones(
        length,
        n_agents,
        n_actions,
        dtype=torch.float32,
    )
    previous_actions = torch.zeros_like(avail_actions)
    actions = torch.ones(length, n_agents, dtype=torch.long)
    old_log_probs = torch.full(
        (length, n_agents),
        -0.25 + offset,
        dtype=torch.float32,
    )
    old_normalized_values = torch.full(
        (length, n_agents),
        0.1 + offset,
        dtype=torch.float32,
    )
    values = torch.full(
        (length, n_agents),
        0.2 + offset,
        dtype=torch.float32,
    )
    next_values = torch.full(
        (length, n_agents),
        0.3 + offset,
        dtype=torch.float32,
    )
    rewards = torch.arange(length, dtype=torch.float32) + offset
    terminated_flags = torch.zeros(length, dtype=torch.bool)
    truncated_flags = torch.zeros(length, dtype=torch.bool)
    if truncated:
        truncated_flags[-1] = True
    else:
        terminated_flags[-1] = True
    active_masks = torch.ones(length, n_agents, dtype=torch.bool)

    return Episode(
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
        terminated=terminated_flags,
        truncated=truncated_flags,
        active_masks=active_masks,
    )


def test_buffer_pads_different_episode_lengths() -> None:
    buffer = RolloutBuffer()
    buffer.add_episode(make_episode(2))
    buffer.add_episode(make_episode(3, truncated=True, offset=10.0))

    batch = buffer.to_batch()

    assert batch.obs.shape == (2, 3, 2, 3)
    assert batch.states.shape == (2, 3, 4)
    assert batch.avail_actions.shape == (2, 3, 2, 3)
    assert batch.previous_actions.shape == (2, 3, 2, 3)
    assert batch.actions.shape == (2, 3, 2)
    assert batch.old_log_probs.shape == (2, 3, 2)
    assert batch.old_normalized_values.shape == (2, 3, 2)
    assert batch.values.shape == (2, 3, 2)
    assert batch.next_values.shape == (2, 3, 2)
    assert batch.rewards.shape == (2, 3)
    assert batch.terminated.shape == (2, 3)
    assert batch.truncated.shape == (2, 3)
    assert batch.active_masks.shape == (2, 3, 2)
    assert batch.filled_masks.shape == (2, 3, 2)

    assert torch.equal(
        batch.filled_masks,
        torch.tensor(
            [
                [[True, True], [True, True], [False, False]],
                [[True, True], [True, True], [True, True]],
            ]
        ),
    )
    assert torch.equal(
        batch.avail_actions[0, 2],
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    assert torch.equal(batch.actions[0, 2], torch.zeros(2, dtype=torch.long))
    assert not batch.active_masks[0, 2].any()
    assert torch.equal(batch.values[0, 2], torch.zeros(2))

    moved = batch.to("cpu")
    assert moved.obs.device.type == "cpu"
    assert torch.equal(moved.filled_masks, batch.filled_masks)


def test_add_episode_detaches_clones_and_moves_to_cpu() -> None:
    episode = make_episode(2)
    episode.obs.requires_grad_()
    episode.values.requires_grad_()
    original_obs = episode.obs.clone()
    original_values = episode.values.clone()

    buffer = RolloutBuffer()
    buffer.add_episode(episode)

    with torch.no_grad():
        episode.obs.add_(1000.0)
        episode.values.add_(1000.0)

    stored = buffer.episodes[0]
    assert stored.obs.device.type == "cpu"
    assert stored.values.device.type == "cpu"
    assert not stored.obs.requires_grad
    assert not stored.values.requires_grad
    assert torch.equal(stored.obs, original_obs)
    assert torch.equal(stored.values, original_values)
    assert stored.obs.data_ptr() != episode.obs.data_ptr()


def test_buffer_rejects_incomplete_episode() -> None:
    episode = make_episode(2)
    incomplete = Episode(
        **{
            **episode.__dict__,
            "terminated": torch.zeros(2, dtype=torch.bool),
        }
    )

    with pytest.raises(ValueError, match="complete episode"):
        RolloutBuffer().add_episode(incomplete)


def test_gae_keeps_episodes_independent_and_ignores_padding() -> None:
    rewards = torch.tensor([[1.0, 100.0], [1.0, 2.0]])
    values = torch.zeros(2, 2, 1)
    next_values = torch.zeros(2, 2, 1)
    terminated = torch.tensor([[True, False], [False, True]])
    truncated = torch.zeros(2, 2, dtype=torch.bool)
    filled_masks = torch.tensor(
        [[[True], [False]], [[True], [True]]]
    )

    advantages, returns = compute_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        terminated=terminated,
        truncated=truncated,
        filled_masks=filled_masks,
        gamma=1.0,
        gae_lambda=1.0,
    )

    expected = torch.tensor([[[1.0], [0.0]], [[3.0], [2.0]]])
    assert torch.equal(advantages, expected)
    assert torch.equal(returns, expected)


def test_gae_natural_termination_does_not_bootstrap() -> None:
    advantages, returns = compute_gae(
        rewards=torch.tensor([[1.0]]),
        values=torch.tensor([[[0.5, 1.0]]]),
        next_values=torch.tensor([[[20.0, 30.0]]]),
        terminated=torch.tensor([[True]]),
        truncated=torch.tensor([[False]]),
        filled_masks=torch.tensor([[[True, True]]]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, torch.tensor([[[0.5, 0.0]]]))
    assert torch.allclose(returns, torch.tensor([[[1.0, 1.0]]]))


def test_gae_truncation_bootstraps_but_stops_recursion() -> None:
    advantages, returns = compute_gae(
        rewards=torch.tensor([[1.0]]),
        values=torch.tensor([[[0.5, 1.0]]]),
        next_values=torch.tensor([[[2.0, 3.0]]]),
        terminated=torch.tensor([[False]]),
        truncated=torch.tensor([[True]]),
        filled_masks=torch.tensor([[[True, True]]]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, torch.tensor([[[2.3, 2.7]]]))
    assert torch.allclose(returns, torch.tensor([[[2.8, 3.7]]]))


def test_gae_rejects_mismatched_batch_time_shape() -> None:
    with pytest.raises(ValueError, match="must match rewards"):
        compute_gae(
            rewards=torch.zeros(2, 2),
            values=torch.zeros(1, 2, 2),
            next_values=torch.zeros(1, 2, 2),
            terminated=torch.zeros(2, 2, dtype=torch.bool),
            truncated=torch.zeros(2, 2, dtype=torch.bool),
            filled_masks=torch.ones(1, 2, 2, dtype=torch.bool),
        )

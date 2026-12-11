import pytest
import torch

from src.algo.MAPPO.buffer import RolloutBuffer


def test_to_batch_stacks_time_and_agent_dimensions():
    buffer = RolloutBuffer()

    rollout_length = 3
    n_agents = 2
    obs_dim = 2
    state_dim = 2
    n_actions = 2

    for t in range(rollout_length):
        buffer.add(
            obs=torch.full(
                (n_agents, obs_dim),
                float(t),
            ),
            state=torch.tensor(
                [float(t), float(t + 1)],
            ),
            avail_actions=torch.ones(
                (n_agents, n_actions),
            ),
            actions=torch.tensor([0, 1]),
            old_log_probs=torch.tensor([-0.5, -0.7]),
            value=torch.tensor(float(t) * 0.1),
            next_value=torch.tensor(float(t + 1) * 0.1),
            reward=float(t),
            terminated=t == rollout_length - 1,
            truncated=False,
        )

    batch = buffer.to_batch()

    assert batch.obs.shape == (
        rollout_length,
        n_agents,
        obs_dim,
    )
    assert batch.states.shape == (
        rollout_length,
        state_dim,
    )
    assert batch.avail_actions.shape == (
        rollout_length,
        n_agents,
        n_actions,
    )
    assert batch.actions.shape == (rollout_length, n_agents)
    assert batch.old_log_probs.shape == (rollout_length, n_agents)
    assert batch.values.shape == (rollout_length,)
    assert batch.next_values.shape == (rollout_length,)
    assert batch.rewards.shape == (rollout_length,)
    assert batch.terminated.shape == (rollout_length,)
    assert batch.truncated.shape == (rollout_length,)

    assert torch.equal(
        batch.next_values,
        torch.tensor([0.1, 0.2, 0.3]),
    )


def test_empty_buffer_cannot_form_a_batch():
    with pytest.raises(ValueError, match="No transitions"):
        RolloutBuffer().to_batch()

import torch

from src.algo.qfix import Episode, EpisodeReplayBuffer, collate_episodes


def make_episode(length: int, marker: float) -> Episode:
    return Episode(
        obs=torch.full((length + 1, 2, 3), marker),
        states=torch.full((length + 1, 4), marker),
        avail_actions=torch.ones(length + 1, 2, 3),
        actions=torch.arange(length * 2).reshape(length, 2).long() % 3,
        rewards=torch.arange(length, dtype=torch.float32) + marker,
        terminated=torch.tensor(
            [False] * (length - 1) + [True],
            dtype=torch.bool,
        ),
        truncated=torch.zeros(length, dtype=torch.bool),
    )


def test_collate_episodes_uses_t_plus_one_and_filled_padding():
    short = make_episode(2, 1.0)
    long = make_episode(4, 2.0)
    batch = collate_episodes([short, long])

    assert batch.obs.shape == (2, 5, 2, 3)
    assert batch.states.shape == (2, 5, 4)
    assert batch.avail_actions.shape == (2, 5, 2, 3)
    assert batch.actions.shape == (2, 4, 2)
    assert batch.rewards.shape == (2, 4)
    assert torch.equal(
        batch.filled,
        torch.tensor([[True, True, False, False], [True, True, True, True]]),
    )
    assert torch.equal(batch.obs[0, :3], short.obs)
    assert torch.count_nonzero(batch.obs[0, 3:]) == 0
    assert torch.count_nonzero(batch.rewards[0, 2:]) == 0


def test_replay_is_fifo_and_round_trips_sampling_state():
    replay = EpisodeReplayBuffer(capacity=2, seed=19)
    discarded = make_episode(1, 1.0)
    retained_a = make_episode(2, 2.0)
    retained_b = make_episode(3, 3.0)
    replay.add(discarded)
    replay.add(retained_a)
    replay.add(retained_b)

    assert len(replay) == 2
    assert replay.episodes[0].obs[0, 0, 0].item() == 2.0
    retained_a.obs.fill_(99.0)
    assert replay.episodes[0].obs[0, 0, 0].item() == 2.0

    saved = replay.state_dict()
    restored = EpisodeReplayBuffer(capacity=2, seed=999)
    restored.load_state_dict(saved)
    original_sample = replay.sample(2)
    restored_sample = restored.sample(2)

    assert torch.equal(original_sample.obs, restored_sample.obs)
    assert torch.equal(original_sample.filled, restored_sample.filled)

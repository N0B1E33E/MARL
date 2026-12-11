import math

import torch

from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.critic import Critic
from src.algo.MAPPO.mappo import MAPPO
from src.envs.toy_env import ToyEnv
from src.runner.rollout_runner import RolloutRunner


def parameters_changed(
    before: list[torch.Tensor],
    module: torch.nn.Module,
) -> bool:
    return any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, module.parameters())
    )


def test_mappo_update_changes_actor_and_critic_parameters():
    torch.manual_seed(7)

    env = ToyEnv()
    info = env.get_env_info()
    actor = Actor(info.obs_dim, info.n_actions)
    critic = Critic(info.state_dim)
    algorithm = MAPPO(
        actor=actor,
        critic=critic,
        update_epochs=4,
    )
    runner = RolloutRunner(
        env=env,
        actor=algorithm.actor,
        critic=algorithm.critic,
    )

    batch, _ = runner.collect(128)
    old_log_probs = batch.old_log_probs.clone()
    actor_before = [
        parameter.detach().clone()
        for parameter in actor.parameters()
    ]
    critic_before = [
        parameter.detach().clone()
        for parameter in critic.parameters()
    ]

    metrics = algorithm.update(batch)

    assert parameters_changed(actor_before, actor)
    assert parameters_changed(critic_before, critic)
    assert torch.equal(batch.old_log_probs, old_log_probs)
    assert all(math.isfinite(value) for value in metrics.values())

    env.close()

import torch

from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.buffer import RolloutBatch, RolloutBuffer
from src.algo.MAPPO.critic import Critic
from src.envs.base import MultiAgentEnv


class RolloutRunner:
    def __init__(
        self,
        env: MultiAgentEnv,
        actor: Actor,
        critic: Critic,
        device: torch.device | str = "cpu",
    ):
        self.env = env
        self.actor = actor
        self.critic = critic
        self.device = torch.device(device)

        self.time_step = self.env.reset()
        self.current_episode_return = 0.0

    def collect(
        self,
        rollout_steps: int,
    ) -> tuple[RolloutBatch, list[float]]:
        if rollout_steps < 1:
            raise ValueError("rollout_steps must be at least 1.")

        buffer = RolloutBuffer()
        completed_episode_returns: list[float] = []

        for _ in range(rollout_steps):
            obs = torch.from_numpy(
                self.time_step.obs
            ).to(self.device)
            state = torch.from_numpy(
                self.time_step.state
            ).to(self.device)
            avail_actions = torch.from_numpy(
                self.time_step.avail_actions
            ).to(self.device)

            with torch.no_grad():
                actions, old_log_probs = self.actor.select_action(
                    obs,
                    avail_actions,
                )
                value = self.critic(
                    state.unsqueeze(0)
                ).squeeze(0)

            next_time_step = self.env.step(
                actions.cpu().numpy()
            )

            with torch.no_grad():
                if next_time_step.terminated:
                    next_value = torch.zeros(
                        (),
                        dtype=value.dtype,
                        device=self.device,
                    )
                else:
                    next_state = torch.from_numpy(
                        next_time_step.state
                    ).to(self.device)
                    next_value = self.critic(
                        next_state.unsqueeze(0)
                    ).squeeze(0)

            buffer.add(
                obs=obs,
                state=state,
                avail_actions=avail_actions,
                actions=actions,
                old_log_probs=old_log_probs,
                value=value,
                next_value=next_value,
                reward=next_time_step.reward,
                terminated=next_time_step.terminated,
                truncated=next_time_step.truncated,
            )

            self.current_episode_return += next_time_step.reward
            episode_finished = (
                next_time_step.terminated
                or next_time_step.truncated
            )

            if episode_finished:
                completed_episode_returns.append(
                    self.current_episode_return
                )
                self.current_episode_return = 0.0
                self.time_step = self.env.reset()
            else:
                self.time_step = next_time_step

        return (
            buffer.to_batch(self.device),
            completed_episode_returns,
        )

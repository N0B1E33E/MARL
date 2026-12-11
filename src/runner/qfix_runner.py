from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.algo.qfix.agent import RecurrentQAgent
from src.algo.qfix.replay_buffer import Episode
from src.envs.base import MultiAgentEnv, TimeStep


class QFIXEpisodeRunner:
    """Collect complete episodes for recurrent value-based training."""

    def __init__(
        self,
        env: MultiAgentEnv,
        agent: RecurrentQAgent,
        device: torch.device | str = "cpu",
    ) -> None:
        self.env = env
        self.agent = agent
        self.device = torch.device(device)
        self.env_info = env.get_env_info()

        agent_dimensions = (
            agent.obs_dim,
            agent.n_agents,
            agent.n_actions,
        )
        environment_dimensions = (
            self.env_info.obs_dim,
            self.env_info.n_agents,
            self.env_info.n_actions,
        )
        if agent_dimensions != environment_dimensions:
            raise ValueError(
                "QFIX agent dimensions must match the environment "
                f"{environment_dimensions}, got {agent_dimensions}."
            )

    def collect_episode(
        self,
        epsilon: float,
    ) -> tuple[Episode, float, bool | None]:
        """Collect one complete episode.

        Nothing is returned until the environment reports termination or
        truncation.  Consequently, if ``env.step`` raises (for example after a
        lost StarCraft II protocol connection), the local partial trajectory is
        discarded by normal stack unwinding.
        """
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")

        time_step = self.env.reset()
        hidden = self.agent.init_hidden(
            batch_size=1,
            n_agents=self.env_info.n_agents,
            device=self.device,
        )
        previous_actions = torch.zeros(
            (self.env_info.n_agents, self.env_info.n_actions),
            dtype=torch.float32,
            device=self.device,
        )

        observations = [self._float_tensor(time_step.obs)]
        states = [self._float_tensor(time_step.state)]
        available_actions = [self._float_tensor(time_step.avail_actions)]
        actions: list[torch.Tensor] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        episode_return = 0.0

        while True:
            selected_actions, hidden = self._select_actions(
                time_step=time_step,
                previous_actions=previous_actions,
                hidden=hidden,
                epsilon=epsilon,
            )

            # Append the transition only after step succeeds.  A protocol
            # exception therefore cannot leak a half-written episode into the
            # replay buffer.
            next_time_step = self.env.step(
                selected_actions.cpu().numpy().astype(np.int64, copy=False)
            )

            actions.append(selected_actions.cpu())
            rewards.append(float(next_time_step.reward))
            terminated.append(bool(next_time_step.terminated))
            truncated.append(bool(next_time_step.truncated))
            observations.append(self._float_tensor(next_time_step.obs))
            states.append(self._float_tensor(next_time_step.state))
            available_actions.append(
                self._float_tensor(next_time_step.avail_actions)
            )
            episode_return += float(next_time_step.reward)

            episode_finished = (
                next_time_step.terminated or next_time_step.truncated
            )
            if episode_finished:
                episode = Episode(
                    obs=torch.stack(observations),
                    states=torch.stack(states),
                    avail_actions=torch.stack(available_actions),
                    actions=torch.stack(actions),
                    rewards=torch.tensor(rewards, dtype=torch.float32),
                    terminated=torch.tensor(terminated, dtype=torch.bool),
                    truncated=torch.tensor(truncated, dtype=torch.bool),
                )
                battle_won = next_time_step.info.get("battle_won")
                if battle_won is not None:
                    battle_won = bool(battle_won)
                return episode, episode_return, battle_won

            if len(actions) >= self.env_info.episode_limit:
                raise RuntimeError(
                    "Environment exceeded episode_limit without reporting "
                    "terminated or truncated."
                )

            previous_actions = F.one_hot(
                selected_actions,
                num_classes=self.env_info.n_actions,
            ).to(dtype=torch.float32, device=self.device)
            time_step = next_time_step

    def _select_actions(
        self,
        time_step: TimeStep,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(
            time_step.obs,
            dtype=torch.float32,
            device=self.device,
        )
        avail_actions = torch.as_tensor(
            time_step.avail_actions,
            dtype=torch.bool,
            device=self.device,
        )
        if not torch.all(avail_actions.any(dim=-1)):
            raise ValueError(
                "Every agent must have at least one available action before "
                "action selection."
            )

        inputs = self.agent.build_inputs(
            obs.unsqueeze(0),
            previous_actions.unsqueeze(0),
        )

        with torch.no_grad():
            q_values, next_hidden = self.agent(inputs, hidden)
            q_values = q_values.squeeze(0)
            masked_q_values = q_values.masked_fill(~avail_actions, -torch.inf)
            greedy_actions = masked_q_values.argmax(dim=-1)

            random_actions = torch.multinomial(
                avail_actions.to(dtype=torch.float32),
                num_samples=1,
            ).squeeze(-1)
            explore = torch.rand(
                self.env_info.n_agents,
                device=self.device,
            ) < epsilon
            selected_actions = torch.where(
                explore,
                random_actions,
                greedy_actions,
            )

        return selected_actions, next_hidden

    @staticmethod
    def _float_tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32).clone()

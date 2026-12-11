from copy import deepcopy
from typing import Any

import numpy as np

from .base import EnvInfo, MultiAgentEnv, TimeStep


RACE_UNIT_CONFIGS = {
    "terran": {
        "unit_types": ["marine", "marauder", "medivac"],
        "weights": [0.45, 0.45, 0.10],
        "exception_unit_types": ["medivac"],
    },
    "protoss": {
        "unit_types": ["stalker", "zealot", "colossus"],
        "weights": [0.45, 0.45, 0.10],
    },
    "zerg": {
        "unit_types": ["zergling", "baneling", "hydralisk"],
        "weights": [0.45, 0.10, 0.45],
        "exception_unit_types": ["baneling"],
    },
}


class SMACv2ProtocolError(RuntimeError):
    """Raised when SMACv2 loses its StarCraft II protocol connection."""


def make_capability_config(
    race: str,
    n_units: int,
    n_enemies: int,
) -> dict[str, Any]:
    if race not in RACE_UNIT_CONFIGS:
        available = ", ".join(RACE_UNIT_CONFIGS)
        raise ValueError(
            f"Unknown SMACv2 race {race!r}. Available: {available}."
        )
    if n_units < 1 or n_enemies < 1:
        raise ValueError("n_units and n_enemies must be positive.")

    team_config = deepcopy(RACE_UNIT_CONFIGS[race])
    team_config.update(
        {
            "dist_type": "weighted_teams",
            "observe": True,
        }
    )

    return {
        "n_units": n_units,
        "n_enemies": n_enemies,
        "team_gen": team_config,
        "start_positions": {
            "dist_type": "surrounded_and_reflect",
            "p": 0.5,
            "map_x": 32,
            "map_y": 32,
        },
    }


class SMACv2Env(MultiAgentEnv):
    def __init__(
        self,
        capability_config: dict[str, Any],
        map_name: str = "10gen_terran",
        bootstrap_time_limit: bool = False,
        **smac_kwargs: Any,
    ):
        self.bootstrap_time_limit = bootstrap_time_limit
        self._backend = self._create_backend(
            capability_config=deepcopy(capability_config),
            map_name=map_name,
            **smac_kwargs,
        )

        raw_info = self._backend.get_env_info()
        self.info = EnvInfo(
            n_agents=int(raw_info["n_agents"]),
            obs_dim=int(raw_info["obs_shape"]),
            state_dim=int(raw_info["state_shape"]),
            n_actions=int(raw_info["n_actions"]),
            episode_limit=int(raw_info["episode_limit"]),
        )
        self.finished = True

    @staticmethod
    def _create_backend(**kwargs: Any) -> Any:
        try:
            from smacv2.env.starcraft2.wrapper import (
                StarCraftCapabilityEnvWrapper,
            )
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "SMACv2 or one of its dependencies is not installed. "
                "Install requirements-smacv2.txt in a Python 3.11 "
                "environment."
            ) from error
        except TypeError as error:
            if "Descriptors cannot be created directly" not in str(error):
                raise
            raise RuntimeError(
                "The installed protobuf version is incompatible with "
                "s2clientprotocol. Install protobuf==3.20.3."
            ) from error

        return StarCraftCapabilityEnvWrapper(**kwargs)

    def _snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = np.asarray(
            self._backend.get_obs(),
            dtype=np.float32,
        )
        state = np.asarray(
            self._backend.get_state(),
            dtype=np.float32,
        )
        avail_actions = np.asarray(
            self._backend.get_avail_actions(),
            dtype=np.float32,
        )

        expected_obs = (self.info.n_agents, self.info.obs_dim)
        expected_state = (self.info.state_dim,)
        expected_avail = (self.info.n_agents, self.info.n_actions)

        if obs.shape != expected_obs:
            raise ValueError(
                f"SMACv2 obs shape must be {expected_obs}, got {obs.shape}."
            )
        if state.shape != expected_state:
            raise ValueError(
                "SMACv2 state shape must be "
                f"{expected_state}, got {state.shape}."
            )
        if avail_actions.shape != expected_avail:
            raise ValueError(
                "SMACv2 available-action shape must be "
                f"{expected_avail}, got {avail_actions.shape}."
            )

        return obs, state, avail_actions

    def reset(self) -> TimeStep:
        self._backend.reset()
        self.finished = False
        obs, state, avail_actions = self._snapshot()

        return TimeStep(
            obs=obs,
            state=state,
            avail_actions=avail_actions,
            reward=0.0,
            terminated=False,
            truncated=False,
            info={},
        )

    def step(self, action: np.ndarray) -> TimeStep:
        if self.finished:
            raise RuntimeError(
                "Environment is finished, call reset() before step()."
            )
        if action.shape != (self.info.n_agents,):
            raise ValueError(
                "Action shape must be "
                f"({self.info.n_agents},), got {action.shape}."
            )
        if not np.issubdtype(action.dtype, np.integer):
            raise TypeError("SMACv2 actions must contain integer action IDs.")

        reward, raw_terminated, raw_info = self._backend.step(
            action.astype(np.int64, copy=False).tolist()
        )
        if raw_terminated and not raw_info:
            self.finished = True
            raise SMACv2ProtocolError(
                "SMACv2 lost its StarCraft II protocol connection. "
                "The failed step was not added to the rollout."
            )

        info = dict(raw_info)
        time_limit_reached = bool(
            raw_terminated and info.get("episode_limit", False)
        )
        truncated = bool(
            time_limit_reached and self.bootstrap_time_limit
        )
        terminated = bool(raw_terminated and not truncated)
        self.finished = bool(raw_terminated)

        obs, state, avail_actions = self._snapshot()

        return TimeStep(
            obs=obs,
            state=state,
            avail_actions=avail_actions,
            reward=float(reward),
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def get_env_info(self) -> EnvInfo:
        return self.info

    def close(self) -> None:
        self._backend.close()

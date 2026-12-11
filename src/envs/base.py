from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

@dataclass
class EnvInfo:
    n_agents: int
    obs_dim: int
    state_dim: int
    n_actions: int
    episode_limit: int
    
    
@dataclass
class TimeStep:
    obs: np.ndarray
    state: np.ndarray
    avail_actions: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict
    
class MultiAgentEnv(ABC):
    
    @abstractmethod
    def reset(self) -> TimeStep:
        pass
    
    @abstractmethod
    def step(self, action: np.ndarray) -> TimeStep:
        pass
    
    @abstractmethod
    def get_env_info(self) -> EnvInfo:
        pass
    
    @abstractmethod
    def close(self) -> None:
        pass
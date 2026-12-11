import numpy as np

from .base import EnvInfo, TimeStep, MultiAgentEnv


class ToyEnv(MultiAgentEnv):
    def __init__(self):
        self.info = EnvInfo(
            n_agents=2,
            obs_dim=2,
            state_dim=2,
            n_actions=2,
            episode_limit=1
        )
        
        self.finished = False
        
    def reset(self) -> TimeStep:
        self.finished = False
        obs = np.eye(2, dtype=np.float32)
        
        state = np.array([0, 0], dtype=np.float32)
        
        avail_actions = np.ones((2,2), dtype=np.float32)
        
        return TimeStep(
            obs=obs,
            state=state,
            avail_actions=avail_actions,
            reward=0,
            terminated=False,
            truncated=False,
            info={}
        )
        
    def step(self, action: np.ndarray) -> TimeStep:
        if self.finished:
            raise RuntimeError("Environment is finished, call reset() to start a new episode.")
        
        if action.shape != (2,):
            raise ValueError(f"Action must be a 2D array, got {action.shape}")
        
        same_action = action[0] == action[1]
        reward = 1 if same_action else 0
        
        self.finished = True
        
        obs = np.eye(2, dtype=np.float32)
        state = np.array([float(action[0]), float(action[1])], dtype=np.float32)
        
        avail_actions = np.zeros((2,2), dtype=np.float32)
        
        return TimeStep(
            obs=obs,
            state=state,
            avail_actions=avail_actions,
            reward=reward,
            terminated=True,
            truncated=False,
            info={"same_action": bool(same_action), "reward": reward}
        )


    def get_env_info(self) -> EnvInfo:
        return self.info
    
    def close(self) -> None:
        pass
    
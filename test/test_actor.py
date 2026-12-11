import torch

from src.algo.MAPPO.actor import Actor
from src.envs.toy_env import ToyEnv

def main():
    torch.manual_seed(42)
    
    env = ToyEnv()
    env_info = env.get_env_info()
    time_step = env.reset()
    
    actor = Actor(
        obs_dim=env_info.obs_dim, 
        n_actions=env_info.n_actions,
        hidden_dim=64,
        )
    
    obs = torch.from_numpy(time_step.obs)
    avail_actions = torch.from_numpy(time_step.avail_actions)
    
    with torch.no_grad():
        distribution = actor(obs, avail_actions)
        
        action, log_prob = actor.select_action(obs, avail_actions)
        print(f"Action: {action}")
        print(f"Log Prob: {log_prob}")
    
    
    env.close()
    
if __name__ == "__main__":
    main()
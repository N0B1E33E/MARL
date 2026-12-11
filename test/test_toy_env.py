import numpy as np

from src.envs.toy_env import ToyEnv

def main():
    env = ToyEnv()
    env_info = env.get_env_info()
    print(f"Environment Info: {env_info}")
    
    time_step = env.reset()
    print(f"Initial Observation: {time_step.obs}")
    print(f"Initial State: {time_step.state}")
    print(f"Available Actions: {time_step.avail_actions}")
    actions = np.array([0,0], dtype=np.int64)
    
    time_step = env.step(actions)
    print(f"Observation: {time_step.obs}")
    print(f"State: {time_step.state}")

    print(f"Reward: {time_step.reward}")
    print(f"Terminated: {time_step.terminated}")
    print(f"Truncated: {time_step.truncated}")
    print(f"Info: {time_step.info}")
    
    
    time_step = env.reset()
    
    actions = np.array([0,1], dtype=np.int64)
    time_step = env.step(actions)
    print(f"Observation: {time_step.obs}")
    print(f"State: {time_step.state}")
    print(f"Available Actions: {time_step.avail_actions}")
    print(f"Reward: {time_step.reward}")
    print(f"Terminated: {time_step.terminated}")
    print(f"Truncated: {time_step.truncated}")
    print(f"Info: {time_step.info}")
    
    env.close()

if __name__ == "__main__":
    main()
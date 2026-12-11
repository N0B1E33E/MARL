import torch

from src.algo.MAPPO.critic import Critic
from src.envs.toy_env import ToyEnv

def main():
    torch.manual_seed(42)
    
    env = ToyEnv()
    env_info = env.get_env_info()
    time_step = env.reset()
    
    critic = Critic(state_dim=env_info.state_dim, hidden_dim=64)
    
    state = torch.from_numpy(time_step.state).unsqueeze(0)
    
    with torch.no_grad():
        value = critic(state)
        print(f"Single State:{state}")
        print(f"Shape of State: {state.shape}")
        print(f"Predicted Value: {value}")
        print(f"Shape of Value: {value.shape}")
        
        
        
        
    batch_states = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    
    
    with torch.no_grad():
        batch_values = critic(batch_states)    
        
    print(f"Batch States:{batch_states}")
    print(f"Shape of Batch States: {batch_states.shape}")
    print(f"Predicted Batch Values: {batch_values}")
    print(f"Shape of Batch Values: {batch_values.shape}")
    
    
    assert state.shape == (1, env_info.state_dim)
    assert value.shape == (1, )
    assert batch_states.shape == (4, env_info.state_dim)
    assert batch_values.shape == (4, )
    
    
    print("All tests passed!")
    env.close()
    
if __name__ == "__main__":
    main()
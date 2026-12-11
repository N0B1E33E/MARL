import torch

from src.algo.MAPPO.buffer import RolloutBuffer
from src.envs.toy_env import ToyEnv
from src.algo.MAPPO.actor import Actor
from src.algo.MAPPO.critic import Critic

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
    critic = Critic(
        state_dim=env_info.state_dim,
        hidden_dim=64,
    )
    
    buffer = RolloutBuffer()
    
    time_step = env.reset()
    
    obs = torch.from_numpy(time_step.obs)
    
    state = torch.from_numpy(time_step.state)
    
    avail_actions = torch.from_numpy(time_step.avail_actions)
    
    with torch.no_grad():
        actions,old_log_probs = actor.select_action(obs, avail_actions)
        
        value = critic(state.unsqueeze(0)).squeeze(0)
        
    next_time_step = env.step(actions.cpu().numpy())

    with torch.no_grad():
        if next_time_step.terminated:
            next_value = torch.tensor(0.0)
        else:
            next_state = torch.from_numpy(next_time_step.state)
            next_value = critic(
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
    
    print(f"Buffer Length: {len(buffer)}")
    print(f"Buffer Transitions: {buffer.transitions}")
    
    transition = buffer.transitions[0]
    
    print(f"Transition Obs: {transition.obs}")
    print(f"Transition State: {transition.state}")
    print(f"Transition Avail Actions: {transition.avail_actions}")
    print(f"Transition Actions: {transition.actions}")
    print(f"Transition Old Log Probs: {transition.old_log_probs}")
    print(f"Transition Value: {transition.value}")
    print(f"Transition Next Value: {transition.next_value}")
    print(f"Transition Reward: {transition.reward}")
    print(f"Transition Terminated: {transition.terminated}")
    print(f"Transition Truncated: {transition.truncated}")
    
    
    assert len(buffer) == 1
    assert transition.obs.shape == (
        env_info.n_agents,
        env_info.obs_dim,
    )
    assert transition.state.shape == (
        env_info.state_dim,
    )
    assert transition.avail_actions.shape == (
        env_info.n_agents,
        env_info.n_actions,
    )
    assert transition.actions.shape == (
        env_info.n_agents,
    )
    assert transition.old_log_probs.shape == (
        env_info.n_agents,
    )
    
    assert transition.value.ndim == 0
    assert transition.next_value.ndim == 0
    
    print("All tests passed!")
    
    
    buffer.clear()
    env.close()
    
if __name__ == "__main__":
    main()

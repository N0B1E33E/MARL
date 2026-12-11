from dataclasses import dataclass

import torch

@dataclass
class  Transition:
    obs: torch.Tensor
    state: torch.Tensor
    avail_actions: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    value: torch.Tensor
    next_value: torch.Tensor
    reward: float
    terminated: bool
    truncated: bool
    
@dataclass
class RolloutBatch:
    obs: torch.Tensor
    states: torch.Tensor
    avail_actions: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    
    
class RolloutBuffer:
    def __init__(self):
        self.transitions: list[Transition] = []
        
    def add(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        avail_actions: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        value: torch.Tensor,
        next_value: torch.Tensor,
        reward: float,
        terminated: bool,
        truncated: bool,
    ):
        transition = Transition(
            obs=obs.detach().cpu().clone(),
            state=state.detach().cpu().clone(),
            avail_actions=avail_actions.detach().cpu().clone(),
            actions=actions.detach().cpu().clone(),
            old_log_probs=old_log_probs.detach().cpu().clone(),
            value=value.detach().cpu().clone(),
            next_value=next_value.detach().cpu().clone(),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),            
        )
        
        self.transitions.append(transition)
        
        
    def clear(self):
        self.transitions.clear()
        
    def __len__(self):
        return len(self.transitions)
    
    def to_batch(
        self,
        device: torch.device | str = "cpu",
    ) -> "RolloutBatch":
        
        if len(self.transitions) == 0:
            raise ValueError("No transitions to convert to batch")
        
        obs = torch.stack(
            [transition.obs for transition in self.transitions],
        ).to(device)
        
        states = torch.stack(
            [transition.state for transition in self.transitions],
        ).to(device)
        
        avail_actions = torch.stack(
            [transition.avail_actions for transition in self.transitions],
        ).to(device)
        
        actions = torch.stack(
            [transition.actions for transition in self.transitions],
        ).to(device)
        
        old_log_probs = torch.stack(
            [transition.old_log_probs for transition in self.transitions],
        ).to(device)
        
        values = torch.stack(
            [transition.value.reshape(()) for transition in self.transitions],
        ).to(device)

        next_values = torch.stack(
            [
                transition.next_value.reshape(())
                for transition in self.transitions
            ],
        ).to(device)
        
        rewards = torch.tensor(
            [transition.reward for transition in self.transitions],
            dtype=torch.float32,
            device=device,
        )
        
        terminated = torch.tensor(
            [
                transition.terminated for transition in self.transitions
            ],
            dtype=torch.float32,
            device=device,
        )
        
        truncated = torch.tensor(
            [
                transition.truncated for transition in self.transitions
            ],
            dtype=torch.float32,
            device=device,
        )
        
        
        return RolloutBatch(
            obs=obs,
            states=states,
            avail_actions=avail_actions,
            actions=actions,
            old_log_probs=old_log_probs,
            values=values,
            next_values=next_values,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
        )

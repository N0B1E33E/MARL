import torch
from torch import nn
from torch.distributions import Categorical

class Actor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_actions),
        )
        
    def forward(self, obs: torch.Tensor, avail_actions: torch.Tensor) -> Categorical:
        if torch.any(avail_actions.sum(dim=-1) == 0):
            raise ValueError(
                "Each active agent must have at least one available action."
            )

        logits = self.network(obs)
        logits = logits.masked_fill(avail_actions == 0, -1e10)
        return Categorical(logits=logits)
    
    
    def select_action(self, obs: torch.Tensor, avail_actions: torch.Tensor):
        distribution = self.forward(obs, avail_actions)
        
        action = distribution.sample()
        log_prob = distribution.log_prob(action)
        
        return action, log_prob

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        avail_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.forward(obs, avail_actions)

        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()

        return log_probs, entropy

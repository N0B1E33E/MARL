import torch
from torch import nn


class Critic(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        value = self.network(state)
        
        return value.squeeze(-1)
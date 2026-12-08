from typing import List
import torch
import torch.nn as nn
from reach_rs.network.utils import MLP
from reach_rs.utils import to_tensor

class ActorProb(nn.Module):

    def __init__(self, s_dim: int, a_dim: int, hidden_dims: List[int]):
        super().__init__()
        self.net = MLP(s_dim, hidden_dims)
        self.mu_net = nn.Linear(hidden_dims[-1], a_dim)
        self.sigma_net = nn.Linear(hidden_dims[-1], a_dim)

    def forward(self, s, **kwargs):
        logits = self.net(to_tensor(s))
        mu = self.mu_net(logits)
        log_sigma = torch.clamp(self.sigma_net(logits), -5, 1)
        return (mu, torch.exp(log_sigma) + 1e-06)

class Critic(nn.Module):

    def __init__(self, s_dim: int, a_dim: int, hidden_dims: List[int]):
        super().__init__()
        self.net = MLP(s_dim + a_dim, hidden_dims, 1)

    def forward(self, s, a=None):
        s = to_tensor(s)
        if a is not None:
            s = torch.cat([s, to_tensor(a)], dim=1)
        return self.net(s)

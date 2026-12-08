from typing import List, Optional
import torch
import torch.nn as nn
from reach_rs.network.utils import MLP
from reach_rs.utils import to_tensor

def average_l1_normalize(x, eps=1e-08):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)

class ReachabilityEstimator(nn.Module):

    def __init__(self, s_dim: int, a_dim: int=0, hidden_dims: List[int]=None, output_dim: Optional[int]=None):
        super().__init__()
        layers = []
        last_dim = s_dim + a_dim
        for next_dim in hidden_dims:
            layers.extend([nn.Linear(last_dim, next_dim, bias=False), nn.LayerNorm(next_dim), nn.SiLU()])
            last_dim = next_dim
        if output_dim:
            layers.append(nn.Linear(last_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, s, a=None):
        s = to_tensor(s)
        inputs = s if a is None else torch.cat([s, to_tensor(a)], dim=1)
        return torch.sigmoid(self.layers(inputs))

class TDActorDeter(nn.Module):

    def __init__(self, s_dim: int, a_dim: int, hidden_dims: List[int]):
        super().__init__()
        self.input_layer = nn.Linear(s_dim, hidden_dims[0])
        self.net = MLP(hidden_dims[0], hidden_dims, a_dim)

    def forward(self, s):
        hidden = average_l1_normalize(self.input_layer(to_tensor(s)))
        return torch.tanh(self.net(hidden))

class Critic(nn.Module):

    def __init__(self, s_dim: int, a_dim: int, hidden_dims: List[int]):
        super().__init__()
        self.net = MLP(s_dim + a_dim, hidden_dims, 1)

    def forward(self, s, a=None):
        s = to_tensor(s)
        inputs = s if a is None else torch.cat([s, to_tensor(a)], dim=1)
        return self.net(inputs)

class EnsembleCritic(nn.Module):

    def __init__(self, ensemble_size: int, s_dim: int, a_dim: int, hidden_dims: List[int]):
        super().__init__()
        self.networks = nn.ModuleList([Critic(s_dim, a_dim, hidden_dims) for _ in range(ensemble_size)])

    def forward(self, s, a=None):
        return torch.cat([network(s, a) for network in self.networks], dim=-1)

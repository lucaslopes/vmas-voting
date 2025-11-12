import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_shape, action_shape, hidden_size=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_shape, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_shape),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_shape, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(action_shape))

    def forward(self, obs):
        mu = self.actor(obs)
        value = self.critic(obs)
        std = self.log_std.exp()
        dist = Normal(mu, std)
        return dist, value


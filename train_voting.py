import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np

import vmas
from scenarios.voting import Scenario

class ActorCritic(nn.Module):
    def __init__(self, obs_shape, action_shape, hidden_size=64):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_shape, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_shape),
            nn.Tanh() 
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_shape, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        self.log_std = nn.Parameter(torch.zeros(action_shape))

    def forward(self, obs):
        mu = self.actor(obs)
        value = self.critic(obs)
        std = self.log_std.exp()
        dist = Normal(mu, std)
        return dist, value

def train():
    # Training Hyperparameters
    num_envs = 64
    num_steps = 256
    num_episodes = 500
    learning_rate = 3e-4
    gamma = 0.99
    gae_lambda = 0.95
    clip_epsilon = 0.2
    entropy_coef = 0.01
    value_coef = 0.5
    num_epochs = 10
    batch_size = (num_steps * num_envs) // 4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Environment Setup
    env = vmas.make_env(
        scenario=Scenario(),
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        # Scenario specific arguments
        n_agents=3,
        shared_rew=True, # Use team reward
        topology_view="none",
        show_side_plots=False,
    )

    obs_shape = env.observation_space[0].shape[0]
    action_shape = env.action_space[0].shape[0]
    
    policy = ActorCritic(obs_shape, action_shape).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    # Storage for PPO
    observations = torch.zeros(num_steps, num_envs, env.n_agents, obs_shape).to(device)
    actions = torch.zeros(num_steps, num_envs, env.n_agents, action_shape).to(device)
    log_probs = torch.zeros(num_steps, num_envs, env.n_agents).to(device)
    rewards = torch.zeros(num_steps, num_envs, env.n_agents).to(device)
    dones = torch.zeros(num_steps, num_envs, env.n_agents).to(device)
    values = torch.zeros(num_steps, num_envs, env.n_agents).to(device)

    print("Starting training...")
    obs = env.reset()
    for episode in range(num_episodes):
        for step in range(num_steps):
            observations[step] = torch.from_numpy(np.array(obs)).to(device)
            
            # Sample actions from policy
            with torch.no_grad():
                # obs is a list of arrays, stack them
                dist, value = policy(torch.from_numpy(np.array(obs)).to(device).view(-1, obs_shape))
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(-1)
                values[step] = value.view(num_envs, env.n_agents)
            
            actions[step] = action.view(num_envs, env.n_agents, action_shape)
            log_probs[step] = log_prob.view(num_envs, env.n_agents)

            action_list = [actions[step, :, i] for i in range(env.n_agents)]
            obs, rews, done, info = env.step(action_list)

            rewards[step] = torch.from_numpy(np.array(rews)).to(device)
            dones[step] = torch.from_numpy(np.array(done)).to(device)

        # Compute advantages with GAE
        with torch.no_grad():
            _, next_value = policy(torch.from_numpy(np.array(obs)).to(device).view(-1, obs_shape))
            next_value = next_value.view(num_envs, env.n_agents)
            advantages = torch.zeros_like(rewards).to(device)
            last_gae_lam = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_non_terminal = 1.0 - dones[t]
                    next_values = next_value
                else:
                    next_non_terminal = 1.0 - dones[t+1]
                    next_values = values[t+1]
                delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]
                advantages[t] = last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            returns = advantages + values

        # Flatten batch
        b_obs = observations.view(-1, obs_shape)
        b_actions = actions.view(-1, action_shape)
        b_log_probs = log_probs.view(-1)
        b_advantages = advantages.view(-1)
        b_returns = returns.view(-1)
        
        # Update policy
        for _ in range(num_epochs):
            inds = np.random.permutation(b_obs.shape[0])
            for start in range(0, b_obs.shape[0], batch_size):
                end = start + batch_size
                mb_inds = inds[start:end]
                
                new_dist, new_value = policy(b_obs[mb_inds])
                new_log_prob = new_dist.log_prob(b_actions[mb_inds]).sum(-1)
                entropy = new_dist.entropy().sum(-1)

                # Policy loss
                ratio = (new_log_prob - b_log_probs[mb_inds]).exp()
                surr1 = b_advantages[mb_inds] * ratio
                surr2 = b_advantages[mb_inds] * torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = 0.5 * ((new_value.view(-1) - b_returns[mb_inds]) ** 2).mean()

                loss = policy_loss - entropy_coef * entropy.mean() + value_coef * value_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        if episode % 10 == 0:
            print(f"Episode {episode}, Avg Reward: {rewards.sum().item() / num_envs}")

    print("Training finished.")

if __name__ == "__main__":
    train()

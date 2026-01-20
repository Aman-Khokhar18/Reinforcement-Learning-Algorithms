import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
from tqdm import tqdm

# Set device - sticking to CPU for speed on single-env tasks
device = torch.device("cpu")

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        # Shared base feature extractor
        self.base = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU()
        )
        
        # Actor specific layers
        self.actor_fc = nn.Linear(128, 128)
        self.mu_head = nn.Linear(128, action_dim)
        # log_std as a parameter provides much more stable exploration
        self.log_std = nn.Parameter(torch.zeros(action_dim)) 

        # Critic specific layers
        self.critic_fc = nn.Linear(128, 128)
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        x = self.base(x)
        
        # Actor path: mu is mean action, sigma is exploration noise
        a_x = F.relu(self.actor_fc(x))
        mu = torch.tanh(self.mu_head(a_x))
        sigma = torch.exp(self.log_std.expand_as(mu)) 
        
        # Critic path: predicts the state value
        c_x = F.relu(self.critic_fc(x))
        state_value = self.value_head(c_x)
        
        return mu, sigma, state_value

    def select_action(self, state):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        mu, sigma, state_value = self.forward(state)

        dist = Normal(mu, sigma)
        action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return action.detach().cpu().numpy().flatten(), log_prob, entropy, state_value

def update_model(optimizer, log_probs, values, rewards, entropies, gamma, entropy_coef):
    # Calculate discounted returns
    returns = []
    G = 0
    for r in rewards[::-1]:
        G = r + gamma * G
        returns.insert(0, G)
    
    returns = torch.tensor(returns, dtype=torch.float32).to(device)
    # Standardizing returns stabilizes the advantage calculation
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    
    log_probs = torch.stack(log_probs).to(device)
    values = torch.stack(values).squeeze().to(device)
    entropies = torch.stack(entropies).to(device)

    # Calculate Advantage: Actual Return minus Critic's Prediction
    # We detach values so they act as a constant baseline for the actor
    advantages = returns - values.detach() 
    
    actor_loss = -(log_probs * advantages).mean()
    critic_loss = F.mse_loss(values, returns)
    
    # Total loss: Policy improvement + Value accuracy - Exploration bonus
    total_loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropies.mean()

    optimizer.zero_grad()
    total_loss.backward()
    
    # Gradient clipping prevents "Policy Collapse" (free-falling)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
    
    optimizer.step()

if __name__ == "__main__":
    env = gym.make("LunarLander-v3", continuous=True)
    
    # Hyperparameters
    gamma = 0.95
    entropy_coef = 0.01
    learning_rate = 3e-4
    num_episodes = 500
    num_steps = 1500

    model = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    running_reward = -200
    pbar = tqdm(range(num_episodes))

    for episode in pbar:
        state, _ = env.reset()
        log_probs, values, rewards, entropies = [], [], [], []
        actual_reward = 0
        done = terminated = truncated = False
        while not done: 
            action, log_prob, val, ent = model.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            actual_reward += reward
            # Reward scaling for training stability
            rewards.append(reward / 10.0)
            log_probs.append(log_prob)
            values.append(val)
            entropies.append(ent)
            
            state = next_state
            if terminated or truncated:
                break
        
        update_model(optimizer, log_probs, values, rewards, entropies, gamma, entropy_coef)
        
        # Smooth tracking of performance
        running_reward = 0.05 * actual_reward + (1 - 0.05) * running_reward
        pbar.set_description(f"Running Reward: {running_reward:.2f} | Last: {actual_reward:.2f}")

    torch.save(model.state_dict(), "a2c_lunarlander.pth")
    env.close()
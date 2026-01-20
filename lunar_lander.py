import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
from collections import deque
import random
from tqdm import tqdm

device = torch.device("cpu")

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc_block = nn.Sequential(
            nn.Linear(state_dim, 128), 
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.fc_block(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        return (
            torch.tensor(np.array(state), dtype=torch.float32), 
            torch.tensor(np.array(action), dtype=torch.long).view(-1, 1),
            torch.tensor(np.array(reward), dtype=torch.float32).view(-1, 1),
            torch.tensor(np.array(next_state), dtype=torch.float32),
            torch.tensor(np.array(done), dtype=torch.float32).view(-1, 1)
        )

    def __len__(self):
        return len(self.buffer)

env = gym.make("LunarLander-v3", continuous=False, enable_wind=False)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

policy_net = DQN(state_dim, action_dim).to(device)
target_net = DQN(state_dim, action_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = torch.optim.Adam(policy_net.parameters(), lr=5e-4) 
memory = ReplayBuffer(50_000)

batch_size = 64
gamma = 0.99
epsilon_min = 0.02
epsilon_max = 1.0
epsilon_decay = 1000 
num_episodes = 1000
target_update = 10

def epsilon_greedy_policy(state, epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()
    else:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            return policy_net(state_t).argmax().item()

def train():
    for ep in tqdm(range(num_episodes)):
        state, _ = env.reset()
        done = False
       
        epsilon = epsilon_min + (epsilon_max - epsilon_min) * np.exp(-1.*ep/epsilon_decay)
        step = 0
        while not done:
            action = epsilon_greedy_policy(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            if step > 800:
                reward -= 100
            step += 1

            
            done = terminated or truncated
            memory.push(state, action, reward, next_state, done)

            state = next_state
            if len(memory) > batch_size:
                b_state, b_action, b_reward, b_next_state, b_done = memory.sample(batch_size)
                b_state, b_action, b_reward, b_next_state, b_done = \
                    b_state.to(device), b_action.to(device), b_reward.to(device), b_next_state.to(device), b_done.to(device)

                current_q = policy_net(b_state).gather(1, b_action)
                
                with torch.no_grad():
                    max_next_q = target_net(b_next_state).max(1)[0].view(-1, 1)
                    target_q = b_reward + (gamma * max_next_q * (1.0 - b_done))
                
                loss = nn.MSELoss()(current_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()

        if ep % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())

    torch.save(policy_net.state_dict(), "lunar_lander_dqn.pth")
    print("Model saved successfully!")

if __name__ == "__main__":
    train()
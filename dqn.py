import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import numpy as np
import random
from collections import deque
from tqdm import tqdm

# --- 1. THE BRAIN (NEURAL NETWORK) ---
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.fc(x)

# --- 2. THE MEMORY (REPLAY BUFFER) ---
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (torch.FloatTensor(np.array(state)), 
                torch.LongTensor(action).unsqueeze(1), 
                torch.FloatTensor(reward).unsqueeze(1), 
                torch.FloatTensor(np.array(next_state)), 
                torch.FloatTensor(done).unsqueeze(1))

    def __len__(self):
        return len(self.buffer)

# --- 3. HYPERPARAMETERS ---
env = gym.make("CartPole-v1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

policy_net = DQN(state_dim, action_dim).to(device)
target_net = DQN(state_dim, action_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)
memory = ReplayBuffer(10000)

batch_size = 64
gamma = 0.99
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay = 500
num_episodes = 600
target_update = 10  # How often to sync target_net

# --- 4. TRAINING LOOP ---
for ep in tqdm(range(num_episodes)):
    state, _ = env.reset()
    done = False
    total_reward = 0
    
    # Epsilon-Greedy Decay
    epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-1. * ep / epsilon_decay)
    
    while not done:
        # Action Selection
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                action = policy_net(state_t).argmax().item()
        
        next_state, reward, terminated, truncated, _ = env.step(action)          
        done = terminated or truncated
        memory.push(state, action, reward, next_state, done)
        state = next_state
        total_reward += 1 # We track the "official" score for logging

        # Optimization Step
        if len(memory) > batch_size:
            b_state, b_action, b_reward, b_next_state, b_done = memory.sample(batch_size)
            b_state, b_action, b_reward, b_next_state, b_done = b_state.to(device), b_action.to(device), b_reward.to(device), b_next_state.to(device), b_done.to(device)

            # Current Q Values
            current_q = policy_net(b_state).gather(1, b_action)
            
            # Max Next Q Values from Target Network
            with torch.no_grad():
                max_next_q = target_net(b_next_state).max(1)[0].unsqueeze(1)
                target_q = b_reward + (gamma * max_next_q * (1 - b_done))
            
            loss = nn.MSELoss()(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Sync Target Network
    if ep % target_update == 0:
        target_net.load_state_dict(policy_net.state_dict())

# --- 5. TEST THE AGENT ---
print("\nTraining Complete. Watching the agent...")
test_env = gym.make("CartPole-v1", render_mode="human")
state, _ = test_env.reset()
for _ in range(1000):
    state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
    action = policy_net(state_t).argmax().item()
    state, r, term, trunc, _ = test_env.step(action)
    if term or trunc: break
test_env.close()


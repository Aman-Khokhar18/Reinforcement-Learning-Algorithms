import gymnasium as gym
import numpy as np
import time
from tqdm import tqdm

env = gym.make("CliffWalking-v1")

alpha = 0.1   # Learning rate
gamma = 0.99    # Discount factor
epsilon = 0.5   # Initial exploration rate
min_epsilon = 0.2  
epsilon_decay = 0.995
episodes = 500

q_table = np.zeros([env.observation_space.n, env.action_space.n])

def epsilon_greedy_policy(state, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(q_table[state])  # Exploit

for ep in tqdm(range(episodes)):
    state, info = env.reset()
    terminated = truncated = False
    action = epsilon_greedy_policy(state, epsilon)
    
    while not (terminated or truncated):
        next_state, reward, terminated, truncated, info = env.step(action)
        next_action = epsilon_greedy_policy(next_state, epsilon)        # On-policy action selection

        td_target = reward + gamma * q_table[next_state][next_action]
        q_table[state][action] += alpha * (td_target - q_table[state][action])
        state = next_state
        action = next_action

    epsilon = max(min_epsilon, epsilon * epsilon_decay)

np.save("q_table.npy", q_table)
print("Training Finished")


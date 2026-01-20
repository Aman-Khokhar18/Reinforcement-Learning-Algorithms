import gymnasium as gym
import numpy as np
from collections import defaultdict
from tqdm import tqdm

env = gym.make("Taxi-v3")

alpha = 0.1   # Learning rate
gamma = 0.99    # Discount factor
epsilon = 0.5   # Initial exploration rate
min_epsilon = 0.2  
epsilon_decay = 0.995
episodes = 5000

q_table = np.zeros([env.observation_space.n, env.action_space.n])

def epsilon_greedy_policy(state, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(q_table[state])  # Exploit

for ep in tqdm(range(episodes)):
    state, info = env.reset()
    terminated = truncated = False

    while not (terminated or truncated):
        action = epsilon_greedy_policy(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)

        best_next_action = np.max(q_table[next_state])              #Q-Learning Best next action
        td_error = reward + gamma * best_next_action - q_table[state][action]
        q_table[state][action] += alpha * td_error

        state = next_state

    epsilon = max(min_epsilon, epsilon * epsilon_decay)

print("Training Finished")
np.save("Taxi_table.npy", q_table)
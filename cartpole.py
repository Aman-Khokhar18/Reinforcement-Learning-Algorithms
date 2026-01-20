import gymnasium as gym
import numpy as np
from tqdm import tqdm

alpha = 0.1   
gamma = 0.99  
epsilon = 0.1 
episodes = 5000

env = gym.make("CartPole-v1")
NUM_BINS = [6, 12, 12, 12]
low = env.observation_space.low
high = env.observation_space.high

low[1], low[3] = -10, -10
high[1], high[3] = 10, 10

q_table = np.zeros(NUM_BINS + [env.action_space.n])

def discretize_state(state):
    state_indices = []
    for i in range(len(state)):
        bin_range = np.linspace(low[i], high[i], NUM_BINS[i] - 1)
        state_index = np.digitize(state[i], bin_range)
        state_indices.append(state_index)
    return tuple(state_indices)

def epsilon_greedy_policy(state, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(q_table[state])  # Exploit
    

for ep in tqdm(range(episodes)):
    state, info = env.reset()
    state = discretize_state(state)
    terminated = truncated = False

    while not (terminated or truncated):
        action = epsilon_greedy_policy(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state = discretize_state(next_state)

        cart_x = next_state[0] 
        reward = reward - abs(cart_x) * 0.02 

        if terminated or truncated:
            reward = -100.0

        best_next_action = np.max(q_table[next_state])
        td_error = reward + gamma * best_next_action - q_table[state][action]
        q_table[state][action] += alpha * td_error

        state = next_state

print("Training Finished")
np.save("cartpole_table.npy", q_table)
import gymnasium as gym
import numpy as np
import time

file_path = "cartpole_table.npy"
env = gym.make("CartPole-v1", render_mode="human")

NUM_BINS = [6, 12, 12, 12]
low = env.observation_space.low
high = env.observation_space.high

low[1], low[3] = -10, -10
high[1], high[3] = 10, 10


def discretize_state(state):
    state_indices = []
    for i in range(len(state)):
        bin_range = np.linspace(low[i], high[i], NUM_BINS[i] - 1)
        state_index = np.digitize(state[i], bin_range)
        state_indices.append(state_index)
    return tuple(state_indices)

def load_table(file_path):
    try:
        return np.load(file_path)
    except FileNotFoundError:
        print("Q-table file not found.")
        return None
    

def watch_agent(q_table, episodes=5):
    state, info = env.reset()
    # 1. Discretize the initial state
    state = discretize_state(state)
    for ep in range(episodes):
        terminated = truncated = False
        total = 0
        while not (terminated or truncated):
            # 2. Get the best action from the Q-table (using discrete indices)
            action = np.argmax(q_table[state])
            
            # 3. Perform the action (Environment gives back continuous values)
            next_state_raw, reward, terminated, truncated, info = env.step(action)
            
            # 4. DISCRETIZE THE NEW STATE (Crucial fix)
            state = discretize_state(next_state_raw)
            total = total + reward
            time.sleep(0.05)
        print("Reward:", total)
        env.reset()

if __name__ == "__main__":
    q_table = load_table(file_path)
    if q_table is not None:
        watch_agent(q_table)
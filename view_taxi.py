import gymnasium as gym
import numpy as np
import time

file_path = "Taxi_table.npy"

def load_table(file_path):
    try:
        return np.load(file_path)
    except FileNotFoundError:
        print("Q-table file not found.")
        return None

def watch_agent(q_table):
    env = gym.make("Taxi-v3", render_mode="human")
    state, info = env.reset()
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.argmax(q_table[state])
        state, reward, terminated, truncated, info = env.step(action)
        time.sleep(0.3)
    env.close()


if __name__ == "__main__":
    q_table = load_table(file_path)
    if q_table is not None:
        for _ in range(5):
            watch_agent(q_table)
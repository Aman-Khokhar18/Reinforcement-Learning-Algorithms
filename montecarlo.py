import gymnasium as gym
import numpy as np
from collections import defaultdict
import time

env = gym.make("CliffWalking-v1")

alpha = 0.1    # Learning rate
gamma = 0.99    # Discount factor
epsilon = 0.2   # Exploration rate
episodes = 500

q_table = np.zeros([env.observation_space.n, env.action_space.n])

def epsilon_greedy_policy(state, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(q_table[state])  # Exploit


for ep in range(episodes):
    state, info = env.reset()
    episode_history = []
    terminated = truncated = False

    while not (terminated or truncated):
        action = epsilon_greedy_policy(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        episode_history.append((state, action, reward))
        state = next_state

    G = 0
    visited = set()
    for s,a,r in reversed(episode_history):
        G = r + gamma * G

        if (s,a) not in visited:
            q_table[s][a] += alpha * (G - q_table[s][a])
            visited.add((s,a))

    if ep % 500 == 0:
        print(f"Episode {ep} finished")

print("Training Finished")

view_env = gym.make("CliffWalking-v1", render_mode="human")
state, info = view_env.reset()
terminated = truncated = False
while not (terminated or truncated):
    action = np.argmax(q_table[state])
    state, reward, terminated, truncated, info = view_env.step(action)
    time.sleep(0.3)
view_env.close()
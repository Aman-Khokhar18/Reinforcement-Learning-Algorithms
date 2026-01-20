import gymnasium as gym
import numpy as np
from collections import defaultdict
import time

env = gym.make("Taxi-v3")

# Hyperparameters
alpha_actor = 0.01   # Learning rate for the Actor
alpha_critic = 0.1   # Learning rate for the Critic (usually faster)
gamma = 0.99
episodes = 2000

# The Actor: Stores probabilities (or preferences) for actions
actor_table = defaultdict(lambda: np.zeros(env.action_space.n))

# The Critic: Stores the value of being in a state V(s)
critic_table = defaultdict(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()

def choose_action(state):
    probs = softmax(actor_table[state])
    return np.random.choice(range(env.action_space.n), p=probs)

for ep in range(episodes):
    state, _ = env.reset()
    terminated = truncated = False
    
    while not (terminated or truncated):
        action = choose_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        # 1. The Critic (Coach) evaluates the situation
        # TD Target = Reward + Gamma * V(next_state)
        td_target = reward + (0 if terminated else gamma * critic_table[next_state])
        td_error = td_target - critic_table[state]
        
        # 2. Update the Critic: Learn to predict values better
        critic_table[state] += alpha_critic * td_error
        
        # 3. Update the Actor: If td_error > 0, make this action more likely
        # This is a simplified version of the Policy Gradient update
        actor_table[state][action] += alpha_actor * td_error
        
        state = next_state

    if ep % 500 == 0:
        print(f"Episode {ep} finished")

print("Actor-Critic Training Finished")

# Visualization
view_env = gym.make("Taxi-v3", render_mode="human")
state, _ = view_env.reset()
terminated = truncated = False
while not (terminated or truncated):
    # For visualization, we just pick the most likely action
    action = np.argmax(actor_table[state])
    state, _, terminated, truncated, _ = view_env.step(action)
    time.sleep(0.3)
view_env.close()
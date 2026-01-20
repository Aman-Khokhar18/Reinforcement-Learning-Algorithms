import gymnasium as gym
import numpy as np
from collections import defaultdict
import time

env = gym.make("Taxi-v3")

# Hyperparameters
alpha = 0.1
gamma = 0.99
epsilon = 0.1
n = 5  
episodes = 2000

q_table = defaultdict(lambda: np.zeros(env.action_space.n))

def epsilon_greedy(state, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()
    return np.argmax(q_table[state])

for ep in range(episodes):
    state, _ = env.reset()
    action = epsilon_greedy(state, epsilon)
    
    # Store history for the current episode
    states = [state]
    actions = [action]
    rewards = [0] # Dummy reward for index alignment
    
    T = float('inf')
    t = 0
    
    while True:
        if t < T:
            next_state, reward, terminated, truncated, _ = env.step(actions[t])
            states.append(next_state)
            rewards.append(reward)
            
            if terminated or truncated:
                T = t + 1
            else:
                actions.append(epsilon_greedy(next_state, epsilon))
        
        # tau is the index of the state being updated
        tau = t - n + 1
        
        if tau >= 0:
            # Calculate the n-step return G
            G = sum([gamma**(i - tau - 1) * rewards[i] for i in range(tau + 1, min(tau + n, T) + 1)])
            
            # If the n-step lookahead doesn't hit the end, add the bootstrapped value
            if tau + n < T:
                G += (gamma**n) * q_table[states[tau + n]][actions[tau + n]]
            
            # Update the Q-value of the state-action from 'n' steps ago
            state_to_update = states[tau]
            action_to_update = actions[tau]
            q_table[state_to_update][action_to_update] += alpha * (G - q_table[state_to_update][action_to_update])
            
        if tau == T - 1:
            break
        t += 1

    if ep % 500 == 0:
        print(f"Episode {ep} finished")

print("n-step SARSA Training Finished")

# Visualization
view_env = gym.make("Taxi-v3", render_mode="human")
state, _ = view_env.reset()
terminated = truncated = False
while not (terminated or truncated):
    action = np.argmax(q_table[state])
    state, _, terminated, truncated, _ = view_env.step(action)
    time.sleep(0.3)
view_env.close()
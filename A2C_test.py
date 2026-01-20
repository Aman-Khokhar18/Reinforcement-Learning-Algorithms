import torch
import gymnasium as gym
from A2C import ActorCritic
import time

def test(model_path, num_test_episodes=5, render=True):
    # 1. Setup Environment
    # We use 'human' render mode to watch the lander
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", continuous=True, render_mode=render_mode)
    
    # 2. Load Model
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    model = ActorCritic(state_dim, action_dim)
    model.load_state_dict(torch.load(model_path))
    model.eval()  # Set to evaluation mode (important for Dropout/BatchNorm)

    print(f"Starting testing for {num_test_episodes} episodes...")

    for episode in range(num_test_episodes):
        state, _ = env.reset()
        episode_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            # Convert state to float32 tensor
            state_tensor = torch.from_numpy(state).float().unsqueeze(0)
            
            with torch.no_grad():
                # We only need 'mu' for testing to get the best predicted action
                mu, sigma, _ = model(state_tensor)
            
            # Use mu directly for deterministic testing
            action = mu.numpy().flatten()
            
            # Step the environment
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            
        print(f"Episode {episode + 1}: Total Reward = {episode_reward:.2f}")

    env.close()

if __name__ == "__main__":
    # Ensure this path matches where you saved your model
    MODEL_PATH = "a2c_lunarlander.pth" 
    test(MODEL_PATH)
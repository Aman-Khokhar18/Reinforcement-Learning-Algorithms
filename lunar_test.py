import torch
import gymnasium as gym
from lunar_lander import DQN
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = gym.make("LunarLander-v3", render_mode="human", continuous=False)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

test_net = DQN(state_dim, action_dim).to(device).to(torch.bfloat16)
test_net.load_state_dict(torch.load("lunar_lander_dqn.pth", weights_only=True))
test_net.eval()

for _ in range(5):
    state, _ = env.reset()
    done = False

    while not done:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.bfloat16).unsqueeze(0).to(device)
            action = test_net(state_t).argmax().item()
        
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        time.sleep(0.01)

env.close()
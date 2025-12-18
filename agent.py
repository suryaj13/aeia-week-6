import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import cv2
from collections import deque
import matplotlib.pyplot as plt

# Check for Apple Silicon (M1/M2/M3)
accelerator = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Hardware acceleration: {accelerator}")

# --- WRAPPERS ---
class ResizeFrame(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(84, 84), dtype=np.uint8)

    def observation(self, obs):
        if isinstance(obs, tuple): obs = obs[0]
        # Convert RGB -> Grayscale
        gray_img = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        # Shrink to 84x84
        return cv2.resize(gray_img, (84, 84), interpolation=cv2.INTER_AREA)

class CarControls(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(5)
        self.controls = [
            [0.0, 0.0, 0.0],  # Idle
            [-1.0, 0.0, 0.0], # Left
            [1.0, 0.0, 0.0],  # Right
            [0.0, 1.0, 0.0],  # Gas
            [0.0, 0.0, 0.8]   # Brake
        ]

    def action(self, idx):
        # THIS WAS THE FIX: Convert list to numpy array
        return np.array(self.controls[idx], dtype=np.float32)

# --- NETWORK ---
class CarNet(nn.Module):
    def __init__(self, input_shape, n_actions):
        super(CarNet, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        dummy_input = torch.zeros(1, *input_shape)
        conv_out = self.conv(dummy_input)
        flat_size = int(np.prod(conv_out.size()))
        
        self.head = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.head(x)

# --- SETUP ---
env = gym.make("CarRacing-v3", render_mode="rgb_array")
env = CarControls(env)
env = ResizeFrame(env)
env = gym.wrappers.FrameStackObservation(env, stack_size=4)

# Config
LR = 1e-4
GAMMA = 0.99
MEM_SIZE = 40000
BATCH = 32
EPSILON = 1.0
MIN_EPSILON = 0.1
DECAY_STEPS = 80000

# Init
q_network = CarNet(env.observation_space.shape, env.action_space.n).to(accelerator)
target_network = CarNet(env.observation_space.shape, env.action_space.n).to(accelerator)
target_network.load_state_dict(q_network.state_dict())

opt = optim.RMSprop(q_network.parameters(), lr=LR)
replay_buffer = deque(maxlen=MEM_SIZE)

print("Starting main loop...")

# --- TRAIN ---
total_steps = 0
scores = []

try:
    for ep in range(500):
        state, _ = env.reset()
        score = 0
        done = False
        
        while not done:
            EPSILON = max(MIN_EPSILON, 1.0 - (total_steps / DECAY_STEPS))
            
            if random.random() < EPSILON:
                action = env.action_space.sample()
            else:
                s_tensor = torch.tensor(np.array(state), dtype=torch.float32).unsqueeze(0).to(accelerator)
                with torch.no_grad():
                    action = q_network(s_tensor).argmax().item()
            
            next_state, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            score += reward
            
            replay_buffer.append((state, action, reward, next_state, done))
            state = next_state
            total_steps += 1
            
            if len(replay_buffer) > BATCH:
                batch = random.sample(replay_buffer, BATCH)
                s, a, r, ns, d = zip(*batch)
                
                s_t = torch.tensor(np.array(s), dtype=torch.float32).to(accelerator)
                a_t = torch.tensor(a).unsqueeze(1).to(accelerator)
                r_t = torch.tensor(r, dtype=torch.float32).unsqueeze(1).to(accelerator)
                ns_t = torch.tensor(np.array(ns), dtype=torch.float32).to(accelerator)
                d_t = torch.tensor(d, dtype=torch.float32).unsqueeze(1).to(accelerator)
                
                curr_q = q_network(s_t).gather(1, a_t)
                next_q = target_network(ns_t).max(1)[0].unsqueeze(1)
                target = r_t + (GAMMA * next_q * (1 - d_t))
                
                loss = nn.MSELoss()(curr_q, target)
                
                opt.zero_grad()
                loss.backward()
                opt.step()
            
            if total_steps % 1000 == 0:
                target_network.load_state_dict(q_network.state_dict())
                
        scores.append(score)
        if ep % 5 == 0:
            print(f"Game {ep}: Score {score:.1f} (Epsilon {EPSILON:.2f})")

except KeyboardInterrupt:
    print("User stopped training.")

# Save
torch.save(q_network.state_dict(), "final_weights.pth")

plt.plot(scores)
plt.xlabel("Game")
plt.ylabel("Score")
plt.title("Training Progress")
plt.savefig("learning_curve.png")
print("Saved learning_curve.png")
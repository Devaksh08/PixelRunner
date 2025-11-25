import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.pixelrunner_env import PixelRunnerEnv
import numpy as np

env = PixelRunnerEnv(max_steps=200)
state = env.reset()

print("Initial Observation:", state)

done = False
episode_reward = 0
steps = 0

while not done:
    action = np.random.choice([0, 1])  # random agent
    state, reward, done, info = env.step(action)
    episode_reward += reward
    steps += 1

print("\nEpisode Finished")
print("Steps Survived:", steps)
print("Total Reward:", episode_reward)

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.pixelrunner_env import PixelRunnerEnv
import pygame
import numpy as np

pygame.init()  # <-- IMPORTANT: Initialize pygame before anything else

env = PixelRunnerEnv(max_steps=500)
state = env.reset()

running = True

# Create a window FIRST so pygame.event.get() works
screen = pygame.display.set_mode((env.screen_w, env.screen_h))
pygame.display.set_caption("PixelRunner RL Game")

while running:
    # Handle QUIT event
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Random actions to visualize
    action = np.random.choice([0, 1])
    state, reward, done, info = env.step(action)

    env.render()

    if done:
        env.reset()

env.close()
pygame.quit()

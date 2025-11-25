# tests/eval_agent.py
import sys, os
import torch
import numpy as np
import pygame

# allow importing from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.pixelrunner_env import PixelRunnerEnv
from agent.dqn import DQNAgent


def run_agent(render=True):
    env = PixelRunnerEnv(max_steps=2000)
    state_dim = env._get_obs().shape[0]
    action_dim = 2
    
    pygame.init()
    screen = pygame.display.set_mode((env.screen_w, env.screen_h))
    pygame.display.set_caption("PixelRunner - Trained Agent")

    # create agent
    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)

    # load trained weights
    agent.q_net.load_state_dict(torch.load("models/pixelrunner_dqn.pth", map_location=agent.device))
    agent.q_net.eval()

    print("Loaded trained model. Running agent...")

    state = env.reset()
    done = False
    total_reward = 0

    while True:  # continuous loop
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        # Agent picks best action (greedy)
        with torch.no_grad():
            s_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(agent.device)
            action = int(agent.q_net(s_t).argmax().cpu().numpy())

        # apply action
        state, reward, done, _ = env.step(action)
        total_reward += reward

        if render:
            env.render()

        if done:
            print(f"Episode finished. Total reward: {total_reward:.1f}")
            total_reward = 0
            state = env.reset()  # restart episode


if __name__ == "__main__":
    run_agent()

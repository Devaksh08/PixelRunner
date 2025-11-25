# main.py
import os
import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.pixelrunner_env import PixelRunnerEnv
from agent.dqn import DQNAgent


def evaluate_policy(env, agent, episodes=3):
    scores = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        ep_reward = 0

        while not done:
            action = agent.select_action(state)
            state, reward, done, _ = env.step(action)
            ep_reward += reward

        scores.append(ep_reward)

    return np.mean(scores)


def train(episodes=200, max_steps=500, batch_size=64):
    os.makedirs("models", exist_ok=True)

    env = PixelRunnerEnv(max_steps=max_steps)
    state_dim = env._get_obs().shape[0]
    action_dim = 2

    agent = DQNAgent(state_dim, action_dim)
    episode_rewards = []
    losses = []
    total_steps = 0

    start = time.time()

    for ep in range(1, episodes + 1):
        state = env.reset()
        ep_reward = 0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)

            agent.replay.push(state, action, reward, next_state, float(done))
            state = next_state
            ep_reward += reward
            total_steps += 1

            loss = agent.train_step(batch_size)
            if loss:
                losses.append(loss)

            # update target network every 2000 steps
            if total_steps % 2000 == 0:
                agent.update_target()

        episode_rewards.append(ep_reward)

        if ep % 10 == 0:
            eval_score = evaluate_policy(env, agent, episodes=2)
            print(f"[EP {ep}] Reward={ep_reward:.1f}, Eval={eval_score:.1f}, Replay={len(agent.replay)}")

    # Save model
    torch.save(agent.q_net.state_dict(), "models/pixelrunner_dqn.pth")
    print("Model saved to models/pixelrunner_dqn.pth")

    # Plot training rewards
    plt.plot(episode_rewards)
    plt.title("Training Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.savefig("models/training_plot.png")
    print("Training plot saved to models/training_plot.png")

    print("Training complete.")
    env.close()


if __name__ == "__main__":
    train()

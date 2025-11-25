import random
import numpy as np
from collections import deque, namedtuple

import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------
# Q-Network (Neural Network)
# ---------------------------
class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.model(x)


# ---------------------------
# Replay Memory
# ---------------------------
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*samples))
        return batch

    def __len__(self):
        return len(self.buffer)


# ---------------------------
# DQN Agent
# ---------------------------
class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.gamma = gamma

        self.eps_start = 1.0
        self.eps_end = 0.1
        self.eps_decay = 5000
        self.steps_done = 0

        self.replay = ReplayBuffer()

    # Epsilon-greedy action selection
    def select_action(self, state):
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
                        np.exp(-1. * self.steps_done / self.eps_decay)

        self.steps_done += 1

        if random.random() < eps_threshold:
            return random.randint(0, 1)
        else:
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_net(state_t)
            return q_values.argmax().item()

    # Training step using Replay Buffer
    def train_step(self, batch_size=64):
        if len(self.replay) < batch_size:
            return None  # not enough samples

        transitions = self.replay.sample(batch_size)

        states = torch.tensor(np.array(transitions.state), dtype=torch.float32).to(self.device)
        actions = torch.tensor(transitions.action).long().to(self.device).unsqueeze(1)
        rewards = torch.tensor(transitions.reward, dtype=torch.float32).to(self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(transitions.next_state), dtype=torch.float32).to(self.device)
        dones = torch.tensor(transitions.done, dtype=torch.float32).to(self.device).unsqueeze(1)

        # Compute Q(s,a)
        q_values = self.q_net(states).gather(1, actions)

        # Compute target Q-values
        with torch.no_grad():
            # Double DQN target calculation

            # 1. Select best action using online network
            next_q_online = self.q_net(next_states)
            best_actions = next_q_online.argmax(1).unsqueeze(1)

            # 2. Evaluate chosen action using target network
            next_q_target = self.target_net(next_states).gather(1, best_actions)

            # 3. Compute final target
            target_q = rewards + self.gamma * next_q_target * (1 - dones)

        loss = nn.MSELoss()(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())


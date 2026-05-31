import random
from collections import deque

import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, points, in_channels=3):
        super(DQN, self).__init__()
        self.points = points
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * points * points, 512)
        self.fc11 = nn.Linear(512, 512)
        self.drop1 = nn.Dropout(0.2)
        self.fc12 = nn.Linear(512, 512)
        # action size will be set externally
        self.fc2 = None

    def build_head(self, num_actions):
        self.fc2 = nn.Linear(512, num_actions)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc11(x))
        # x = self.drop1(x)
        x = torch.relu(self.fc12(x))
        return self.fc2(x)


class ReplayBuffer:
    def __init__(self, capacity=500000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

import random
import os

import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim

from model import DQN, ReplayBuffer

class DQNAgent:
    def __init__(
        self,
        points,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        gamma=0.90,
        lr=0.001,
    ):
        self.points = points
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.direction_count = points * (points - 1)
        self.num_actions = self.direction_count * 2
        self.policy_net = DQN(points, in_channels=3)
        self.policy_net.build_head(self.num_actions)
        self.target_net = DQN(points, in_channels=3)
        self.target_net.build_head(self.num_actions)
        self.policy_net = self.policy_net.to(self.device)
        self.target_net = self.target_net.to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer()
        self.update_target_every = 1000
        self.step_count = 0

    def action_to_index(self, action):
        # action = (orient, r, c)
        orient, r, c = action
        if orient == "h":
            return r * (self.points - 1) + c
        else:
            return self.direction_count + r * self.points + c

    def index_to_action(self, index):
        if index < self.direction_count:
            r = index // (self.points - 1)
            c = index % (self.points - 1)
            return "h", r, c
        idx = index - self.direction_count
        r = idx // self.points
        c = idx % self.points
        return "v", r, c

    def probs(self, state, valid_actions):
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze()
            valid_q_values = [
                q_values[self.action_to_index(a)].item() for a in valid_actions
            ]
            probs = torch.softmax(torch.tensor(valid_q_values), dim=0)
            ret = probs.cpu().numpy()
            ret = [(a, p) for a, p in zip(valid_actions, ret)]
            return ret

    def select_action(self, state, valid_actions, verbose=False):
        # state: numpy array with shape (2, points, points)
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze()
            valid_q_values = [
                q_values[self.action_to_index(a)].item() for a in valid_actions
            ]
            if verbose:
                print(
                    f"Q-value stats: mean={q_values.mean().item():.3f} max={q_values.max().item():.3f} min={q_values.min().item():.3f}"
                )

                print("valid_q_std =", np.std(valid_q_values).item())

                probs = torch.softmax(torch.tensor(valid_q_values), dim=0)

                entropy = -torch.sum(probs * torch.log(probs + 1e-8)).item()
                print(f"Entropy={entropy:.3f}")

            return valid_actions[int(np.argmax(valid_q_values))]

    def train_step(self, batch_size=32):
        if len(self.replay_buffer) < batch_size:
            return
        batch = self.replay_buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert lists of numpy arrays to single numpy arrays for efficiency
        states_np = np.array(states, dtype=np.float32)
        next_states_np = np.array(next_states, dtype=np.float32)
        actions_np = np.array(actions, dtype=np.int64)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=np.float32)

        states = torch.from_numpy(states_np).to(self.device)
        actions = torch.from_numpy(actions_np).to(self.device)
        rewards = torch.from_numpy(rewards_np).to(self.device)
        next_states = torch.from_numpy(next_states_np).to(self.device)
        dones = torch.from_numpy(dones_np).to(self.device)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        batch_sz = next_states.size(0)
        p = self.points

        # 通道 0: 水平边，形状 (B, p, p)，仅前 p-1 列有意义
        # 边未被占用 → ch_h == 0 → 该 action 合法
        h_valid = next_states[:, 0, :, : p - 1] == 0  # (B, p, p-1)
        h_mask = h_valid.reshape(batch_sz, -1)  # (B, p*(p-1))  row-major flatten

        # 通道 1: 垂直边，形状 (B, p, p)，仅前 p-1 行有意义
        v_valid = next_states[:, 1, : p - 1, :] == 0  # (B, p-1, p)
        v_mask = v_valid.reshape(batch_sz, -1)  # (B, (p-1)*p)

        # 拼接得到完整的 (B, num_actions) 布尔掩码，全程在 GPU 上
        masks_t = torch.cat([h_mask, v_mask], dim=1)  # (B, 2*p*(p-1))

        with torch.no_grad():

            next_q_online = self.policy_net(next_states)
            next_q_online[~masks_t] = float("-inf")
            next_actions = next_q_online.argmax(dim=1, keepdim=True)

            next_q_target = self.target_net(next_states)
            next_q_values = next_q_target.gather(1, next_actions).squeeze(1)

        target_q = rewards + self.gamma * next_q_values * (1 - dones)

        loss = nn.SmoothL1Loss()(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)

        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.update_target_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型文件不存在: {path}")
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())

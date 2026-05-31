import random
import sys

import numpy as np

from environment import GameEnvironment
from interface import AsciiInterface
from dqnAgent import DQNAgent

np.set_printoptions(precision=2)


class RandomAgent:
    def select_action(self, state, valid_actions):
        return random.choice(valid_actions)


class Robot:
    def __init__(self, points, agent_type="random", model_path=None):
        self.points = points
        self.env = GameEnvironment(points=self.points)
        if agent_type == "dqn":
            self.agent = DQNAgent(points)
            if model_path:
                self.agent.load(model_path)
        elif agent_type == "random":
            self.agent = RandomAgent()
        else:
            raise ValueError(f"不支持的agent_type: {agent_type}")

    def to_eval(self):
        if isinstance(self.agent, DQNAgent):
            self.agent.policy_net.eval()
            self.agent.target_net.eval()

    def state_to_tensor(self, board_state, playing_side):
        n = board_state.points
        owns = np.array(board_state.boxes).reshape(n - 1, n - 1)
        horiz = np.array(board_state.horiz).reshape(n, n - 1)
        vert = np.array(board_state.vert).reshape(n - 1, n)
        ch_h = np.zeros((n, n), dtype=np.float32)
        ch_v = np.zeros((n, n), dtype=np.float32)
        ch_o = np.zeros((n, n), dtype=np.float32)

        ch_h[:, : n - 1] = (horiz != 0).astype(np.float32)
        ch_v[: n - 1, :] = (vert != 0).astype(np.float32)

        ch_o[: n - 1, : n - 1] = np.where(
            owns == playing_side, 1.0, np.where(owns == 0, 0.0, -1.0)
        )
        return np.stack([ch_h, ch_v, ch_o], axis=0)

    def get_valid_actions(self, board_state):
        n = board_state.points
        horiz = np.array(board_state.horiz).reshape(n, n - 1)
        vert = np.array(board_state.vert).reshape(n - 1, n)
        actions = []
        for r in range(n):
            for c in range(n - 1):
                if horiz[r, c] == 0:
                    actions.append(("h", r, c))
        for r in range(n - 1):
            for c in range(n):
                if vert[r, c] == 0:
                    actions.append(("v", r, c))
        return actions

    def reset_environment(self):
        self.env.reset_state()
        return self.env.get_board_state()

    def make_move(self, orient, row, col, player):
        return self.env.MakeMove(orient, row, col, player)

    def select_action_from_state(self, board_state, verbose=False):
        valid_actions = self.get_valid_actions(board_state)
        if not valid_actions:
            return None
        if hasattr(self.agent, "select_action"):
            state_tensor = self.state_to_tensor(board_state, board_state.current_player)
            return self.agent.select_action(
                state_tensor, valid_actions, verbose=verbose
            )
        return self.agent.select_action(None, valid_actions)

    def predict(self):
        state = self.env.get_board_state()
        if state.finished:
            return None
        action = self.select_action_from_state(state)
        if action is None:
            return None
        orient, r, c = action
        return orient, r, c, state.current_player

    def train_against_opponent(
        self,
        opponent_agent,
        episodes=1000,
        batch_size=64,
        save_path=None,
        log_interval=50,
    ):
        i = 0
        stats = {"win": 0, "loss": 0, "draw": 0}
        for ep in range(episodes):
            state = self.reset_environment()
            playing_side = random.choice([1, 2])
            buffer = []

            while not state.finished:
                if state.current_player == playing_side:
                    # agent's turn
                    s_arr = self.state_to_tensor(state, playing_side)
                    action = self.agent.select_action(
                        s_arr, self.get_valid_actions(state)
                    )
                    orient, r, c = action
                    score_before_p1 = state.score_p1
                    score_before_p2 = state.score_p2
                    self.make_move(
                        orient, r, c, state.current_player
                    )
                    next_state = self.env.get_board_state()

                    # let opponent play until it's agent's turn again (or terminal)
                    while (
                        not next_state.finished
                    ) and next_state.current_player != playing_side:
                        opp_actions = self.get_valid_actions(next_state)
                        if not opp_actions:
                            break
                        try:
                            opp_action = opponent_agent.select_action(
                                self.state_to_tensor(next_state, 3 - playing_side),
                                opp_actions,
                            )
                        except TypeError:
                            opp_action = opponent_agent.select_action(None, opp_actions)
                        self.make_move(
                            opp_action[0],
                            opp_action[1],
                            opp_action[2],
                            next_state.current_player,
                        )
                        next_state = self.env.get_board_state()

                    score_after_p1 = next_state.score_p1
                    score_after_p2 = next_state.score_p2
                    reward = (
                        float(
                            (score_after_p1 - score_before_p1)
                            - (score_after_p2 - score_before_p2)
                        )
                        * (1 if playing_side == 1 else -1)
                    )
                    done = next_state.finished
                    buffer.append(
                        (
                            s_arr,
                            self.agent.action_to_index(action),
                            reward,
                            self.state_to_tensor(next_state, playing_side),
                            float(done),
                        )
                    )
                    if i % 12 == 0:
                        self.agent.train_step(batch_size)
                    state = next_state
                else:
                    opp_actions = self.get_valid_actions(state)
                    if not opp_actions:
                        break
                    opp_action = opponent_agent.select_action(
                        self.state_to_tensor(state, 3 - playing_side), opp_actions
                    )
                    self.make_move(
                        opp_action[0],
                        opp_action[1],
                        opp_action[2],
                        state.current_player,
                    )
                    state = self.env.get_board_state()

                i += 1

            # episode terminal bookkeeping
            if state.winner == playing_side:
                terminal_reward = 5.0
                stats["win"] += 1
            elif state.winner == 3 - playing_side:
                terminal_reward = -5.0
                stats["loss"] += 1
            else:
                terminal_reward = 0.0
                stats["draw"] += 1

            cumulative = terminal_reward

            for idx in reversed(range(len(buffer))):
                s, a, r, ns, d = buffer[idx]
                cumulative = r + self.agent.gamma * cumulative
                self.agent.replay_buffer.push(s, a, cumulative, ns, d)


            if (ep + 1) % log_interval == 0:
                print(
                    f"Episode {ep+1}/{episodes} finished. win={stats['win']} loss={stats['loss']} draw={stats['draw']} epsilon={self.agent.epsilon:.3f}"
                )

        if save_path:
            self.save_model(save_path)
        return stats

    def evaluate_against_opponent(self, opponent_agent, games=100):
        verbose_step = games - 1

        self.agent.policy_net.eval()
        self.agent.target_net.eval()

        eps_backup = self.agent.epsilon
        self.agent.epsilon = 0.0
        if hasattr(opponent_agent, "epsilon"):
            opponent_agent.epsilon = 0.05
        stats = {"win": 0, "loss": 0, "draw": 0}
        for i in range(games):
            state = self.reset_environment()
            playing_side = random.choice([1, 2])
            while not state.finished:
                if verbose_step == i:
                    print(f"评估第 {i+1}/{games} 场，当前棋盘状态：")
                    iface = AsciiInterface(points=self.points)
                    iface.state = state
                    probs = self.agent.probs(
                        self.state_to_tensor(state, playing_side),
                        self.get_valid_actions(state),
                    )
                    iface.display_board_with_probs(probs)
                if state.current_player == playing_side:
                    action = self.select_action_from_state(
                        state, verbose=(i == verbose_step)
                    )
                    if action is None:
                        break
                    self.make_move(
                        action[0], action[1], action[2], state.current_player
                    )
                else:
                    action = self.get_valid_actions(state)
                    if not action:
                        break
                    try:
                        action = opponent_agent.select_action(
                            self.state_to_tensor(state, 3 - playing_side), action
                        )
                    except TypeError:
                        action = opponent_agent.select_action(None, action)
                    self.make_move(
                        action[0], action[1], action[2], state.current_player
                    )
                state = self.env.get_board_state()

            if state.winner == playing_side:
                stats["win"] += 1
            elif state.winner == 3 - playing_side:
                stats["loss"] += 1
            else:
                stats["draw"] += 1

        self.agent.policy_net.train()
        self.agent.target_net.train()
        self.agent.epsilon = eps_backup
        return stats

    def save_model(self, path):
        self.agent.save(path)

    def load_model(self, path):
        self.agent.load(path)

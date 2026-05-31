import sys
from types import SimpleNamespace

import numpy as np

import environment
import robot


class AsciiInterface:
    def __init__(self, points=None):
        self.points = points
        self.last_state = None
        self.state = environment.GameEnvironment(self.points)

    def display_board_with_probs(self, probs):
        self.horiz = np.zeros((self.points, self.points - 1), dtype=float)
        self.vert = np.zeros((self.points - 1, self.points), dtype=float)
        for i in range(len(probs)):
            action, p = probs[i]
            orient, r, c = action
            if orient == 'h':
                self.horiz[r, c] = p
            else:
                self.vert[r, c] = p
        print("当前棋盘状态（边上数字为动作概率）:")
        self.last_state = self.state
        lines = []
        for r in range(self.points):
            # top line with '+' and horizontals
            top = ""
            for c in range(self.points):
                top += " +  "
                if c < self.points - 1:
                    top += " " + (str(self.horiz[r, c] if self.horiz[r, c] > 0.01 else "<.01")[:4] if self.state.horiz[r, c] == 0 else "----") + " "
            lines.append(top)
            # middle line with verticals and boxes (skip after last row)
            if r < self.points - 1:
                mid = ""
                for c in range(self.points):
                    mid += str(self.vert[r, c] if self.vert[r, c] > 0.01 else "<.01")[:4] if self.state.vert[r, c] == 0 else " || "
                    if c < self.points - 1:
                        owner = int(self.state.boxes[r, c])
                        mid += f"  {owner}   " if owner in (1, 2) else "      "
                lines.append(mid)
        print("\n\n".join(lines))
        print(
            f"Score: P1={self.state.score_p1}  P2={self.state.score_p2}   Current player: {self.state.current_player}"
        )
        if self.state.finished:
            if self.state.winner == 0:
                print("Result: Draw")
            else:
                print(f"Winner: Player {self.state.winner}")

    def display_board(self):
        self.last_state = self.state
        lines = []
        for r in range(self.points):
            # top line with '+' and horizontals
            top = ""
            for c in range(self.points):
                top += "+"
                if c < self.points - 1:
                    top += "---" if self.state.horiz[r, c] != 0 else "   "
            lines.append(top)
            # middle line with verticals and boxes (skip after last row)
            if r < self.points - 1:
                mid = ""
                for c in range(self.points):
                    mid += "|" if self.state.vert[r, c] != 0 else " "
                    if c < self.points - 1:
                        owner = int(self.state.boxes[r, c])
                        mid += f" {owner} " if owner in (1, 2) else "   "
                lines.append(mid)
        print("\n".join(lines))
        print(
            f"Score: P1={self.state.score_p1}  P2={self.state.score_p2}   Current player: {self.state.current_player}"
        )
        if self.state.finished:
            if self.state.winner == 0:
                print("Result: Draw")
            else:
                print(f"Winner: Player {self.state.winner}")

    def get_user_move(self):
        n = self.last_state.points
        prompt = '输入移动 (格式: h row col，例如 "h 2 3")，或输入 q 退出: '
        while True:
            raw = input(prompt).strip()
            if not raw:
                continue
            parts = raw.split()
            if len(parts) == 1 and parts[0].lower() in ("q", "quit", "exit"):
                print("退出")
                sys.exit(0)
            if len(parts) != 3:
                print("输入格式错误，请输入: h row col")
                continue
            orient = parts[0].lower()
            if orient not in ("h", "v"):
                print("方向必须为 'h' 或 'v'")
                continue

            try:
                row = int(parts[1])
                col = int(parts[2])
            except ValueError:
                print("行/列必须为整数")
                continue
            if orient == "h":
                if not (0 <= row < n and 0 <= col < n - 1):
                    print(f"水平边坐标超出范围，row in [0,{n-1}], col in [0,{n-2}]")
                    continue
                if self.last_state.horiz[row, col] != 0:
                    print("该水平边已被占用，请重试")
                    continue
            else:
                if not (0 <= row < n - 1 and 0 <= col < n):
                    print(f"垂直边坐标超出范围，row in [0,{n-2}], col in [0,{n-1}]")
                    continue
                if self.last_state.vert[row, col] != 0:
                    print("该垂直边已被占用，请重试")
                    continue
            return orient, row, col


class HumanVsRobotAsciiInterface:
    def __init__(self, points, opp_robot, human_player=1, timeout=None):
        self.points = points
        self.opp_robot: robot.Robot = opp_robot

        self.human_player = human_player
        self.iface = AsciiInterface(points=points)

    def run(self):
        self.iface.display_board()
        while self.iface.state.finished is False:
            if self.iface.state.current_player == self.human_player:
                orient, row, col = self.iface.get_user_move()
                move = (orient, row, col, self.human_player)
                print(
                    f"玩家落子: {orient} {row} {col}"
                )
            else:
                # robot turn
                actions = self.opp_robot.get_valid_actions(self.iface.state)
                probs = self.opp_robot.agent.probs(self.opp_robot.state_to_tensor(self.iface.state, 3 - self.human_player), actions)
                self.iface.display_board_with_probs(probs)
                move = (*self.opp_robot.select_action_from_state(self.iface.state), 3 - self.human_player)
                print(f"机器人落子: {move}")
            self.iface.state.MakeMove(*move)

            self.iface.display_board()
        print("Game ended.")
        print(
            f"Final score: P1={getattr(self.iface.state, 'score_p1', 0)}, P2={getattr(self.iface.state, 'score_p2', 0)}"
        )
        if getattr(self.iface.state, "winner", 0) == 0:
            print("Result: Draw")
        else:
            print(f"Winner: Player {getattr(self.iface.state, 'winner', 0)}")


if __name__ == "__main__":
    
    model_path = sys.argv[1]
    points = 6
    opp_robot = robot.Robot(
        points=points,
        agent_type="dqn",
        model_path=model_path,
    )
    opp_robot.to_eval()
    opp_robot.agent.epsilon = 0.0
    iface = HumanVsRobotAsciiInterface(points=points, opp_robot=opp_robot, human_player=1)
    iface.run()

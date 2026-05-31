import numpy as np


class GameEnvironment:

    def __init__(self, points=6):
        self.points = points
        self.reset_state()

    def reset_state(self):
        n = self.points
        # 水平边：n rows, n-1 cols
        self.horiz = np.zeros((n, n - 1), dtype=int)
        # 垂直边：n-1 rows, n cols
        self.vert = np.zeros((n - 1, n), dtype=int)
        # 方框：n-1 x n-1, owner 0/1/2
        self.boxes = np.zeros((n - 1, n - 1), dtype=int)
        self.score_p1 = 0
        self.score_p2 = 0
        self.current_player = 1
        self.finished = False
        self.winner = 0

    def get_board_state(self):
        return self

    def GetState(self):
        return self.get_board_state()

    def Reset(self):
        self.reset_state()
        return self.get_board_state()

    def is_valid_move(self, orient, r, c):
        n = self.points
        if orient == "h":
            if not (0 <= r < n and 0 <= c < n - 1):
                return False, "坐标超出范围（水平边）"
            if self.horiz[r, c] != 0:
                return False, "该水平边已被画过"
        else:
            if not (0 <= r < n - 1 and 0 <= c < n):
                return False, "坐标超出范围（垂直边）"
            if self.vert[r, c] != 0:
                return False, "该垂直边已被画过"
        return True, ""

    def MakeMove(self, orient, r, c, player):
        if self.finished:
            return False, "游戏已结束，请重置。"

        if player != self.current_player:
            return False, "不是当前玩家的回合"

        n = self.points
        # validate and apply
        completed_any = 0

        check, msg = self.is_valid_move(orient, r, c)

        if check == True:
            if orient == "h":
                self.horiz[r, c] = player
                # check adjacent boxes: box above (r-1,c), box below (r,c)
                for br in [r - 1, r]:
                    bc = c
                    if 0 <= br < n - 1 and 0 <= bc < n - 1:
                        if self.is_box_completed(br, bc):
                            if self.boxes[br, bc] == 0:
                                self.boxes[br, bc] = player
                                completed_any += 1
            else:
                self.vert[r, c] = player
                # check adjacent boxes: box left (r,c-1), box right (r,c)
                for br, bc in [(r, c - 1), (r, c)]:
                    if 0 <= br < n - 1 and 0 <= bc < n - 1:
                        if self.is_box_completed(br, bc):
                            if self.boxes[br, bc] == 0:
                                self.boxes[br, bc] = player
                                completed_any += 1
        else:
            return False, msg

        # update scores
        if completed_any > 0:
            if player == 1:
                self.score_p1 += completed_any
            else:
                self.score_p2 += completed_any
            message = f"玩家{player}完成 {completed_any} 个方框，继续走"
            # player keeps the turn
        else:
            # switch player
            self.current_player = 3 - self.current_player
            message = "移动成功，换手"

        # check finished
        total_boxes = (n - 1) * (n - 1)
        owned = int(np.count_nonzero(self.boxes))
        if owned >= total_boxes:
            self.finished = True
            if self.score_p1 > self.score_p2:
                self.winner = 1
            elif self.score_p2 > self.score_p1:
                self.winner = 2
            else:
                self.winner = 0

        return True, message, self.get_board_state()

    def is_box_completed(self, br, bc):
        top = self.horiz[br, bc]
        bottom = self.horiz[br + 1, bc]
        left = self.vert[br, bc]
        right = self.vert[br, bc + 1]
        return top != 0 and bottom != 0 and left != 0 and right != 0

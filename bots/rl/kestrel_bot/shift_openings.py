"""Training layouts with one symmetrically relocated production pair."""
from random import Random
from decision_space.valley import VALLEY


def opening(seed):
    board = [row[:] for row in VALLEY]
    name = Random(seed + 1850000).choice(("valley", "shift_x", "shift_y"))
    if name != "valley":
        x, y, dx, dy = (2, 1, 3, 2) if name == "shift_x" else (1, 2, 2, 3)
        for owner in (1, 2):
            assert board[y][x] == f"b_{owner}" and board[dy][dx] == "p"
            board[y][x], board[dy][dx] = board[dy][dx], board[y][x]
            x, y, dx, dy = 14-x, 14-y, 14-dx, 14-dy
    return name, board


def rare_opening(seed):
    """Keep one third of the original perturbations without changing their direction."""
    if Random(seed + 3190000).randrange(3) == 0:
        return opening(seed)
    return "valley", [row[:] for row in VALLEY]

"""Training-only, rotationally symmetric partial water removal."""
from random import Random
from decision_space.valley import VALLEY

PAIRS = [(y, x) for y, row in enumerate(VALLEY) for x, tile in enumerate(row)
         if tile == "w" and (y, x) < (14-y, 14-x)]


def opening(seed):
    rng = Random(seed + 1700000)
    count = rng.choice((0, 2, 4))
    board = [row[:] for row in VALLEY]
    for y, x in rng.sample(PAIRS, count):
        assert board[14-y][14-x] == "w"
        board[y][x] = board[14-y][14-x] = "p"
    return ("valley" if not count else f"partial{count}"), board

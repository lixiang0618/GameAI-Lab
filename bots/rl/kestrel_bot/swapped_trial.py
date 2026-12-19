"""Swap initial ownership only. Keep the engine, action order and seed fixed."""
from .evaluate import BOARDS
from .seat_trial import run


def swap(board):
    return [[tile[:-1] + str(3 - int(tile[-1])) if tile.endswith(("_1", "_2"))
             else tile for tile in row] for row in board]


if __name__ == "__main__":
    for name in ("valley", "forward", "open"):
        original = BOARDS[name]
        flipped = swap(original)
        if original == flipped or swap(flipped) != original:
            raise ValueError(name)
        BOARDS[name] = flipped
    run(62001, prefix="swapped")

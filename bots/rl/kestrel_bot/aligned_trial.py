"""Frozen 180-degree observation alignment for the swapped seat control."""
from .evaluate import BOARDS
from .reflect_eval import undo_clockwise
from .seat_trial import run
from .swapped_trial import swap


def half_turn(state):
    return undo_clockwise(undo_clockwise(state))


if __name__ == "__main__":
    for name in ("valley", "forward", "open"):
        original = BOARDS[name]
        flipped = swap(original)
        if flipped != [row[::-1] for row in original[::-1]]:
            raise ValueError(name)
        BOARDS[name] = flipped
    run(62001, prefix="aligned", transform=half_turn)

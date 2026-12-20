"""Repeat self63801 on the same openings with only starting ownership swapped."""
from .evaluate import BOARDS
from .swapped_trial import swap
from .self63801_trial import run


if __name__ == "__main__":
    for name in ("valley", "forward", "open"):
        original = BOARDS[name]
        flipped = swap(original)
        if original == flipped or swap(flipped) != original:
            raise ValueError(name)
        BOARDS[name] = flipped
    run("flip63801")

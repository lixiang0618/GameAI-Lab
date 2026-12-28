"""Disjoint K vs K data feasibility pilot. One sample per outcome per game."""
from random import Random
from .terminal_labels import label
from .hq108901 import reseed, s, torch, ordered, json

import sys

EXPAND = "--expand" in sys.argv
FIRST = 2110001 if EXPAND else 2100601


def job(seed):
    reseed(seed)
    g, second = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: second}
    seen = {}
    while not g.game_over and g.turn_number <= 40:
        sample = label(g)
        if sample is not None:
            seen.setdefault(str(int(sample["win"])), sample)
        bots[g.current_player].take_turn()
    return seed, seen, g.end_reason if g.game_over else "cut"


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = s.train.OUT / ("labels110701" if EXPAND else "labels110601")
    root.mkdir(exist_ok=False)
    for seed, seen, reason in ordered(job, [(i,) for i in range(FIRST, FIRST+(4096 if EXPAND else 256))], FIRST):
        if seen:
            torch.save(seen, root/f"{seed}.pt")
        print(json.dumps([seed, list(seen), reason]), flush=True)
    print("LABELS_COMPLETE")

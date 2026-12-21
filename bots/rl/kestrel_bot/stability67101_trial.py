"""Repeat the frozen policy on identical engine seeds with independent action RNG."""
from itertools import product
import json

import torch

from .guard66801_trial import Guard
from .independent_trial import Independent
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .train import OUT


def run():
    torch.set_num_threads(1)
    path = "long65401/batch2048/step3569664.pt"
    net, _ = load(path)
    root = OUT / "test67101"
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")

    def play(seed, board, seat, opponent, replica):
        base = seed * 100 + boards.index(board) * 10 + replica
        actor = Guard(Independent(net, True, base))
        result = match(actor, opponent, seed, seat, 16384, board)
        return dict(result, board=board, checkpoint=path, snapshots=actor.snapshots,
                    hq_turns=actor.turns, replica=replica, base=base)

    jobs = product(range(66801, 66817), boards, (1, 2), ("B", "K"), (1, 2))
    for game in ordered(play, jobs, 67101):
        dest = root / "{board}-{seed}-{opponent}-{seat}-{replica}.json".format(**game)
        with dest.open("x") as out:
            json.dump(game, out, allow_nan=False)
        print(dest.name, game["result"], game["reason"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

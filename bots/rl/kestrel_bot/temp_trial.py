"""Frozen inference-only temperature comparison against a fixed opponent."""
from itertools import product
import json
import torch
from .independent_trial import Independent
from .duel import duel, load
from .eval_pool import ordered
from .train import OUT


class Cooler(Independent):
    def choose(self, dist):
        return torch.distributions.Categorical(logits=dist.logits / 0.8).sample().item()


def run(first=62701, paired=False):
    if paired and first != 63101:
        raise ValueError(first)
    torch.set_num_threads(1)
    root = OUT / ("paired63101" if paired else f"temp{first}")
    root.mkdir(exist_ok=False)
    paths = ["streams6492/batch2048/step3364864.pt", "mixed6492/batch2048/step3364864.pt" if first in (62901, 63001) else "control_v1/step3241984.pt"]
    left, right = [load(p)[0] for p in paths]
    boards = ("valley", "forward", "open")

    def match(board, seed, seat, temp):
        base = seed * 100 + boards.index(board) * 10 + seat * 2
        cls = Independent if temp == 1 else Cooler
        opponent = Cooler if first == 63101 and not paired else Independent
        g = duel(cls(left, True, base), opponent(right, True, base + 1),
                 seed, seat, 16384, board)
        return dict(g, board=board, checkpoints=paths, temp=temp, base=base, opponent_temp=0.8 if first == 63101 and not paired else 1.0)

    jobs = product(boards, range(first, first+8), (1, 2), (1.0, 0.8))
    for g in ordered(match, jobs, first):
        path = root / "{board}-{seed}-{seat}-{temp}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], flush=True)
    print("TEMP_COMPLETE")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, choices=(62701, 62801, 62901, 63001, 63101), default=62701)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    run(args.first, args.paired)

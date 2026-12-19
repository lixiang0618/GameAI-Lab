"""Check whether inference cooling changes HQ losses against K."""
from itertools import product
import json
import torch
from .temp_trial import Independent, Cooler
from .evaluate import match
from .duel import load
from .eval_pool import ordered
from .train import OUT


def run():
    torch.set_num_threads(1)
    root = OUT / "knight63201"
    root.mkdir(exist_ok=False)
    path = "streams6492/batch2048/step3364864.pt"
    policy, _ = load(path)
    boards = ("valley", "forward", "open")

    def play(board, seed, seat, temp):
        base = seed * 100 + boards.index(board) * 10 + seat * 2
        cls = Independent if temp == 1 else Cooler
        g = match(cls(policy, True, base), "K", seed, seat, 16384, board)
        return dict(g, board=board, checkpoint=path, temp=temp, base=base)

    jobs = product(boards, range(63201, 63209), (1, 2), (1.0, 0.8))
    for g in ordered(play, jobs, 63201):
        target = root / "{board}-{seed}-{seat}-{temp}.json".format(**g)
        with target.open("x") as out:
            json.dump(g, out)
        print(target.name, g["result"], g["reason"], flush=True)
    print("KNIGHT_COMPLETE")


if __name__ == "__main__":
    run()

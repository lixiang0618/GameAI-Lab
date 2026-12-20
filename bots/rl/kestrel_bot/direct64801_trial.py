"""Frozen round robin with both seats and independent policy RNG per model."""
from itertools import product
import json
import torch
from .duel import duel, load
from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run():
    torch.set_num_threads(1)
    paths = dict(control="extend64201/batch2048/step3487744.pt",
                 tether="tether64501/batch2048/step3487744.pt",
                 anchor="extend64201/batch2048/step3364864.pt")
    nets = {k: load(p)[0] for k, p in paths.items()}
    root = OUT / "direct64801"
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")
    pairs = (("tether", "anchor"), ("tether", "control"), ("control", "anchor"))

    def play(seed, board, seat, pair):
        base = seed*100 + boards.index(board)*10
        rngs = {k: base+(i+seed)%3 for i, k in enumerate(paths)}
        left, right = [HQTrace(Independent(nets[k], True, rngs[k])) for k in pair]
        g = duel(left, right, seed, seat, 16384, board)
        return dict(g, board=board, model=pair[0], ref=pair[1], paths=paths, rngs=rngs,
                    hq_turns=left.turns, other_hq=right.turns)

    jobs = product(range(64801, 64809), boards, (1, 2), pairs)
    for g in ordered(play, jobs, 64801):
        path = root / "{board}-{seed}-{seat}-{model}-{ref}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out, allow_nan=False)
        print(path.name, g["result"], g["moves"], flush=True)
    print("DIRECT_COMPLETE")


if __name__ == "__main__":
    run()

"""Cross-policy test with fixed ordering, fresh seeds and a longer diagnostic cap."""
import json
from itertools import product
import torch
from .canonical_trial import Canonical
from .duel import duel, load
from .eval_pool import ordered
from .train import OUT


def run(anchor=False):
    torch.set_num_threads(1)
    first = 62401 if anchor else 62301
    root = OUT / f"long{first}"
    root.mkdir(exist_ok=False)
    paths = [f"{arm}/batch2048/step3364864.pt" for arm in ("streams6492", "mixed6492")]
    if anchor:
        paths[1] = "control_v1/step3241984.pt"
    left, right = [load(p)[0] for p in paths]

    def match(board, seed, seat):
        g = duel(Canonical(left), Canonical(right), seed, seat, 16384, board)
        return dict(g, board=board, checkpoints=paths)

    jobs = product(("valley", "forward", "open"), range(first, first + 8), (1, 2))
    for g in ordered(match, jobs, first):
        path = root / "{board}-{seed}-{seat}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["moves"], flush=True)
    print("LONG_COMPLETE")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", action="store_true")
    run(parser.parse_args().anchor)

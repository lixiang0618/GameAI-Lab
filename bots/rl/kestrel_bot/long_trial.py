"""Cross-policy test with fixed ordering, fresh seeds and a longer diagnostic cap."""
import json
from itertools import product
import torch
from .canonical_trial import Canonical
from .duel import duel, load
from .eval_pool import ordered
from .train import OUT


def run():
    torch.set_num_threads(1)
    root = OUT / "long62301"
    root.mkdir(exist_ok=False)
    paths = [f"{arm}/batch2048/step3364864.pt" for arm in ("streams6492", "mixed6492")]
    left, right = [load(p)[0] for p in paths]

    def match(board, seed, seat):
        g = duel(Canonical(left), Canonical(right), seed, seat, 16384, board)
        return dict(g, board=board, checkpoints=paths)

    jobs = product(("valley", "forward", "open"), range(62301, 62309), (1, 2))
    for g in ordered(match, jobs, 62301):
        path = root / "{board}-{seed}-{seat}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["moves"], flush=True)
    print("LONG_COMPLETE")


if __name__ == "__main__":
    run()

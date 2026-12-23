"""Frozen cooling check against historical opponents on valley or open."""
from itertools import product
import json
import sys

first = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv)>1 else 71101
assert first in (71101,71201,71301)
board = "open" if first == 71301 else "valley"
opponents = ("old", "champion") if first == 71101 else ("old",)
seeds = range(first, first + 32 // len(opponents))
import torch
from .late70801_trial import LateSampler
from .independent_trial import Independent
from .duel import duel, load
from .eval_pool import ordered
from .train import OUT


def run():
    torch.set_num_threads(1)
    paths = dict(candidate="mixk70001/batch2048/step3569664.pt",
                 old="control_v1/step3241984.pt", champion="slow/step1815552.pt")
    nets = {k: load(v)[0] for k,v in paths.items()}
    root = OUT / f"test{first}"
    root.mkdir(exist_ok=False)

    def play(seed, seat, opponent, temperature):
        actor = LateSampler(nets["candidate"], True, seed*100)
        actor.temperature = temperature
        other = Independent(nets[opponent], True, seed*100+1)
        g = duel(actor, other, seed, seat, 16384, board)
        return dict(g, opponent=opponent, temperature=temperature, paths=paths,
                    board=board, digest=actor.digest.hexdigest(), steps=actor.steps)

    jobs = product(seeds, (1,2), opponents, (1.,0.85))
    for g in ordered(play, jobs, first):
        p = root / "{seed}-{seat}-{opponent}-{temperature}.json".format(**g)
        with p.open("x") as out:
            json.dump(g,out,allow_nan=False)
        print(p.name,g["result"],g["moves"],flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

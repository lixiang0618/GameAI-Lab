"""Paired normal openings for both pilots and their frozen source."""
from itertools import product
import json
import sys
import torch
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .independent_trial import Independent
from .train import OUT


def run(first):
    trial = {72901: 72801, 73001: 72801, 73201: 73101}[first]
    torch.set_num_threads(1)
    paths = {a: f"warn{trial}_{a}/step3610624.pt" for a in ("ordinary", "warning")}
    paths["mixk"] = "mixk70001/batch2048/step3569664.pt"
    nets = {k: load(v)[0] for k, v in paths.items()}
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def play(seed, board, seat, opponent, model):
        actor = Independent(nets[model], True, seed*100 + seat)
        game = match(actor, opponent, seed, seat, 8192, board)
        return dict(game, board=board, model=model, path=paths[model])

    jobs = product(range(first, first+8), ("valley", "open", "forward"), (1, 2), ("K", "B"), paths)
    for game in ordered(play, jobs, first):
        name = "{seed}-{board}-{seat}-{opponent}-{model}.json".format(**game)
        with (root/name).open("x") as f:
            json.dump(game, f, allow_nan=False)
        print(name, game["result"], game["decisions"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 72901)

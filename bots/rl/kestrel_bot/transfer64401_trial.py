"""Check transfer after extending PPO against a single historical opponent."""
from itertools import product
import json
import torch
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run():
    torch.set_num_threads(1)
    paths = {str(n): f"extend64201/batch2048/step{3323904+2048*n}.pt" for n in (20, 80)}
    nets = {name: load(p)[0] for name, p in paths.items()}
    root = OUT / "transfer64401"
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")
    opponents = ("AdvancedBot", "MasterBot", "K", "B")

    def play(seed, board, opponent, seat, model):
        base = seed*100 + boards.index(board)*10 + opponents.index(opponent)
        actor = HQTrace(Independent(nets[model], True, base))
        g = match(actor, opponent, seed, seat, 16384, board)
        return dict(g, board=board, model=model, checkpoint=paths[model], base=base,
                    hq_turns=actor.turns)

    jobs = product(range(64401, 64409), boards, ("K", "B"), (1, 2), paths)
    for g in ordered(play, jobs, 64401):
        path = root / "{board}-{seed}-{opponent}-{seat}-{model}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["reason"], flush=True)
    print("TRANSFER_COMPLETE")


if __name__ == "__main__":
    run()

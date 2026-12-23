"""Frozen paired development games against four scripts."""
from itertools import product
import json
import torch
from .conditional71701_trial import Conditional
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .train import OUT


def run():
    torch.set_num_threads(1)
    path = "mixk70001/batch2048/step3569664.pt"
    net, _ = load(path)
    root = OUT / "test71901"
    root.mkdir(exist_ok=False)

    def play(seed, seat, opponent, arm):
        actor = Conditional(net, True, seed * 100)
        actor.arm = arm
        g = match(actor, opponent, seed, seat, 16384, "valley")
        return dict(g, opponent=opponent, arm=arm, path=path, board="valley",
                    snapshot=actor.snapshot, temperature=actor.temperature,
                    digest=actor.digest.hexdigest())

    jobs = product(range(71901,71917), (1,2), ("B","K","MasterBot","AdvancedBot"),
                   ("base","conditional"))
    for g in ordered(play,jobs,71901):
        p = root / "{seed}-{seat}-{opponent}-{arm}.json".format(**g)
        with p.open("x") as out:
            json.dump(g,out,allow_nan=False)
        print(p.name,g["result"],g["decisions"],g["temperature"],flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

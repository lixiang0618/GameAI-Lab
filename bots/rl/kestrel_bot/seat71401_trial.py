"""Seat effects under identical weights with paired policy random streams."""
from itertools import product
import json
import torch
from .duel import load, duel
from .independent_trial import Independent
from .eval_pool import ordered
from .train import OUT


def run():
    torch.set_num_threads(1)
    paths = dict(mixk="mixk70001/batch2048/step3569664.pt", old="control_v1/step3241984.pt")
    nets = {k:load(v)[0] for k,v in paths.items()}
    root = OUT / "test71401"
    root.mkdir(exist_ok=False)

    def play(seed, board, model, seat):
        a,b = [Independent(nets[model], True, seed*100+i) for i in (0,1)]
        g = duel(a,b,seed,seat,16384,board)
        return dict(g, board=board, model=model, path=paths[model])

    jobs = product(range(71401,71417), ("valley","open"), ("mixk","old"), (1,2))
    for g in ordered(play,jobs,71401):
        path = root / "{seed}-{board}-{model}-{seat}.json".format(**g)
        with path.open("x") as out:
            json.dump(g,out,allow_nan=False)
        print(path.name,g["result"],g["moves"],flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

"""Development check against two historical anchors with identical inference."""
from itertools import product
import json
import sys
import torch
from .duel import duel, load
from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run():
    torch.set_num_threads(1)
    paired = "--paired" in sys.argv
    first = 63601 if paired else 63501
    root = OUT / f"history{first}"
    root.mkdir(exist_ok=False)
    paths = dict(streams="streams6492/batch2048/step3364864.pt",
                 champion="control_v1/step1815552.pt", old="control_v1/step3241984.pt")
    if paired:
        del paths["champion"]
        paths["mixed"] = "mixed6492/batch2048/step3364864.pt"
    nets = {name: load(p)[0] for name, p in paths.items()}
    boards = ("valley", "forward", "open")

    def play(board, seed, seat, label):
        model, ref = (label, "old") if paired else ("streams", label)
        base = seed * 100 + boards.index(board) * 10 + seat * 2
        actor = HQTrace(Independent(nets[model], True, base))
        other = HQTrace(Independent(nets[ref], True, base + 1))
        g = duel(actor, other, seed, seat, 16384, board)
        return dict(g, board=board, model=model, label=label, ref=ref, paths=paths, base=base,
                    hq_turns=actor.turns, other_hq=other.turns)

    jobs = product(boards, range(first, first+8), (1, 2),
                   ("streams", "mixed") if paired else ("champion", "old"))
    for g in ordered(play, jobs, first):
        path = root / "{board}-{seed}-{seat}-{label}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["moves"], flush=True)
    print("HISTORY_COMPLETE")


if __name__ == "__main__":
    run()

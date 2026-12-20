"""Development check against two historical anchors with identical inference."""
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
    root = OUT / "history63501"
    root.mkdir(exist_ok=False)
    paths = dict(streams="streams6492/batch2048/step3364864.pt",
                 champion="control_v1/step1815552.pt", old="control_v1/step3241984.pt")
    nets = {name: load(p)[0] for name, p in paths.items()}
    boards = ("valley", "forward", "open")

    def play(board, seed, seat, ref):
        base = seed * 100 + boards.index(board) * 10 + seat * 2
        actor = HQTrace(Independent(nets["streams"], True, base))
        other = HQTrace(Independent(nets[ref], True, base + 1))
        g = duel(actor, other, seed, seat, 16384, board)
        return dict(g, board=board, ref=ref, paths=paths, base=base,
                    hq_turns=actor.turns, other_hq=other.turns)

    jobs = product(boards, range(63501, 63509), (1, 2), ("champion", "old"))
    for g in ordered(play, jobs, 63501):
        path = root / "{board}-{seed}-{seat}-{ref}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["moves"], flush=True)
    print("HISTORY_COMPLETE")


if __name__ == "__main__":
    run()

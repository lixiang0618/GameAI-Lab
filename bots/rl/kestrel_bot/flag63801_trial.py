"""Frozen input ablation: hide seat from policy, preserve engine and economy."""
from itertools import product
import json
import torch
from .duel import duel, load
from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run(folder="flag63801"):
    torch.set_num_threads(1)
    root = OUT / folder
    root.mkdir(exist_ok=False)
    paths = ["streams6492/batch2048/step3364864.pt", "control_v1/step3241984.pt"]
    nets = [load(p)[0] for p in paths]
    boards = ("valley", "forward", "open")

    def play(board, seed, seat, replicate):
        base = seed * 100 + boards.index(board) * 10
        def neutral(states):
            masked = []
            for board, info, edges in states:
                assert info.shape == (6,) and info[-1].item() in (0., 1.)
                info = info.clone()
                info[-1] = 0.5
                masked.append((board, info, edges))
            return nets[replicate-1](masked)
        left = right = neutral
        actor = HQTrace(Independent(left, True, base))
        other = HQTrace(Independent(right, True, base + 1))
        g = duel(actor, other, seed, seat, 16384, board)
        return dict(g, experiment=folder, board=board, replicate=replicate, paths=paths, checkpoint=paths[replicate-1], base=base,
                    hq_turns=actor.turns, other_hq=other.turns)

    jobs = product(boards, range(63801, 63809), (1, 2), (1, 2))
    for g in ordered(play, jobs, 63801):
        path = root / "{board}-{seed}-{seat}-{replicate}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["moves"], flush=True)
    print("FLAG_COMPLETE")


if __name__ == "__main__":
    run()

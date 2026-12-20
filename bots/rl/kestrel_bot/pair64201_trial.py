"""Evaluate four frozen budgets against a common historical policy."""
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
    budgets = (20, 80, 40, 60)
    paths = {str(n): f"extend64201/batch2048/step{3323904+2048*n}.pt" for n in budgets}
    paths["old"] = "control_v1/step3241984.pt"
    nets = {name: load(p)[0] for name, p in paths.items()}
    for n in budgets:
        path = OUT / paths[str(n)]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        snap = torch.load(path.parent / "league" / path.name, map_location="cpu", weights_only=True)
        assert ck["optimizer_updates"] == n and ck["steps"] == 3323904 + n*2048
        assert ck["optimizer"]["state"] and ck["model"].keys() == snap["model"].keys()
        assert all(torch.equal(t, snap["model"][k]) for k, t in ck["model"].items())
    print("CHECKPOINTS_VERIFIED")
    root = OUT / "pair64201"
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")

    def play(board, seed, seat, model):
        base = seed * 100 + boards.index(board) * 10
        actor = HQTrace(Independent(nets[model], True, base))
        other = HQTrace(Independent(nets["old"], True, base + 1))
        g = duel(actor, other, seed, seat, 16384, board)
        return dict(g, board=board, model=model, ref="old", paths=paths, base=base,
                    hq_turns=actor.turns, other_hq=other.turns)

    jobs = product(boards, range(64201, 64209), (1, 2), map(str, budgets))
    for g in ordered(play, jobs, 64201):
        path = root / "{board}-{seed}-{seat}-{model}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["moves"], flush=True)
    print("PAIR_COMPLETE")


if __name__ == "__main__":
    run()

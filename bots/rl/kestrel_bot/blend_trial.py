"""Development-only paired comparison of probability averaging against both parents."""
from itertools import product
import json
import torch
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run():
    torch.set_num_threads(1)
    root = OUT / "blend63401"
    root.mkdir(exist_ok=False)
    paths = [f"{name}6492/batch2048/step3364864.pt" for name in ("streams", "mixed")]
    left, right = [load(p)[0] for p in paths]

    def average(states):
        a, v = left(states)
        b, w = right(states)
        return torch.distributions.Categorical(probs=(a.probs + b.probs) / 2), (v + w) / 2

    boards = ("valley", "forward", "open")
    policies = dict(streams=left, mixed=right, blend=average)

    def play(board, seed, seat, name):
        base = seed * 100 + boards.index(board) * 10 + seat * 2
        actor = HQTrace(Independent(policies[name], True, base))
        g = match(actor, "K", seed, seat, 16384, board)
        return dict(g, board=board, model=name, paths=paths, base=base, hq_turns=actor.turns)

    jobs = product(boards, range(63401, 63409), (1, 2), policies)
    for g in ordered(play, jobs, 63401):
        path = root / "{board}-{seed}-{seat}-{model}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["reason"], flush=True)
    print("BLEND_COMPLETE")


if __name__ == "__main__":
    run()

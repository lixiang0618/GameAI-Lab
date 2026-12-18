"""Integration check for CPU eval sharding, run on the experiment host."""
from time import perf_counter
import os
import torch
from .duel import load, duel
from .eval_pool import ordered
from .evaluate import match
from .hq_trace import HQTrace
from .reflect_eval import Reflected


def main():
    torch.set_num_threads(1)
    net, _ = load("defense6412/control_v1/step3323904.pt")
    old, _ = load("control_v1/step3241984.pt")

    def game(i):
        seat = 1 + i % 2
        seed = 68001 + i//2
        if i < 4:
            return duel(net, old, seed, seat, 256, "valley")
        observer = HQTrace(net if i < 6 else Reflected(net))
        report = match(observer, "K" if i < 6 else "B", seed, seat, 256,
                       "valley" if i < 6 else "mirror")
        report.pop("seconds")
        return report, observer.turns

    results = []
    for workers in (1, 4):
        os.environ["KESTREL_EVAL_WORKERS"] = str(workers)
        start = perf_counter()
        results.append(list(ordered(game, [(i,) for i in range(8)], 68001)))
        print(workers, perf_counter()-start, flush=True)
    if results[0] != results[1]:
        raise ValueError("Mismatched evaluation")
    print("VERIFIED", len(results[0]))


if __name__ == "__main__":
    main()

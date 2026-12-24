"""Two disjoint frozen valley checks using the standard raw policy and gate."""
from itertools import product
import hashlib
import json
import torch
from .duel import load
from .eval_pool import ordered
from .evaluate import match, gate_passed
from .train import OUT

PATH = "mixk70001/batch2048/step3569664.pt"
PIN = "e8960720a4f19d4ee17fb6a34c07224127792e2ad8d8282e47a4ee2c85ee287c"
NAMES = ("AdvancedBot", "MasterBot", "K", "B")


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, steps = load(PATH)
    assert steps == 3569664
    root = OUT/"test73601"
    root.mkdir(exist_ok=False)

    def play(name, seed, seat):
        return match(net, name, seed, seat, 4096, "valley")

    for first in (73601, 73701):
        rows = []
        jobs = product(NAMES, range(first,first+10), (1,2))
        for row in ordered(play, jobs, first):
            rows.append(row)
            name = "{seed}-{opponent}-{seat}.json".format(**row)
            with (root/name).open("x") as f:
                json.dump(row, f, allow_nan=False)
            print(name, row["result"], row["decisions"], flush=True)
        print("GATE", first, gate_passed(rows, first), flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

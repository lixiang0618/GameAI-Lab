"""Development-only raw policy trajectories, distinct from both gate batches."""
import hashlib
from itertools import product
import json
import torch
from .mixk73601 import PATH, PIN, NAMES
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .train import OUT


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    root = OUT/"test73801"
    root.mkdir(exist_ok=False)

    def play(name, seed, seat):
        return match(net, name, seed, seat, 16384, "valley")

    jobs = product(NAMES, range(73801,73817), (1,2))
    for row in ordered(play, jobs, 73801):
        name = "{seed}-{opponent}-{seat}.json".format(**row)
        with (root/name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, row["result"], row["decisions"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

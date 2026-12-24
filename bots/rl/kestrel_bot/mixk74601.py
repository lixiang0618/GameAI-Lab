"""Paired raw policy and late Top-p duels versus a frozen historical opponent."""
from itertools import product
import hashlib
import json
import torch
from .duel import duel, load
from .eval_pool import ordered
from .mixk73601 import PATH, PIN
from .mixk73901 import Switch
from .mixk74401 import Nucleus
from .train import OUT

REF = "control_v1/step3241984.pt"


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    old, steps = load(REF)
    assert steps == 3241984 and net.count_power == 0
    root = OUT/"test74601"
    root.mkdir(exist_ok=False)

    def pair(seed, board, seat):
        def game(actor):
            return duel(actor, old, seed, seat, 16384, board)
        a = game(net)
        b = game(Switch(net, Nucleus(net)))
        def prefix(row):
            return [p for p in row["trace"] if p["moves"][seat-1] <= 2048]
        assert prefix(a) == prefix(b)
        if a["moves"][seat-1] <= 2048:
            assert a == b
        return dict(board=board, seed=seed, seat=seat, path=PATH, reference=REF,
                    base=a, nucleus=b, switch=2048, top_p=.9)

    jobs = product(range(74601,74609), ("valley","forward","open"), (1,2))
    for row in ordered(pair, jobs, 74601):
        name = "{seed}-{board}-{seat}.json".format(**row)
        with (root/name).open("x") as out:
            json.dump(row,out,allow_nan=False)
        print(name, row["base"]["result"], row["nucleus"]["result"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

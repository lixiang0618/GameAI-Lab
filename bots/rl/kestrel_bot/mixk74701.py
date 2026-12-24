"""Paired raw policy and late Top-p duels versus a frozen historical opponent."""
from itertools import product
import hashlib
import sys
import json
import torch
from .duel import duel, load
from .eval_pool import ordered
from .mixk73601 import PATH, PIN
from .train import position_stats
from .mixk74401 import Nucleus
from .train import OUT

REF = "control_v1/step3241984.pt"


class Ahead:
    """Decide once after a fixed number of actions based on current unit counts."""
    def __init__(self, net, switch=2048):
        self.switch = switch
        self.net = net
        self.late = Nucleus(net)
        self.steps = 0
        self.snapshot = None
        self.active = False

    def act(self, game):
        if self.steps == self.switch:
            self.snapshot = position_stats(game, game.current_player)
            own, enemy = self.snapshot["units"]
            self.active = own >= 2 * max(enemy, 1)
        self.steps += 1
        return (self.late if self.active else self.net).act(game)


def run(first=74701):
    threshold = {74701:.9, 75801:.8}[first]
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    old, steps = load(REF)
    assert steps == 3241984 and net.count_power == 0
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def pair(seed, board, seat):
        def game(actor):
            return duel(actor, old, seed, seat, 16384, board)
        a = game(net)
        actor = Ahead(net)
        actor.late.threshold = threshold
        b = game(actor)
        def prefix(row):
            return [p for p in row["trace"] if p["moves"][seat-1] <= 2048]
        assert prefix(a) == prefix(b)
        assert (actor.snapshot is not None) == (a["moves"][seat-1] > 2048)
        if not actor.active:
            assert a == b
        return dict(board=board, seed=seed, seat=seat, path=PATH, reference=REF,
                    base=a, nucleus=b, active=actor.active, snapshot=actor.snapshot, switch=2048, top_p=threshold)

    jobs = product(range(first,first+8), ("valley","forward","open"), (1,2))
    for row in ordered(pair, jobs, first):
        name = "{seed}-{board}-{seat}.json".format(**row)
        with (root/name).open("x") as out:
            json.dump(row,out,allow_nan=False)
        print(name, row["base"]["result"], row["nucleus"]["result"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 74701)

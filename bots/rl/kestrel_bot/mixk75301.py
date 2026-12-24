"""Narrow the pre-invasion interval on one archived development trajectory."""
from itertools import product
import hashlib
import json
import torch
from .mixk75201 import Branch, PATH, PIN, load, match, ordered, OUT
from . import TERRAIN, KINDS


class Trace(Branch):
    def __init__(self, *args):
        super().__init__(*args)
        self.trace = []

    def act(self, game):
        t = game.turn_number
        decision = super().act(game)
        if 1024 < self.steps <= 1275:
            (board, _, edges), slot, _, _ = decision
            h = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).nonzero().tolist()
            (y,x), = h
            def near(sign):
                cells = (board[20]*sign > 0).nonzero().tolist()
                return min((abs(i-y)+abs(j-x) for i,j in cells), default=99)
            kind, _, _, dst = edges[slot].tolist()
            self.trace.append([self.steps-1, t, near(1), near(-1), KINDS[kind], dst])
        return decision


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    root = OUT/"test75301"
    root.mkdir(exist_ok=False)
    old = json.loads((OUT/"test74801/73811-K-1.json").read_text())

    def job(seed, step):
        actor = Trace(net, step, seed, False)
        g = match(actor, "K", 73811, 1, 8192, "valley")
        assert actor.entry and actor.trace[step-1024][0] == step
        prefix = lambda r: [p for p in r["potential_samples"] if p["step"]<=step]
        assert json.loads(json.dumps(prefix(g))) == prefix(old)
        return dict(g, branch=step, sample_seed=seed, trace=actor.trace,
                    entry=actor.entry, invasion=actor.invasion)

    jobs = product(range(75301,75317), (1024,1056,1088,1120,1152))
    for row in ordered(job, jobs, 75301):
        name = "{sample_seed}-{branch}.json".format(**row)
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,row["invasion"],row["result"],flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()

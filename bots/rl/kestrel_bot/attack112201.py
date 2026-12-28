"""Engine-sampled attack outcomes on cloned late-game positions only."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import random
import numpy as np
import torch
from . import encode, play
from .pairs111801 import s, reseed, ordered


def job(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, random.Random(seed+2), "K"), 2: enemy}
    rows = []
    base = type(g).apply_action

    def record(self, kind, action):
        if self is not g or kind != "attack":
            return base(self, kind, action)
        p = g.current_player
        own = sum(u.player == p for u in g.units)
        foes = len(g.units)-own
        if min(own, foes) <= 2 and g.turn_number >= 5:
            (b, _, edges), acts = encode(g)
            for i, edge in enumerate(acts):
                if edge.kind != "attack":
                    continue
                py, rng = random.getstate(), np.random.get_state()
                c = deepcopy(g)
                play(c, edge)
                random.setstate(py)
                np.random.set_state(rng)
                killed = c.get_unit_at_position(*edge.dst) is None
                lost = c.get_unit_at_position(*edge.src) is None
                outcome = "ongoing"
                if c.game_over:
                    assert c.end_reason == "elimination"
                    outcome = "win" if c.winner == p else "loss"
                    assert (foes == 1 and killed) if outcome == "win" else (own == 1 and lost)
                src, dst = edges[i, 2:].tolist()
                def local(cell):
                    v = b.flatten(1)[:, cell]
                    return [int(v[:9].argmax()), int(v[9]), round(float(v[10]), 5),
                            round(float(v[21])*20), int(v[12:20].argmax())]
                rows.append([g.turn_number, p, own, foes, local(src), local(dst),
                             killed, lost, outcome])
        return base(self, kind, action)

    from unittest.mock import patch
    with patch.object(type(g), "apply_action", record):
        while not g.game_over and g.turn_number <= 40:
            bots[g.current_player].take_turn()
    return seed, rows


def run():
    torch.set_num_threads(1)
    stats = Counter()
    features = [defaultdict(Counter) for _ in range(4)]
    first = 2440001
    for seed, rows in ordered(job, [(i,) for i in range(first, first+128)], first):
        print(json.dumps([seed, rows]), flush=True)
        for _, _, own, foes, a, b, kill, lost, y in rows:
            stats[y, kill, lost] += 1
            for groups, key in zip(features, (a[:4], a, a+b, a+b+[own, foes])):
                groups[tuple(key)][y == "win"] += 1
    print("STATS", stats)
    for groups in features:
        print("conflicting keys, unavoidable binary errors",
              sum(len(c)>1 for c in groups.values()), sum(min(c[0], c[1]) for c in groups.values()))
    print("COMPLETE")


if __name__ == "__main__":
    run()

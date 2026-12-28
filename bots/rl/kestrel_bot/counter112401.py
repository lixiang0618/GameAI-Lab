"""Replay D417 last-unit alternatives. Alter only HP on disposable clones."""
import json
import random
from collections import Counter
from copy import deepcopy
import numpy as np
import torch
from .risk112301 import job, ordered, s, play


def replay(seed, expected):
    pairs = []

    def observe(g, edge):
        hp = g.get_unit_at_position(*edge.src).health
        py, rng = random.getstate(), np.random.get_state()
        outcomes = []
        for value in (hp, 1, 2, 3, 4, 5, 6):
            assert value <= hp
            c = deepcopy(g)
            c.get_unit_at_position(*edge.src).health = value
            try:
                play(c, edge)
            finally:
                random.setstate(py)
                np.random.set_state(rng)
            dead = c.get_unit_at_position(*edge.src) is None
            killed = c.get_unit_at_position(*edge.dst) is None
            assert dead == c.game_over
            if dead:
                assert not killed and c.winner == 3-g.current_player and c.end_reason == "elimination"
            outcomes.append("loss" if dead else "kill" if killed else "alive")
        assert outcomes[0] != "loss"
        pairs.append([hp, outcomes])

    _, rows = job(seed, observe)
    assert expected == rows
    return seed, pairs


def run():
    torch.set_num_threads(1)
    games = [json.loads(l) for l in (s.train.OUT/"risk112301.log").read_text().splitlines()
             if l.startswith("[2")]
    selected = [(seed, rows) for seed, rows in games if any(r[2] == 1 for r in rows)]
    results = []
    for seed, pairs in ordered(replay, selected, selected[0][0]):
        print(json.dumps([seed, pairs]))
        results.extend(out for _, out in pairs)
    assert len(results) == 56
    print("games", len(selected))
    for i, col in enumerate(zip(*results)):
        print(i, Counter(col))
    print("transitions", Counter((o[0], o[1]) for o in results))
    print("COMPLETE")


if __name__ == "__main__":
    run()

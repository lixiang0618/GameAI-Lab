"""Replay the first five complete rounds and reconcile both gold accounts."""
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def replay(row):
    seed, seat = row["seed"], row["seat"]
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    start = [g.player_gold[k] for k in (1, 2)]
    income, spend, buys = [0, 0], [0, 0], []
    while g.turn_number < 5:
        t, p = g.turn_number, g.current_player
        before = [g.player_gold[k] for k in (1, 2)]
        (_, _, edges), i, _, _ = (policy if seat == p else ref).act(g)
        for j in range(2):
            delta = g.player_gold[j+1] - before[j]
            if delta < 0:
                assert j+1 == p and KINDS[int(edges[i, 0])] == "create_unit"
                spend[j] -= delta
                buys.append([t, int(p != seat), -delta])
            elif delta:
                assert delta == 350 and g.current_player == j+1 != p
                income[j] += delta
    assert g.current_player == 1 and income == [1750, 1750]
    assert buys == [[t, s, cost] for t, s, kind, _, cost in row["trace"]
                    if t < 5 and kind == "buy"]
    end = [g.player_gold[k] for k in (1, 2)]
    for j in range(2):
        assert start[j]+income[j]-spend[j] == end[j]
    return [seed, seat, start, income, spend, end]


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    ref = load(ROOT+"step3241984.pt")[0]
    rows = [json.loads(l) for l in (train.OUT/"opening113401.log").read_text().splitlines()
            if l.startswith("{")]
    assert len(rows) == 32
    for result in ordered(replay, [(r,) for r in rows], 113501):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

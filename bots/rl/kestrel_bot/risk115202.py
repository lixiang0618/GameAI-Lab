"""Replay fixed complete rounds before inspecting eventual leader labels."""
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def replay(seed, seat):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    buys, deaths, trace = [0,0], [0,0], []
    attacks = [0,0]
    counters = [0,0]
    while not g.game_over and g.turn_number < 10:
        p, t = g.current_player, g.turn_number
        before = [sum(u.player == k for u in g.units) for k in (1,2)]
        (_, _, edges), i, _, _ = (policy if p == seat else ref).act(g)
        kind = KINDS[int(edges[i,0])]
        if kind == "attack":
            attacks[p-1] += 1
        if kind == "create_unit":
            buys[p-1] += 1
        for j in (0,1):
            n = sum(u.player == j+1 for u in g.units)
            if before[j] > n:
                assert kind == "attack"
                deaths[j] += before[j]-n
                if j+1 == p:
                    counters[j] += before[j]-n
            assert n == buys[j]-deaths[j]
        if p != g.current_player and not g.game_over:
            hp = [sum(u.health for u in g.units if u.player == k) for k in (1,2)]
            trace.append([t+1, p, buys.copy(), deaths.copy(), hp, counters.copy()])
    return dict(seed=seed, seat=seat, trace=trace, attacks=attacks, over=g.game_over)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    ref = load(ROOT+"step3241984.pt")[0]
    jobs = [(s,p) for a in (114301,114401) for s in range(a,a+32) for p in (1,2)]
    for result in ordered(replay, jobs, 115202):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

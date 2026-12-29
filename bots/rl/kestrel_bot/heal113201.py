"""Frozen paired evaluation. Count each exposed cleric once per own turn."""
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def game(seed, seat):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    moves, trace = [0, 0], []
    while not g.game_over and max(moves) < 8192:
        p, t = g.current_player, g.turn_number
        net = policy if p == seat else reference
        if t >= 80:
            net.act(g)
            moves[p-1] += 1
            continue
        units = [u for u in g.units if u.player == p]
        clerics = [u for u in units if u.type == "C"]
        injured = sum(u.health < u.max_health for u in units)
        offered, used = set(), set()
        actions = gain = 0
        while not g.game_over and g.current_player == p and moves[p-1] < 8192:
            ids = {(u.y*15+u.x if p == 1 else 224-u.y*15-u.x): id(u)
                   for u in g.units if u.player == p and u.type == "C"}
            before = sum(u.health for u in g.units if u.player == p)
            (_, _, edges), i, _, _ = net.act(g)
            moves[p-1] += 1
            for cell in edges[edges[:, 0] == KINDS.index("heal"), 2].tolist():
                offered.add(ids[cell])
            if KINDS[int(edges[i, 0])] == "heal":
                used.add(ids[int(edges[i, 2])])
                actions += 1
                gain += sum(u.health for u in g.units if u.player == p)-before
        assert used <= offered and gain >= 0
        trace.append([t, int(p != seat), len(units), injured, len(clerics),
                      len(offered), len(used), actions, gain])
    return dict(seed=seed, seat=seat, trace=trace, moves=moves,
                result=train.outcome(g, seat), reason=g.end_reason)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    reference = load(ROOT+"step3241984.pt")[0]
    jobs = [(seed, seat) for seed in range(113201, 113217) for seat in (1, 2)]
    for row in ordered(game, jobs, 113201):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

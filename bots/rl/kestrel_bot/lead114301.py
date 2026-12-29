"""Prospective lead cohort. No outcome-dependent trigger or action overrides."""
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def qualifies(n, enemy):
    return n >= enemy + 10 and n >= 2 * enemy and enemy > 0


def game(seed, seat):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    moves, trace, leader = [0, 0], [], None
    while not g.game_over and max(moves) < 8192:
        p, t = g.current_player, g.turn_number
        net = policy if p == seat else reference
        units = [u for u in g.units if u.player == p]
        n, enemy = len(units), len(g.units)-len(units)
        if leader is None and qualifies(n, enemy):
            leader = p
        observe = leader is not None and len(trace) < 20
        used, offered, buys = set(), set(), 0
        initial = {id(u) for u in units}
        hp = sum(u.health for u in units)
        enemy_hp = sum(u.health for u in g.units if u.player != p)
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            if observe:
                ids = {(u.y*15+u.x if p == 1 else 224-u.y*15-u.x): id(u)
                       for u in g.units if u.player == p}
            (_, _, edges), i, _, _ = net.act(g)
            moves[p-1] += 1
            if observe:
                offered.update(ids[c] for c in edges[edges[:, 0] == KINDS.index("attack"), 2].tolist())
                kind = KINDS[int(edges[i, 0])]
                buys += int(kind == "create_unit")
                if kind == "attack":
                    used.add(ids[int(edges[i, 2])])
        if observe:
            assert used <= offered <= initial
            trace.append(dict(t=t, p=p, n=n, enemy=enemy, hp=hp, enemy_hp=enemy_hp,
                              offered=len(offered), used=len(used), buys=buys,
                              complete=g.current_player != p and not g.game_over))
    return dict(seed=seed, seat=seat, trace=trace, moves=moves, leader=leader,
                result=train.outcome(g, seat), reason=g.end_reason, end=g.turn_number)


def run(first):
    global policy, reference
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    reference = load(ROOT+"step3241984.pt")[0]
    jobs = [(seed, seat) for seed in range(first, first+32) for seat in (1, 2)]
    for row in ordered(game, jobs, first):
        print(json.dumps(row), flush=True)
    print("COMPLETE")


if __name__ == "__main__":
    run(114301)

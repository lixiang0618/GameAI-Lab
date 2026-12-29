"""Frozen paired evaluation. Audit opening costs and first combat."""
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
        if t >= 20:
            net.act(g)
            moves[p-1] += 1
            continue
        gold = g.player_gold[p]
        before = {id(u): u for u in g.units}
        hp = [sum(u.health for u in before.values() if u.player == k) for k in (seat, 3-seat)]
        (_, _, edges), i, _, _ = net.act(g)
        moves[p-1] += 1
        kind = KINDS[int(edges[i, 0])]
        after = {id(u): u for u in g.units}
        if kind == "create_unit":
            new, = after.keys() - before.keys()
            cost = gold - g.player_gold[p]
            assert cost > 0 and after[new].player == p
            trace.append([t, int(p != seat), "buy", after[new].type, cost])
        elif kind == "attack":
            losses = [hp[j]-sum(u.health for u in g.units if u.player == k)
                      for j, k in enumerate((seat, 3-seat))]
            dead = [[int(before[idx].player != seat), before[idx].type]
                    for idx in before.keys() - after.keys()]
            trace.append([t, int(p != seat), "attack", losses, dead])
        else:
            assert before.keys() == after.keys()
    return dict(seed=seed, seat=seat, trace=trace, moves=moves,
                result=train.outcome(g, seat), reason=g.end_reason)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    reference = load(ROOT+"step3241984.pt")[0]
    jobs = [(seed, seat) for seed in range(113401, 113417) for seat in (1, 2)]
    for row in ordered(game, jobs, 113401):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

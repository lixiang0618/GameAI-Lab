"""Frozen paired matches, measuring material once per full round."""
import json
import torch
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def game(seed, seat):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    trace, moves = [], [0, 0]
    while not g.game_over and max(moves) < 8192:
        p = g.current_player
        if p == 1 and (not trace or trace[-1]["rounds"] != g.turn_number):
            trace.append(train.position_stats(g, seat))
        (policy if p == seat else reference).act(g)
        moves[p-1] += 1
    return dict(seed=seed, seat=seat, trace=trace, moves=moves,
                result=train.outcome(g, seat), reason=g.end_reason, final=train.position_stats(g, seat))


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    reference = load(ROOT+"step3241984.pt")[0]
    jobs = [(seed, seat) for seed in range(113001, 113017) for seat in (1, 2)]
    for row in ordered(game, jobs, 113001):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

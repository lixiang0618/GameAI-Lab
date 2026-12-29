"""Read-only replay of censored games, counting actions per unit per turn."""
from collections import Counter
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def replay(row):
    seed, seat = row["seed"], row["seat"]
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    moves, trace = [0, 0], []
    while not g.game_over and max(moves) < 8192:
        t, p = g.turn_number, g.current_player
        units = [u for u in g.units if u.player == p]
        hp = sum(u.health for u in units)
        actions, counts = Counter(), Counter()
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            ids = {(u.y*15+u.x if p == 1 else 224-u.y*15-u.x): id(u)
                   for u in g.units if u.player == p}
            (_, _, edges), i, _, _ = (policy if p == seat else ref).act(g)
            moves[p-1] += 1
            kind = KINDS[int(edges[i, 0])]
            counts[kind] += 1
            if kind not in ("create_unit", "end_turn"):
                actions[ids[int(edges[i, 2])]] += 1
        trace.append([t, p, len(units), hp, counts, Counter(actions.values())])
    assert moves == row["moves"] and train.outcome(g, seat) == "open"
    return dict(seed=seed, moves=moves, trace=trace)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    ref = load(ROOT+"step3241984.pt")[0]
    rows = [json.loads(l) for l in (train.OUT/"opening113401.log").read_text().splitlines()
            if l.startswith("{")]
    jobs = [(r,) for r in rows if r["result"] == "open"]
    assert len(jobs) == 3
    for result in ordered(replay, jobs, 113601):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

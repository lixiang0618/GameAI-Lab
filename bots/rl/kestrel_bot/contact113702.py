"""Read-only replay of censored games, tracking exposed and used attacks."""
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
    baseline = previous[seed]
    end = sum(x[1] == 2 and x[4].get("end_turn", 0) for x in baseline)
    moves, trace = [0, 0], []
    while not g.game_over and max(moves) < 8192:
        t, p = g.turn_number, g.current_player
        units = [u for u in g.units if u.player == p]
        hp = sum(u.health for u in units)
        counts = Counter()
        moved, offered, used, after, fired = set(), set(), set(), set(), set()
        initial = {id(u) for u in units}
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            ids = {(u.y*15+u.x if p == 1 else 224-u.y*15-u.x): id(u)
                   for u in g.units if u.player == p}
            (_, _, edges), i, _, _ = (policy if p == seat else ref).act(g)
            moves[p-1] += 1
            kind = KINDS[int(edges[i, 0])]
            counts[kind] += 1
            if end-20 <= t < end:
                legal = {ids[c] for c in edges[edges[:, 0] == KINDS.index("attack"), 2].tolist()}
                offered.update(legal)
                after.update(legal & moved)
                if kind == "move":
                    moved.add(ids[int(edges[i, 2])])
                if kind == "attack":
                    uid = ids[int(edges[i, 2])]
                    assert uid in legal
                    used.add(uid)
                    if uid in moved:
                        fired.add(uid)
        assert [t, p, len(units), hp, dict(counts)] == baseline[2*t+p-1][:5]
        if end-20 <= t < end:
            assert fired <= after <= offered <= initial and used <= offered
            trace.append([t, p, len(units), len(offered), len(used), len(moved),
                          len(after), len(fired), counts['attack']])
    assert len(trace) == 40
    assert moves == row["moves"] and train.outcome(g, seat) == "open"
    return dict(seed=seed, moves=moves, trace=trace)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    ref = load(ROOT+"step3241984.pt")[0]
    rows = [json.loads(l) for l in (train.OUT/"opening113401.log").read_text().splitlines()
            if l.startswith("{")]
    previous = {r["seed"]: r["trace"] for r in map(json.loads, (
        l for l in (train.OUT/"tempo113601.log").read_text().splitlines() if l.startswith("{")))}
    jobs = [(r,) for r in rows if r["result"] == "open"]
    assert len(jobs) == 3
    for result in ordered(replay, jobs, 113702):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

"""Last outward crossing between successive warrior snapshots, frozen actions."""
from collections import Counter
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def state(g, side, labels):
    enemy = {(e.x, e.y) for e in g.units if e.player != side}
    warriors = {}
    for u in g.units:
        if u.player == side and u.type == "W":
            if id(u) not in labels:
                continue  # new recruits enter the registry at their first own turn
            uid = labels[id(u)][0]
            dist = min(abs(u.x-x)+abs(u.y-y) for x, y in enemy)
            warriors[uid] = (u.x, u.y, dist, u.health)
    return warriors, enemy


def replay(row):
    seed, seat = row["seed"], row["seat"]
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    baseline = previous[seed]
    end = sum(x[1] == 2 and x[4].get("end_turn", 0) for x in baseline)
    side = row["moves"].index(8192)+1
    labels, start, exits = {}, {}, {}
    active = False
    moves, trace = [0, 0], []
    while not g.game_over and max(moves) < 8192:
        t, p = g.turn_number, g.current_player
        units = [u for u in g.units if u.player == p]
        hp = sum(u.health for u in units)
        counts = Counter()
        if end-20 <= t < end:
            for u in units:
                labels.setdefault(id(u), (len(labels), u))
            if p == side:
                now, enemy = state(g, side, labels)
                if active:
                    trace.extend([t, uid, exits[uid]] for uid in start.keys() & now.keys()
                                 if start[uid][2] <= 4 < now[uid][2])
                active = t < end-1
                start, exits = now, {}
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            if active:
                before, old = state(g, side, labels)
            (_, _, edges), i, _, _ = (policy if p == seat else ref).act(g)
            moves[p-1] += 1
            kind = KINDS[int(edges[i, 0])]
            counts[kind] += 1
            if active:
                after, new = state(g, side, labels)
                for uid in before.keys() & after.keys():
                    x, y, dist, hp0 = before[uid]
                    if dist <= 4 < after[uid][2]:
                        if kind == "move":
                            assert (old == new) == (p == side)
                            why = "self" if p == side else "enemy_move"
                        else:
                            assert kind == "attack" and new < old
                            why = "kill" if p == side else "counter"
                        exits[uid] = [why, dist, after[uid][2], hp0, moves[p-1]]
        assert [t, p, len(units), hp, dict(counts)] == baseline[2*t+p-1][:5]
    assert not active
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
    for result in ordered(replay, jobs, 114102):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

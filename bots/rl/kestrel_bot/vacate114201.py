"""Audit D436 moves without intervening in the policy."""
from collections import Counter
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered
from .landing113801 import search_copy, play, ready, xy
from decision_space.tree import choices


def replay(row):
    seed, seat = row["seed"], row["seat"]
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    baseline = previous[seed]
    side = row["moves"].index(8192)+1
    events = {e[-1]: (t-1, uid, e) for t, uid, e in archived[seed] if e[0] == "self"}
    moves, trace = [0, 0], []
    while not g.game_over and max(moves) < 8192:
        t, p = g.turn_number, g.current_player
        units = [u for u in g.units if u.player == p]
        hp = sum(u.health for u in units)
        counts, pending = Counter(), []
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            step = moves[p-1]+1
            audit = p == side and step in events
            if audit:
                snapshot = search_copy(g)
            if pending or audit:
                actors = {(u.x, u.y): u for u in g.units if u.player == p}
            (_, _, edges), i, _, _ = (policy if p == seat else ref).act(g)
            moves[p-1] += 1
            kind = KINDS[int(edges[i, 0])]
            counts[kind] += 1
            if pending or audit:
                src, dst = (xy(int(v), p) for v in edges[i, 2:4])
                for cell, actor, record in pending:
                    if kind == "move" and dst == cell and actors[src] is not actor:
                        record["filled"] = True
                    if kind == "attack" and src == cell and actors[src] is not actor:
                        record["fire"] = True
            if audit:
                turn, uid, event = events[step]
                assert t == turn and kind == "move" and actors[src].type == "W"
                assert actors[src].health == event[3] and g.get_unit_at_position(*dst) is actors[src]
                enemy = [(u.x, u.y) for u in g.units if u.player != p]
                assert [min(abs(x-a)+abs(y-b) for a,b in enemy) for x,y in (src,dst)] == event[1:3]
                options = [e for e in choices(snapshot) if e.src == src and e.kind == "move"]
                targets = []
                for edge in options:
                    clone = search_copy(snapshot)
                    play(clone, edge)
                    if ready(clone, edge.dst):
                        targets.append(edge.dst)
                assert dst not in targets and any(e.dst == dst for e in options)
                record = dict(step=step, uid=uid, stay=ready(snapshot, src),
                              alt=len(targets), options=len(options), filled=False, fire=False)
                pending.append((src, actors[src], record))
                trace.append(record)
        assert [t, p, len(units), hp, dict(counts)] == baseline[2*t+p-1][:5]
    assert len(trace) == len(events)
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
    archived = {r["seed"]: r["trace"] for r in map(json.loads, (
        l for l in (train.OUT/"exit114102.log").read_text().splitlines() if l.startswith("{")))}
    jobs = [(r,) for r in rows if r["result"] == "open"]
    assert len(jobs) == 3
    for result in ordered(replay, jobs, 114201):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

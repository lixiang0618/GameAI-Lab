"""Read-only replay of censored games, testing alternate destinations only on copies."""
from collections import Counter
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


from collections import defaultdict
from .landing113801 import ready, search_copy, play
from decision_space.tree import choices


# Optimistic movement plus maximum range, including mountain archery.
REACH = dict(W=4, C=4, M=4, S=4, K=5, R=5, B=6, A=7)


def audit(g, labels):
    enemies = [u for u in g.units if u.player != g.current_player]
    available = set()
    for edge in choices(g):
        if edge.kind == "attack":
            available.add(edge.src)
        elif edge.kind == "move" and edge.src not in available:
            clone = search_copy(g)
            play(clone, edge)
            if ready(clone, edge.dst):
                available.add(edge.src)
    data = []
    for u in g.units:
        if u.player != g.current_player:
            continue
        # Retain references so ids cannot be recycled within the window.
        label, _ = labels.setdefault(id(u), (len(labels), u))
        distance = min(abs(u.x-e.x)+abs(u.y-e.y) for e in enemies)
        gap = distance - REACH[u.type]
        can = (u.x, u.y) in available
        assert not can or gap <= 0
        data.append([label, u.type, gap, can, u.x, u.y])
    return data


def replay(row):
    seed, seat = row["seed"], row["seat"]
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    baseline = previous[seed]
    end = sum(x[1] == 2 and x[4].get("end_turn", 0) for x in baseline)
    labels = {}
    moves, trace = [0, 0], []
    while not g.game_over and max(moves) < 8192:
        t, p = g.turn_number, g.current_player
        units = [u for u in g.units if u.player == p]
        hp = sum(u.health for u in units)
        counts = Counter()
        if end-20 <= t < end:
            trace.append([t, p, len(units), audit(g, labels)])
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            (_, _, edges), i, _, _ = (policy if p == seat else ref).act(g)
            moves[p-1] += 1
            counts[KINDS[int(edges[i, 0])]] += 1
        assert [t, p, len(units), hp, dict(counts)] == baseline[2*t+p-1][:5]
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
    for result in ordered(replay, jobs, 114001):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

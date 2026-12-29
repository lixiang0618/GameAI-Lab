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


def capacity(graph):
    owner = {}

    def augment(src, seen):
        for dst in graph[src]:
            if dst in seen:
                continue
            seen.add(dst)
            if dst not in owner or augment(owner[dst], seen):
                owner[dst] = src
                return True
        return False

    for src in graph:
        augment(src, set())
    return len(owner)


def audit(g):
    stay, move = set(), defaultdict(set)
    for edge in choices(g):
        if edge.kind == "attack":
            stay.add(edge.src)
        elif edge.kind == "move":
            clone = search_copy(g)
            play(clone, edge)
            if ready(clone, edge.dst):
                move[edge.src].add(edge.dst)
    extra = {s: v for s, v in move.items() if s not in stay}
    joint = {s: set(v) for s, v in move.items()}
    for src in stay:
        joint.setdefault(src, set()).add(src)
    assert capacity(joint) == len(stay)+capacity(extra)
    return [len(stay), len(move), capacity(move), len(joint), capacity(joint)]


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
        if end-20 <= t < end:
            trace.append([t, p, len(units), *audit(g)])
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
    for result in ordered(replay, jobs, 113901):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

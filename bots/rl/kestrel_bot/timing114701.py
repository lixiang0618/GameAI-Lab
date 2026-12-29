"""Compare three observation times on the same frozen trajectories."""
import json
import torch
from .lead114301 import qualifies
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def mark(found, key, t, p, counts):
    n, enemy = counts[p-1], counts[2-p]
    if qualifies(n, enemy):
        found.setdefault(key, [t, p, n, enemy])


def replay(seed, seat):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    moves, found = [0, 0], {}
    while not g.game_over and max(moves) < 8192:
        p, t = g.current_player, g.turn_number
        net = policy if p == seat else reference
        counts = [sum(u.player == j for u in g.units) for j in (1, 2)]
        mark(found, "before", t, p, counts)
        while not g.game_over and g.current_player == p and max(moves) < 8192:
            net.act(g)
            moves[p-1] += 1
        if not g.game_over and g.current_player != p:
            counts = [sum(u.player == j for u in g.units) for j in (1, 2)]
            mark(found, "after", t, p, counts)
            if p == 2:
                for side in (1, 2):
                    mark(found, "round", t, side, counts)
    row = dict(seed=seed, seat=seat, moves=moves, result=train.outcome(g, seat),
               reason=g.end_reason, end=g.turn_number)
    ref = previous[seed, seat]
    assert all(ref[k] == v for k, v in row.items())
    assert found["before"] == [ref["trace"][0][k] for k in ("t", "p", "n", "enemy")]
    return dict(**row, found=found)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    reference = load(ROOT+"step3241984.pt")[0]
    previous = {}
    for first in (114301, 114401):
        for line in (train.OUT/f"lead{first}.log").read_text().splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                previous[row["seed"], row["seat"]] = row
    assert len(previous) == 128
    for row in ordered(replay, sorted(previous), 114701):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

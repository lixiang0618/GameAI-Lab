"""Replay only through the first pre-action lead or the 4096 boundary."""
import json
import torch
from . import lead114301 as lead


def replay(seed, seat):
    lead.reseed(seed)
    g, _ = lead.train.setup(seed, seat, "self")
    ref = previous[seed, seat]
    moves = [0, 0]
    while not g.game_over and max(moves) < 4096:
        p = g.current_player
        n = sum(u.player == p for u in g.units)
        enemy = len(g.units)-n
        if lead.qualifies(n, enemy):
            assert [g.turn_number,p,n,enemy] == [ref["trace"][0][k] for k in ("t","p","n","enemy")]
            return dict(seed=seed,seat=seat,leader=p,moves=moves)
        net = policy if p == seat else reference
        while not g.game_over and g.current_player == p and max(moves) < 4096:
            net.act(g)
            moves[p-1] += 1
    assert max(moves) == 4096 and max(ref["moves"]) > 4096
    return dict(seed=seed,seat=seat,leader=None,moves=moves)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = lead.load(lead.ROOT+"step3323904.pt")[0]
    reference = lead.load(lead.ROOT+"step3241984.pt")[0]
    previous = {}
    for line in (lead.train.OUT/"cross115001.log").read_text().splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            previous[r["seed"],r["seat"]] = r
    assert len(previous) == 64
    for row in lead.ordered(replay, sorted(previous), 115101):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

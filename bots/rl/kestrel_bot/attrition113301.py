"""Account for troop divergence over matched complete rounds in D426."""
from collections import Counter
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def replay(row):
    seat = row["seat"]
    reseed(row["seed"])
    g, _ = train.setup(row["seed"], seat, "self")
    totals = [Counter() for _ in range(4)]
    for t, side, count, injured, clerics, *_ in row["trace"]:
        if t >= 40:
            break
        p = g.current_player
        assert t == g.turn_number and side == int(p != seat)
        units = [u for u in g.units if u.player == p]
        assert [len(units), sum(u.health < u.max_health for u in units),
                sum(u.type == "C" for u in units)] == [count, injured, clerics]
        while g.current_player == p and not g.game_over:
            before = train.position_stats(g, seat)["units"]
            (_, _, e), i, _, _ = (policy if not side else ref).act(g)
            kind = KINDS[int(e[i, 0])]
            after = train.position_stats(g, seat)["units"]
            d = totals[t//10]
            for k in range(2):
                delta = after[k]-before[k]
                if delta:
                    assert kind in ("attack", "create_unit")
                    key = "buy" if delta > 0 else ("counter" if k == side else "defender")
                    d[f"{key}{k}"] += abs(delta)
            d[f"{kind}_{side}"] += 1
    assert g.turn_number == 40
    for k in range(2):
        assert sum(d[f"buy{k}"]-d[f"defender{k}"]-d[f"counter{k}"] for d in totals) == train.position_stats(g, seat)["units"][k]
    return row["seed"], seat, row["result"], totals


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    ref = load(ROOT+"step3241984.pt")[0]
    rows = [json.loads(l) for l in (train.OUT/"heal113201.log").read_text().splitlines() if l.startswith("{")]
    assert len(rows) == 32
    for result in ordered(replay, [(r,) for r in rows], 113301):
        print(json.dumps(result), flush=True)
    print("COMPLETE")

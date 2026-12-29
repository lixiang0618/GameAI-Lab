"""Replay D424 continuations and account for HP changes without modifying actions."""
from collections import Counter
import json
import torch
from . import KINDS
from .terminal_aux import ROOT, train, load
from .pairs111801 import reseed, ordered


def game(seed, seat, trace, result):
    reseed(seed)
    g, _ = train.setup(seed, seat, "self")
    ledger = Counter()
    seen = -1
    while not g.game_over:
        t, p = g.turn_number, g.current_player
        if p == 1 and t != seen:
            assert train.position_stats(g, seat) == trace[t]
            seen = t
            if t == 80:
                break
        before = train.position_stats(g, seat)["hp"]
        state, i, _, _ = (policy if p == seat else reference).act(g)
        kind = KINDS[int(state[2][i, 0])]
        after = train.position_stats(g, seat)["hp"]
        prefix = f"{t//20}:{int(p != seat)}:{kind}"
        ledger[prefix] += 1
        for side in range(2):
            ledger[f"{prefix}:hp{side}"] += after[side]-before[side]
    assert seen == 80
    for block in range(4):
        for side in range(2):
            change = sum(v for k, v in ledger.items()
                         if k.startswith(f"{block}:") and k.endswith(f":hp{side}"))
            assert change == trace[20*(block+1)]["hp"][side]-trace[20*block]["hp"][side]
    return seed, seat, result, ledger


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    reference = load(ROOT+"step3241984.pt")[0]
    games = [json.loads(l) for l in (train.OUT/"material113001.log").read_text().splitlines()
             if l.startswith("{")]
    assert len(games) == 32
    jobs = [(g["seed"], g["seat"], g["trace"], g["result"]) for g in games]
    for row in ordered(game, jobs, 113101):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

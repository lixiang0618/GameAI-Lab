"""Unmodified policy sampling. Audit HQ exposure before each own decision."""
import json
from collections import Counter
import torch
from . import KINDS, TERRAIN
from .terminal_aux import ROOT, load, train
from .pairs111801 import reseed, ordered


def game(seed, seat, name):
    reseed(seed)
    g, bot = train.setup(seed, seat, "self" if name in refs else name)
    turns = set()
    counts = Counter()
    limit = 8192
    other = 0
    while not g.game_over and counts["steps"] < limit and other < limit:
        if g.current_player != seat:
            if bot is None:
                refs[name].act(g)
                other += 1
            else:
                bot.take_turn()
            continue
        turn = g.turn_number
        state, choice, _, _ = policy.act(g)
        counts["steps"] += 1
        b, _, edges = state
        board = b.flatten(1)
        h = (board[TERRAIN.index("h")] > 0) & (board[9] < 0)
        if not (h & (board[20] > 0)).any():
            continue
        counts["contact"] += 1
        turns.add(turn)
        for i in (edges[:, 0] == KINDS.index("seize")).nonzero().flatten().tolist():
            src = edges[i, 2]
            if not h[src]:
                continue
            counts["legal"] += 1
            if choice == i:
                counts["taken"] += 1
            if round(float(board[21, src])*20) >= round(float(board[10, src])*50):
                counts["winning"] += 1
                counts["miss"] += int(choice != i)
                if choice == i:
                    assert g.game_over and g.winner == seat and g.end_reason == "hq_capture"
    return dict(seed=seed, seat=seat, enemy=name, turns=len(turns), counts=dict(counts),
                outcome=train.outcome(g, seat), reason=g.end_reason, rounds=g.turn_number+1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = load(ROOT+"step3323904.pt")[0]
    refs = {str(k): load(ROOT+f"step{k}.pt")[0] for k in (1815552, 3241984)}
    jobs = [(seed, seat, name) for seed in range(112901, 112909)
            for name in ("K", "B", *refs) for seat in (1, 2)]
    for row in ordered(game, jobs, 112901):
        print(json.dumps(row), flush=True)
    print("COMPLETE")

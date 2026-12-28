"""Counterfactual frozen-policy turns starting from D417 attack opportunities."""
from collections import Counter
from copy import deepcopy
import json
import random
import numpy as np
import torch
from . import encode, play
from .risk112301 import job
from .terminal_aux import ROOT, load, train


def finish(net, original, edge):
    g = deepcopy(original)
    player = g.current_player
    n = 0
    while not g.game_over and g.current_player == player:
        state, acts = encode(g)
        logits = net([state])[0].logits[0]
        chosen = int(logits.argmax())
        if not n:
            i = acts.index(edge)
            same = [j for j, a in enumerate(acts) if a.src == edge.src]
            local = same[int(logits[same].argmax())] == i
            first = chosen == i
            kind = acts[chosen].kind
        play(g, acts[chosen])
        n += 1
        assert n < 512
    result = "handed_over"
    if g.game_over:
        result = g.end_reason if g.winner == player else "lost"
    return first, local, kind, result, n


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    lines = (train.OUT/"risk112301.log").read_text().splitlines()
    games = [json.loads(l) for l in lines if l.startswith("[2")]
    nets = {step: load(ROOT+f"step{step}.pt")[0].cuda().eval()
            for step in (1815552, 3241984, 3323904)}
    results = {k: [] for k in nets}
    for seed, expected in games:
        if not any(r[-1] == "win" for r in expected):
            continue

        def record(g, edge):
            py, rng = random.getstate(), np.random.get_state()
            for step, net in nets.items():
                random.setstate(py)
                np.random.set_state(rng)
                outcome = finish(net, g, edge)
                results[step].append((seed, *outcome))
                print(seed, step, outcome)
            random.setstate(py)
            np.random.set_state(rng)

        assert job(seed, on_win=record)[1] == expected
    for step, rows in results.items():
        assert len(rows) == 47
        print(step, "games", len({r[0] for r in rows}), "global/local",
              sum(r[1] for r in rows), sum(r[2] for r in rows),
              "results", Counter((r[4], r[5] == 1) for r in rows),
              "miss first", Counter(r[3] for r in rows if r[4] == "handed_over"))
    print("COMPLETE")


if __name__ == "__main__":
    run()

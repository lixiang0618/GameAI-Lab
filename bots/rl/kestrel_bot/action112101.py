"""Offline HQ-capture readout. Elimination is counted separately."""
from collections import Counter
from copy import deepcopy
import json
from random import Random
import torch
from . import KINDS, encode, play
from .mixed112001 import nonhq
from .pairs111801 import job, reseed, s, ordered, label


def natural(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    rows = []
    while not g.game_over and g.turn_number <= 40:
        r = label(g)
        if r:
            b, _, e = r["state"]
            cell = e[r["index"], 2]
            v = b.flatten(1)[[10, 21, 9], cell].tolist()
            for i, edge in enumerate(encode(g)[1]):
                if e[i, 2] != cell:
                    continue
                c = deepcopy(g)
                play(c, edge)
                reason = c.end_reason if c.game_over else "open"
                win = int(reason == "hq_capture" and c.winner == g.current_player)
                assert win == int(r["win"] and i == r["index"])
                rows.append(("h", edge.kind, v, win, reason))
        bots[g.current_player].take_turn()
    return rows


def features(rows, action):
    groups = [(t, k) for t in "hbt" for k in (KINDS if action else ["any"])]
    idx = [groups.index((r[0], r[1] if action else "any")) for r in rows]
    hot = torch.nn.functional.one_hot(torch.tensor(idx, device="cuda"), len(groups))
    v = torch.tensor([[1., *r[2]] for r in rows], device="cuda").double()
    return (hot.unsqueeze(2)*v.unsqueeze(1)).flatten(1)


def run():
    torch.set_num_threads(1)
    root = s.train.OUT
    line, = [l for l in (root/"pairs111801.log").read_text().splitlines() if l.startswith("games ")]
    seeds = json.loads(line.split(" ", 2)[2])
    fit = []
    for _, pair, cell, _ in ordered(job, [(i,) for i in seeds], seeds[0]):
        for j, (b, _, edges) in enumerate(pair):
            v = b.flatten(1)[[10, 21, 9], cell].tolist()
            for k in edges[edges[:, 2] == cell, 0].tolist():
                kind = KINDS[k]
                fit.append(("h", kind, v, int(j == 0 and kind == "seize")))
    games = list(ordered(nonhq, [(i,) for i in range(2430001, 2430129)], 2430001))
    extra = [[(t, "seize", v, w, "open") for group in half for t, _, v, w in group]
             for half in (games[:64], games[64:])]
    fit.extend(extra[0])
    contacts = [json.loads(l) for l in (root/"contact111301.log").read_text().splitlines()
                if l.startswith("[2")]
    held = [seed for seed, rows, _ in contacts if any(r[-1] for r in rows)]
    assert len(held) == 25 and set(held).isdisjoint(seeds)
    test = [r for group in ordered(natural, [(i,) for i in held], held[0]) for r in group]
    print("natural", Counter((r[1], r[4]) for r in test))
    assert sum(r[3] for r in test) == 25
    test.extend(extra[1])
    for mode in ("seize-only", "pooled", "action"):
        rows = [r for r in fit if mode != "seize-only" or r[1] == "seize"]
        a, x = [features(data, mode == "action") for data in (rows, test)]
        y = a.new_tensor([2*r[3]-1 for r in rows])
        mu, sd = a.mean(0), a.std(0).clamp_min(1e-6)
        z = (a-mu)/sd
        w = torch.linalg.solve(z.T@z+1e-6*torch.eye(z.size(1), device="cuda"), z.T@(y-y.mean()))
        pred = (((x-mu)/sd)@w+y.mean() > 0).tolist()
        print(mode, Counter((r[0], r[1], r[3], p) for r, p in zip(test, pred)))
    print("COMPLETE")


if __name__ == "__main__":
    run()

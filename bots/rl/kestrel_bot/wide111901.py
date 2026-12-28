"""Fit on D412 pairs only. Test new engine clones and natural D407 contacts separately."""
import json
from copy import deepcopy
from random import Random
import torch
from .pairs111801 import job, reseed, s, ordered, label, encode


def wide(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    while not g.game_over and g.turn_number <= 40:
        r = label(g)
        if r:
            xy = encode(g)[1][r["index"]].src
            hp = g.get_unit_at_position(*xy).health
            rows = []
            for d in range(1, 51):
                c = deepcopy(g)
                c.grid.get_tile(*xy).health = d
                a = label(c)
                b, _, edges = a["state"]
                v = b.flatten(1)[:, edges[a["index"], 2]]
                assert round(v[10].item()*50) == d and round(v[21].item()*20) == hp
                rows.append((d, hp, int(a["win"])))
            return seed, rows
        bots[g.current_player].take_turn()
    return None


def run():
    torch.set_num_threads(1)
    root = s.train.OUT
    line, = [l for l in (root/"pairs111801.log").read_text().splitlines() if l.startswith("games ")]
    seeds = json.loads(line.split(" ", 2)[2])
    assert len(set(seeds)) == 78 and max(seeds) < 2420001
    fit = []
    for _, pair, cell, _ in ordered(job, [(i,) for i in seeds], seeds[0]):
        fit.extend(b.flatten(1)[[10, 21], cell].tolist() for b, _, _ in pair)
    test = [r for r in ordered(wide, [(i,) for i in range(2420001, 2420257)], 2420001) if r]
    print("test seeds", [r[0] for r in test])
    natural = [(d, h, w) for line in (root/"contact111301.log").read_text().splitlines()
               if line.startswith("[2") for _, _, h, d, w in json.loads(line)[1]]
    assert len(natural) == 979 and len(test) > 0
    x = torch.tensor(fit, device="cuda", dtype=torch.double)
    y = x.new_tensor([1., -1.]).repeat(78)
    for width in (1, 2):
        a = x[:, :width]
        z = (a-a.mean(0))/a.std(0)
        w = torch.linalg.solve(z.T@z+1e-6*torch.eye(width, device=x.device), z.T@y)
        for name, rows in (("wide", [r for _, group in test for r in group]),
                           ("natural", natural), ("same14", [r for r in natural if r[0] == 14])):
            data = x.new_tensor(rows)
            features = (data[:, :2]/x.new_tensor([50, 20])).float().double()
            pred = ((features[:, :width]-a.mean(0))/a.std(0))@w > 0
            truth = data[:, 2].bool()
            print(width, name, "TN FP FN TP", torch.bincount(
                truth.long()*2+pred.long(), minlength=4).tolist())
    print("COMPLETE")


if __name__ == "__main__":
    run()

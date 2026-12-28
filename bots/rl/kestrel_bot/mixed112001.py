"""Offline terrain ablation for immediate HQ win classification, no policy calls."""
import json
from copy import deepcopy
from random import Random
import torch
from . import encode, play, TERRAIN
from .pairs111801 import job, reseed, s, ordered


def nonhq(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    seen, rows = set(), []
    while not g.game_over and g.turn_number <= 40:
        if any(u.player == g.current_player and g.grid.get_tile(u.x, u.y).type in "bt"
               for u in g.units):
            _, edges = encode(g)
            for i, e in enumerate(edges):
                if e.kind != "seize":
                    continue
                t = g.grid.get_tile(*e.src).type
                if t not in "bt":
                    continue
                hp = g.get_unit_at_position(*e.src).health
                for tag, d in (("natural", None), ("equal", hp), ("above", hp+1), ("low", 1)):
                    if d is not None and t in seen:
                        continue
                    c = deepcopy(g)
                    if d is not None:
                        c.grid.get_tile(*e.src).health = d
                    (b, _, a), alt = encode(c)
                    assert alt[i].kind == "seize" and alt[i].src == e.src
                    v = b.flatten(1)[:, a[i, 2]]
                    play(c, alt[i])
                    assert not c.game_over
                    rows.append((t, tag, v[[10, 21, 9]].tolist(), 0))
                seen.add(t)
        bots[g.current_player].take_turn()
    return rows


def features(rows, mode):
    x = torch.tensor([r[2] for r in rows], device="cuda").double()
    if mode == "pair":
        return x[:, :2]
    t = torch.tensor([[int(r[0] == k) for k in "hbt"] for r in rows], device="cuda").double()
    return torch.cat([t, (t.unsqueeze(2)*x.unsqueeze(1)).flatten(1)], 1)


def run():
    torch.set_num_threads(1)
    root = s.train.OUT
    line, = [l for l in (root/"pairs111801.log").read_text().splitlines() if l.startswith("games ")]
    seeds = json.loads(line.split(" ", 2)[2])
    fit = []
    for _, pair, cell, _ in ordered(job, [(i,) for i in seeds], seeds[0]):
        for j, (b, _, _) in enumerate(pair):
            v = b.flatten(1)[:, cell]
            assert v[TERRAIN.index("h")] == 1
            fit.append(("h", "pair", v[[10, 21, 9]].tolist(), 1-j))
    assert len(fit) == 156
    groups = list(ordered(nonhq, [(i,) for i in range(2430001, 2430129)], 2430001))
    extra = [r for group in groups[:64] for r in group]
    test = [r for group in groups[64:] for r in group]
    test.extend(("h", "natural", [d/50, h/20, -1], w)
                for l in (root/"contact111301.log").read_text().splitlines() if l.startswith("[2")
                for _, _, h, d, w in json.loads(l)[1])
    for mode in ("pair", "mixed", "terrain"):
        rows = fit if mode == "pair" else fit+extra
        a = features(rows, "terrain" if mode == "terrain" else "pair")
        x = features(test, "terrain" if mode == "terrain" else "pair")
        y = a.new_tensor([2*r[3]-1 for r in rows])
        mu, sd = a.mean(0), a.std(0).clamp_min(1e-6)
        z = (a-mu)/sd
        w = torch.linalg.solve(z.T@z+1e-6*torch.eye(z.size(1), device="cuda"), z.T@(y-y.mean()))
        pred = (((x-mu)/sd)@w+y.mean() > 0).tolist()
        for key in sorted({r[:2] for r in test}):
            counts = [0]*4
            for r, p in zip(test, pred):
                if r[:2] == key:
                    counts[2*r[3]+int(p)] += 1
            print(mode, *key, counts)
    print("COMPLETE")


if __name__ == "__main__":
    run()

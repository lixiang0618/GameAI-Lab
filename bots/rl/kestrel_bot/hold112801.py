"""Frozen D421 offline comparison on unseen script trajectories."""
import json
import pickle
from random import Random
from collections import Counter
import torch
from .pairs111801 import s, reseed, ordered, label, encode
from .paired112602 import design
from .terminal_aux import ROOT, load, train


def collect(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    rows, seen = [], set()
    while not g.game_over and g.turn_number <= 40:
        r = label(g)
        if r:
            rows.append(("win" if r["win"] else "hq", r["state"], r["index"]))
        elif len(seen) < 2 and any(u.player == g.current_player and
                g.grid.get_tile(u.x, u.y).type in "bt" for u in g.units):
            state, edges = encode(g)
            for i, e in enumerate(edges):
                if e.kind == "seize":
                    t = g.grid.get_tile(*e.src).type
                    if t in "bt" and t not in seen:
                        seen.add(t)
                        rows.append((t, state, i))
        bots[g.current_player].take_turn()
    return seed, pickle.dumps(rows)


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    first = 2470001
    data = list(ordered(collect, [(i,) for i in range(first, first+1024)], first))
    assert [i for i, _ in data] == list(range(first, first+1024))
    net, _ = load(ROOT+"step3323904.pt")
    net.cuda().eval()
    active, _, v, cap = torch.load(train.OUT/"bounded112702.pt", weights_only=True,
                                    map_location="cuda")["wide"]
    stats = {}
    for seed, buf in data:
        for name, state, i in pickle.loads(buf):
            old = net([state])[0].logits[0].double().log_softmax(0)
            shift = cap*(design(state)[:, active]@v-20).sigmoid()
            new = (old+shift).log_softmax(0)
            kl = (old.exp()*(old-new)).sum()
            row = [int(old.argmax()==i), int(new.argmax()==i), int(old.argmax()!=new.argmax()),
                   float(shift[i]), float(kl), float(old.max()-old[i])]
            stats.setdefault(name, []).append(row)
            if name == "win" or row[2]:
                print(json.dumps([seed, name, row]))
    for k, rows in stats.items():
        x = torch.tensor(rows, dtype=torch.double)
        assert x.isfinite().all()
        print(k, len(rows), "before/after/changed", x[:, :3].sum(0).tolist(),
              "shift/KL/gap max", x[:, 3:].amax(0).tolist())
    print("COMPLETE")


if __name__ == "__main__":
    run()

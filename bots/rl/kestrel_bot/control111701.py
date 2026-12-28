"""Frozen destination sensitivity, never feed modified actions to the engine."""
from collections import defaultdict
from random import Random
import torch
from . import encode, KINDS, TERRAIN
from .contact111301 import reseed, s
from .rank111401 import contacts
from .terminal_aux import ROOT, load


def controls(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    seen = set()
    while not g.game_over and g.turn_number <= 40:
        if any(u.player == g.current_player and g.grid.get_tile(u.x, u.y).type in "bt"
               for u in g.units):
            state, _ = encode(g)
            b, _, e = state
            for i in (e[:, 0] == KINDS.index("seize")).nonzero().flatten().tolist():
                src = e[i, 2]
                terrain = TERRAIN[int(b[:9].flatten(1)[:, src].argmax())]
                if terrain not in "bt" or terrain in seen:
                    continue
                if ((e[:, 2] == src) & (e[:, 0] == KINDS.index("move"))).any():
                    seen.add(terrain)
                    yield terrain, state, i
        bots[g.current_player].take_turn()


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rows = [("win" if r["win"] else "other", r["state"], r["index"])
            for _, _, r, _ in contacts()]
    assert len(rows) == 37
    for seed in range(2311701, 2311765):
        rows.extend(controls(seed))
    for step in (1815552, 3241984, 3323904):
        net, actual = load(ROOT+f"step{step}.pt")
        assert step == actual and not net.count_power
        net.cuda().double().eval()
        stats = defaultdict(list)
        for kind, (b, info, edges), i in rows:
            assert edges[i, 3] == 225
            revised = edges.clone()
            seize = edges[:, 0] == KINDS.index("seize")
            revised[seize, 3] = edges[seize, 2]
            cache = []
            h = net.actor.register_forward_hook(lambda m, args, out: cache.append(out.squeeze(-1)))
            net([(b.double(), info.double(), e) for e in (edges, revised)])
            h.remove()
            old, new = cache.pop()
            torch.testing.assert_close(old[~seize], new[~seize])
            moves = (edges[:, 2] == edges[i, 2]) & (edges[:, 0] == KINDS.index("move"))
            best = old[moves].max()
            stats[kind].append([float(new[i]-old[i]), int(old[i]>best), int(new[i]>best),
                                int(old.argmax()==i), int(new.argmax()==i)])
        for k, data in stats.items():
            x = torch.tensor(data)
            print(step, k, len(x), "gain", x[:, 0].mean().item(), "up", int((x[:, 0]>0).sum()),
                  "move before/after, global before/after", x[:, 1:].sum(0).int().tolist())
        assert sum(r[2] for r in stats["win"]) == (1 if step == 1815552 else 5)
    print("COMPLETE")


if __name__ == "__main__":
    run()

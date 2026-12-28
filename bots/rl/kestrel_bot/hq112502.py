"""Same-turn conversion on independent natural K-script HQ opportunities."""
from collections import Counter
import json
import random
import numpy as np
import torch
from .finish112501 import finish, load, ROOT, train, encode
from .pairs111801 import reseed, s, label


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    nets = {k: load(ROOT+f"step{k}.pt")[0].cuda().eval() for k in (1815552, 3241984, 3323904)}
    results = {k: [] for k in nets}
    for line in (train.OUT/"contact111301.log").read_text().splitlines():
        if not line.startswith("[2"):
            continue
        seed, rows, reason = json.loads(line)
        wins = [r for r in rows if r[-1]]
        if not wins:
            continue
        reseed(seed)
        g, enemy = s.train.setup(seed, 1, "K")
        bots = {1: s.train.strategy(g, 1, random.Random(seed+2), "K"), 2: enemy}
        while not g.game_over and g.turn_number <= 40:
            sample = label(g)
            if sample and sample["win"]:
                assert [g.turn_number, g.current_player] == wins[0][:2]
                edge = encode(g)[1][sample["index"]]
                py, rng = random.getstate(), np.random.get_state()
                for step, net in nets.items():
                    random.setstate(py)
                    np.random.set_state(rng)
                    outcome = finish(net, g, edge)
                    results[step].append(outcome)
                    print(seed, step, outcome)
                break
            bots[g.current_player].take_turn()
    for step, rows in results.items():
        assert len(rows) == 25
        print(step, "global/local", sum(r[0] for r in rows), sum(r[1] for r in rows),
              "result", Counter(r[3] for r in rows))
    print("COMPLETE")


if __name__ == "__main__":
    run()

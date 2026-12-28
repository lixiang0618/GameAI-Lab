"""Same-turn conversion on independent natural K-script HQ opportunities."""
from collections import Counter
import json
import random
import numpy as np
import torch
from .finish112501 import finish, load, ROOT, train, encode
from .pairs111801 import reseed, s, label


from copy import deepcopy
from . import play
from .terminal_labels import label


def trace(net, original, edge):
    g = deepcopy(original)
    p = g.current_player
    first = cause = None
    n = 0
    while not g.game_over and g.current_player == p:
        state, actions = encode(g)
        chosen = actions[int(net([state])[0].logits[0].argmax())]
        n += 1
        assert n < 512
        if chosen.src == edge.src and first is None:
            first = chosen.kind
        play(g, chosen)
        if cause is None:
            if g.game_over:
                cause = g.end_reason
            elif g.current_player != p:
                cause = "end_turn"
            else:
                option = label(g)
                if not option or not option["win"]:
                    cause = chosen.kind
    return first, cause, n, g.end_reason if g.game_over else "handed_over"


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
                    outcome = trace(net, g, edge)
                    results[step].append(outcome)
                    print(seed, step, outcome)
                break
            bots[g.current_player].take_turn()
    for step, rows in results.items():
        assert len(rows) == 25
        print(step, Counter((r[0], r[1], r[3]) for r in rows))
        assert sum(r[3] == "handed_over" for r in rows) == {1815552:22, 3241984:23, 3323904:21}[step]
    print("COMPLETE")


if __name__ == "__main__":
    run()

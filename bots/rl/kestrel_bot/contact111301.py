"""Replay only D402 games with contact, auditing the original first-per-label subset."""
from collections import defaultdict
from random import Random
from .terminal_labels import label
from .hq108901 import reseed, s, torch, ordered, json

def job(seed):
    reseed(seed)
    g, second = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: second}
    seen = []
    while not g.game_over and g.turn_number <= 40:
        sample = label(g)
        if sample is not None:
            seen.append(sample)
        bots[g.current_player].take_turn()
    return seed, seen, g.end_reason if g.game_over else "cut"



def audit(seed):
    _, seen, reason = job(seed)
    old = torch.load(s.train.OUT/"labels110701"/f"{seed}.pt", weights_only=True)
    first, rows = {}, []
    for sample in seen:
        first.setdefault(str(int(sample["win"])), sample)
        board, _, edges = sample["state"]
        cell = board.flatten(1)[:, edges[sample["index"], 2]]
        hp, durability = round(cell[21].item()*20), round(cell[10].item()*50)
        assert (hp >= durability) == sample["win"]
        rows.append([sample["turn"], sample["player"], hp, durability, int(sample["win"])])
    torch.testing.assert_close(first, old, rtol=0, atol=0)
    return seed, rows, reason


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = s.train.OUT/"labels110701"
    seeds = sorted(int(p.stem) for p in root.glob("*.pt"))
    assert len(seeds) == 617
    support = defaultdict(lambda: [set(), set()])
    total = [0, 0]
    for seed, rows, reason in ordered(audit, [(i,) for i in seeds], seeds[0]):
        print(json.dumps([seed, rows, reason]), flush=True)
        for _, _, hp, durability, win in rows:
            support[durability][win].add(seed)
            total[win] += 1
    print("TOTAL", total)
    print("SUPPORT", {k: list(map(len, v)) for k, v in sorted(support.items())})
    print("OVERLAP", [k for k, v in support.items() if all(v)])
    print("COMPLETE")
